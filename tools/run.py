"""Run a single warm request in an isolated Metal process."""
import argparse
import functools
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import regex

from prepare import GGUFReaderFast, INPUTS, ROOT, TARGET

# Qwen4 uses the Qwen 3.5 split rule with whole-piece lookup before BPE.
SPLIT = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class Tokenizer:
    def __init__(self):
        reader = GGUFReaderFast(INPUTS[0])
        self.tokens = reader.kv["tokenizer.ggml.tokens"]
        self.ids = {s: i for i, s in enumerate(self.tokens)}
        self.rank = {tuple(s.split(" ")): i for i, s in enumerate(reader.kv["tokenizer.ggml.merges"])}
        reader.close()
        direct = set(range(33,127)) | set(range(161,173)) | set(range(174,256))
        other = iter(range(256,512))
        self.symbol = [chr(i if i in direct else next(other)) for i in range(256)]
        self.byte = {c: i for i, c in enumerate(self.symbol)}

    @functools.lru_cache(maxsize=65536)
    def piece(self, text):
        s = "".join(self.symbol[b] for b in text.encode())
        if s in self.ids:
            return [self.ids[s]]
        parts = list(s)
        while len(parts) > 1:
            rank, j = min((self.rank.get(pair, float("inf")), j)
                          for j, pair in enumerate(zip(parts, parts[1:])))
            if rank == float("inf"):
                break
            parts[j:j+2] = [parts[j] + parts[j+1]]
        return [self.ids[x] for x in parts]

    def encode(self, text):
        return [i for piece in SPLIT.findall(text) for i in self.piece(piece)]

    def decode(self, ids):
        def raw(i):
            t = self.tokens[i]
            return bytes(self.byte[c] for c in t) if all(c in self.byte for c in t) else t.encode()
        return b"".join(map(raw, ids)).decode(errors="replace")

    def chat(self, prompt, sampled):
        # Directly emit special tokens so data cannot insert chat delimiters.
        start, end = self.ids["<|im_start|>"], self.ids["<|im_end|>"]
        effort = "xhigh" if sampled else "off"
        return ([start] + self.encode(f"system\nReasoning effort is set to {effort}.")
                + [end] + self.encode("\n") + [start] + self.encode("user\n" + prompt)
                + [end] + self.encode("\n") + [start] + self.encode("assistant\n")
                + [self.ids["<think>"]] + ([] if sampled else [self.ids["</think>"]]))


def long_prompt(tok, directory, k):
    fixture = json.loads((ROOT / "benchmarks/fixtures.json").read_text())[str(k)]
    n = k * 1024
    ids = []
    for name, sha in fixture["files"].items():
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Wrong upstream file: {name}")
        excerpt = "\n// FILE: " + name + "\n" + path.read_text()
        ids.extend(tok.encode(excerpt.replace("<|","< |").replace("<think>","< think>")))
    a, b, d = n//20, n//2, n*9//10
    header = "Here are source excerpts and repository metadata for the task at the end.\n"
    for start, end, tag in [(0,a,"TRACE_TAG = CEDAR-718"), (a,b,"CACHE_TAG = DELTA-294"), (b,d,"EVENT_TAG = BRICK-653")]:
        header += tok.decode(ids[start:end]) + "\n// Repository metadata: " + tag + "\n"
    cut = n - 180
    for attempt in range(12):
        if attempt == 4:
            header = "Repository snapshot. " + header
        prompt = header + tok.decode(ids[d:cut]) + "\n\nEND OF EXCERPTS\n" + fixture["task"]
        tokens = tok.chat(prompt, False)
        if len(tokens) == n:
            if hashlib.sha256(csv_ids(tokens).encode()).hexdigest() != fixture["token_hash"]:
                raise ValueError("Token hash mismatch")
            return tokens
        cut += n - len(tokens)
    raise ValueError("Could not match the recorded prompt")


def csv_ids(tokens):
    return ",".join(map(str, tokens))


def generate(binary, ids, cap, window, seed, budget, lora=None):
    cmd = [ROOT / "build" / binary, "--model", TARGET, "--ple-gguf", INPUTS[1],
           "--dflash", ROOT / ".weights/dflash2_q4.q4iq", "--expert-profile",
           ROOT / ".weights/expert_profile_q4ep.bin", "--max-seq", str(window),
           "--cold-lru-slots", "4096", "--force-vram-mb", str(budget), "--serve-stdin"]
    if lora is not None:
        cmd += ["--lora", lora]
    line = f"GEN hybrid {cap} - {csv_ids(ids)}" + (f" {seed}" if binary == "sampled" else "") + "\n"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for event in proc.stdout:
                if event.strip() == "READY":
                    break
            else:
                raise RuntimeError("Engine failed during initialization")
            output = []
            start = time.perf_counter()
            proc.stdin.write(line)
            proc.stdin.flush()
            for event in proc.stdout:
                now = time.perf_counter()
                if event.startswith("T "):
                    if not output:
                        first = now
                    last = now
                    output.extend(int(i) for i in event[2:].split(","))
                elif event.startswith("DONE "):
                    _, count, prefill, _, accept = event.split()
                    if not output or len(output) != int(count):
                        raise RuntimeError("Invalid token stream")
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    if proc.wait(timeout=45):
                        raise RuntimeError("Engine exit failure")
                    metrics = dict(engine=binary, input_tokens=len(ids), output_tokens=len(output),
                                   context=len(ids)+len(output), ttft_s=first-start, prefill_tps=float(prefill),
                                   generation_tps=(len(output)-1)/(last-first) if last>first else None,
                                   request_s=now-start, mean_accept=float(accept))
                    return output, metrics
                elif event.startswith("ERR"):
                    raise RuntimeError(event)
            raise RuntimeError("Engine stopped during generation")
        finally:
            if proc.poll() is None:
                proc.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--rust", choices=["fresh","edit"])
    source.add_argument("--long-k", type=int, choices=[4,32,64,128,256])
    parser.add_argument("--csrc", type=Path, help="pinned qwen4_fast/csrc for long prompts")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--lora", type=Path, help="directory with the pinned Hermes adapter")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-input", action="store_true")
    args = parser.parse_args()
    tok = Tokenizer()
    sampled = args.prompt is not None
    if args.long_k:
        if not args.csrc:
            parser.error("--long-k requires --csrc")
        ids = long_prompt(tok, args.csrc, args.long_k)
    else:
        text = args.prompt if sampled else json.loads((ROOT / "benchmarks/rust-prompts.json").read_text())[args.rust]
        ids = tok.chat(text, sampled)
    if args.check_input:
        print(len(ids), hashlib.sha256(csv_ids(ids).encode()).hexdigest())
        return
    binary = "sampled" if sampled else "wide" if args.long_k == 256 else "greedy"
    window = 32768 if sampled else len(ids)+1024 if args.long_k else 8192
    cap = args.tokens if args.tokens is not None else (28672 if sampled else 256)
    if not 1 <= cap <= window-len(ids)-16 or not 0 <= args.seed < 2**32:
        parser.error("Invalid output budget or seed for this request")
    output, metrics = generate(binary, ids, cap, window, args.seed, 17408 if args.long_k else 17152, args.lora)
    metrics["adapter"] = "hermes-0f0d067" if args.lora else None
    print(json.dumps(metrics), file=sys.stderr)
    print(tok.decode(output))


if __name__ == "__main__":
    main()

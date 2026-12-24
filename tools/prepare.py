"""Download pinned files, generate the rewrite dictionary and pack the Ora trunk."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from pack import GGUFReaderFast, pack_target_gguf

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "weights.json").read_text())
WEIGHTS = ROOT / ".weights"
INPUTS = [WEIGHTS / item["name"] for item in SPEC["files"]]
TARGET = WEIGHTS / "ora35.q4iq"


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name} SHA-256 mismatch. Got {actual}")
    print("Verified", path.name, flush=True)


def dictionary(path):
    reader = GGUFReaderFast(path)
    tokens = reader.kv["tokenizer.ggml.tokens"]
    merges = reader.kv["tokenizer.ggml.merges"]
    reader.close()
    ids = {v: i for i, v in enumerate(tokens)}
    # Byte-level BPE maps an ASCII space to U+0120.
    words = {}
    for i, token in enumerate(tokens):
        spelling = token.replace("Ġ", " ")
        if spelling.isascii() and re.fullmatch(r"[ -~]|[ -/:-@\[-\x60{-~]?[A-Za-z]{1,48}", spelling):
            words[i] = spelling
    lines = [f"{i} {v}" for i, v in words.items()] + ["-"]
    for rank, pair in enumerate(merges):
        a, b = pair.split(" ")
        x, y, z = ids[a], ids[b], ids[a + b]
        if x in words and y in words and z in words:
            lines.append(f"{x} {y} {rank} {z}")
    body = "\n".join(lines)
    if hashlib.sha256(body.encode()).hexdigest() != SPEC["dictionary"]:
        raise ValueError("Unexpected token rewrite dictionary")
    output = ROOT / "build" / "words.inc"
    output.parent.mkdir(exist_ok=True)
    output.write_text('R"VOCAB(' + body + ')VOCAB"')
    print("Verified rewrite dictionary")


def prepare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch any missing input files")
    args = parser.parse_args()
    WEIGHTS.mkdir(exist_ok=True)
    needed = sum(row["bytes"] for row, path in zip(SPEC["files"], INPUTS) if not path.exists())
    if not TARGET.exists():
        needed += 16 * 1024**3
    if shutil.disk_usage(WEIGHTS).free < needed + 2 * 1024**3:
        raise OSError("Insufficient disk space for inputs and packed weights")
    for row, path in zip(SPEC["files"], INPUTS):
        if not path.exists() and args.download:
            part = path.with_suffix(path.suffix + ".part")
            if not part.exists() or part.stat().st_size != row["bytes"]:
                subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                                "--output", part, row["url"]], check=True)
            verify(part, row["sha256"])
            part.rename(path)
        else:
            verify(path, row["sha256"])
    dictionary(INPUTS[0])
    if not TARGET.exists():
        part = TARGET.with_suffix(".q4iq.part")
        pack_target_gguf(str(INPUTS[0]), str(part))
        verify(part, SPEC["packed"])
        part.rename(TARGET)
    else:
        verify(TARGET, SPEC["packed"])


if __name__ == "__main__":
    prepare()

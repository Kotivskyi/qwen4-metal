"""Audit the recorded tables without loading the model. Optionally verify the engine snapshots."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"


def read(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def report_hermes():
    rows = read("hermes.csv")
    assert len(rows) == 26
    print("Hermes LoRA on Ora 3.5 bpw")
    for mode in ("base", "speed", "lcb"):
        trials = [r for r in rows if r["mode"] == mode]
        metal, splash = ([r for r in trials if r["engine"] == name] for name in ("metal", "splash"))
        for a,b in zip(metal,splash,strict=True):
            assert a["task"] == b["task"] and a["prompt_hash"] == b["prompt_hash"]
            for r in (a,b):
                assert r["adapter"] == str(mode != "base")
                assert abs(float(r["gen"])*float(r["decode"])+1-int(r["output"])) < 0.0001
                assert 0 < float(r["first"]) <= float(r["total"])
                assert int(r["context"]) == int(r["input"]) + int(r["output"])
        for group in (metal,splash):
            engine = group[0]["engine"]
            if mode == "lcb":
                assert len(group) == len(set(r["task"] for r in group)) == 4
                passed = sum(r["passed"] == "True" for r in group)
                gen = sum(int(r["output"])-1 for r in group)/sum(float(r["decode"]) for r in group)
                seconds = sum(float(r["total"]) for r in group)
                print(engine, f"{passed}/4 passed, {gen:.2f} tok/s, {seconds:.2f} seconds")
            elif mode == "speed":
                for task in ("fresh", "edit", "4k"):
                    subset = [r for r in group if r["task"] == task]
                    assert len(subset) == (1 if task == "4k" else 3)
                    rate = median(float(r["gen"]) for r in subset)
                    print(engine, task, f"{rate:.2f} tok/s")


def verify_sources():
    # source-hashes.json records the historical, pre-LoRA snapshots at 1b110fc.
    # Current hashes include the shared loader and the host dispatch changes.
    words = (ROOT / "build/words.inc").read_text()
    expected = json.loads((ROOT / "weights.json").read_text())["dictionary"]
    assert words.startswith('R"VOCAB(') and words.endswith(')VOCAB"')
    assert hashlib.sha256(words[8:-7].encode()).hexdigest() == expected
    for name, digest in json.loads((DATA / "hermes-source-hashes.json").read_text()).items():
        assert hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest() == digest, name
        print("Snapshot matched", name)


def report():
    rust = read("rust.csv")
    assert len(rust) == 12
    for engine in ("Metal", "Splash"):
        for task in ("fresh", "edit"):
            runs = [float(r["gen"]) for r in rust if r["engine"]==engine and r["task"]==task]
            assert len(runs) == 3
            print(engine, task, f"{median(runs):.2f} tok/s")

    long = read("long-context.csv")
    assert len(long) == 19
    print("Input  Engine  Runs  Prefill  TTFT  Generation  Total  Peak")
    for k in (4,32,64,128,256):
        group = [r for r in long if int(r["input"]) == k*1024]
        assert len({r["token_hash"] for r in group}) == 1
        for engine in ("Metal","Splash"):
            runs = [r for r in group if r["engine"] == engine]
            assert len(runs) == 1 + (engine=="Splash") + (k<=32)
            values = [mean(float(r[key]) for r in runs) for key in ("prefill","ttft","gen","total","peak")]
            print(f"{k}K",engine,len(runs),*(f"{v:.3f}" for v in values))

    gravity = read("gravity.csv")
    assert len(gravity) == 2 and gravity[0]["prompt_hash"] == gravity[1]["prompt_hash"]
    rows = read("livecodebench-v6.csv")
    assert len(rows) == len({r["id"] for r in rows}) == 60
    assert sum(r["passed"]=="True" for r in rows) == 33
    assert sum(r["finish"]=="length" for r in rows) == 19
    for r in rows:
        assert int(r["input_tokens"])+int(r["output_tokens"]) == int(r["context_tokens"]) <= 32768
    def total(key):
        return sum(float(r[key]) for r in rows)
    intervals = read("context.csv")
    assert sum(int(r["generated"]) for r in intervals) == total("output_tokens")-len(rows)
    assert abs(sum(float(r["seconds"]) for r in intervals)-total("generation_s")) < 0.001
    print("LiveCodeBench v6, 33/60 passed")
    print("Prefill %.2f tok/s, TTFT %.3f s, generation %.2f tok/s, request %.2f s" % (
        total("input_tokens")/total("prefill_est_s"), total("ttft_s")/len(rows),
        (total("output_tokens")-len(rows))/total("generation_s"),total("total_s")/len(rows)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks are active")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    report()
    report_hermes()
    if args.sources:
        verify_sources()

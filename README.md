# Qwen4 Metal on a 24 GB MacBook Pro

How much performance can one laptop deliver if we optimize for a single model?

We spent **about a week** on this AI autoresearch experiment with **Codex and GPT-6.3**.
We built a custom Apple Metal engine from [qwen4_fast](https://github.com/chenwainuo/qwen4_fast/tree/d0e0fcf5b2a9223b30fd09f659c98610007fe9f5).
Our target was a MacBook Pro with a base Apple M3 and 24 GB of unified memory.
We fixed the model at [Qwen4-35B-A3B Ora 3.5 bpw](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF)
and compared our engine with [Splash 1.9.0](https://github.com/incoai/splash), our reference for high-performance local inference.

**The biggest gain came from reusing code during edits.** A short Rust rename reached 251.33 tokens/s.
Writing new Rust code reached 91.38 tokens/s. Generation across 60 graded coding problems averaged 54.08 tokens/s.

**[Hermes LoRA results on the same M3](benchmarks/HERMES.md)** · [Enable the adapter](#optional-hermes-lora)

## Custom Metal vs Splash without LoRA

All measurements below come from the same 24 GB M3. Both engines used Ora 3.5, DFlash2 and INT8 KV.

### Short Rust requests

| Workload | Custom Metal | Splash 1.9.0 | Ratio |
|---|---:|---:|---:|
| Write a new module | 91.38 tok/s | 74.46 tok/s | 1.23× |
| Rename a field and preserve the rest | 251.33 tok/s | 94.49 tok/s | 2.66× |

Each cell shows the median of three runs with 256 greedy output tokens. We checked the output against a saved reference.
Metal uses client stream timing here. Splash uses its server generation timer. These two clocks differ.
The rename repeats most of the input. The engine can propose long runs of unchanged tokens and verify them together.
[Prompts](benchmarks/rust-prompts.json) · [12 measurements](benchmarks/rust.csv)

### Long prompts

We filled each prompt with source code and placed three tags near the beginning, middle and end.
The model had to reproduce the tags and write Rust code. Each request generated 256 tokens.
The two engines received identical prompt token IDs. We checked tag recall. We did not grade the generated Rust.

| Input | Metal total | Splash total | Less time with Metal | Metal generation | Splash generation |
|---|---:|---:|---:|---:|---:|
| 4K | 13.017 s | 13.212 s | 1.48% | 77.12 tok/s | 74.06 tok/s |
| 32K | 81.426 s | 83.379 s | 2.34% | 74.10 tok/s | 66.92 tok/s |
| 64K | 158.875 s | 165.828 s | 4.19% | 66.09 tok/s | 66.76 tok/s |
| 128K | 320.257 s | 335.438 s | 4.53% | 63.04 tok/s | 62.88 tok/s |
| 256K | 673.198 s | 691.464 s | 2.64% | 46.92 tok/s | 58.53 tok/s |

**At 256K, Splash generated faster.** Metal delivered the first token 19.37 seconds sooner.
That saved 18.27 seconds overall for this short answer. Longer answers can change the ranking.

These are small samples. At 4K and 32K we ran Metal twice and Splash three times.
At each longer size we ran Metal once and Splash twice. Each row reports arithmetic means.
The clients used a local pipe for Metal and loopback HTTP for Splash. Loading time is excluded.
[All 19 requests](benchmarks/long-context.csv) · [Prefill, TTFT and peak memory](benchmarks/README.md)

### LiveCodeBench v6

Custom Metal solved **33 of 60 problems (55%)** on our fixed subset. Each problem had one attempt.
The run took 3 hours, 43 minutes and 43 seconds of request time.
We have no matching 60-problem Splash score for this configuration.

| Difficulty | Passed | Prefill | Mean TTFT | Generation | Mean request |
|---|---:|---:|---:|---:|---:|
| Easy | 13/15 | 377.01 tok/s | 1.009 s | 65.53 tok/s | 7.19 s |
| Medium | 10/18 | 388.81 tok/s | 1.352 s | 54.72 tok/s | 175.86 s |
| Hard | 10/27 | 390.97 tok/s | 1.601 s | 53.77 tok/s | 375.93 s |
| **All** | **33/60** | **387.78 tok/s** | **1.379 s** | **54.08 tok/s** | **223.72 s** |

The mean context was 12,559 tokens. The maximum was 30,058.
Nineteen attempts used all 28,672 output tokens for reasoning. They consumed 77% of request time.
On one matched problem, *Gravity*, Metal generated 53.23 tok/s and Splash generated 52.94 tok/s.
Both exhausted the output budget and failed. [Per-question results](benchmarks/livecodebench-v6.csv) · [Gravity](benchmarks/gravity.csv)

## How we optimized the engine

Codex proposed changes, built candidates and tested them on the Mac.
We compared token IDs, measured request time, and kept separate builds for speed and graded runs.

- **Expert weights.** Ora can use different quantization types for gate and up projections. We preserved both types and packed the expert data together.
- **Prompt processing.** Step 126 uses matrix attention on complete 2,048-token blocks. Partial blocks use the standard path. A separate allocation plan handles 256K.
- **Edits.** The engine finds repeated text and learns local replacements. It checks proposed continuations against the target model.
- **Sampling.** Checkpoint 130 uses the step 123 kernels, a top-20 candidate filter and a 20% DFlash2 confidence cutoff. We checked the sampler on 236 rows.

Matrix attention changed some generated tokens. We kept standard attention for the graded run.
The two builds answer different performance questions. [Method and limits](benchmarks/README.md)

## Run it on Apple Silicon

We tested macOS 26.4, Apple Clang 21 and Python 3.13. Install Xcode Command Line Tools first.
Allow about 45 GB of free storage. The download includes both Ora shards, a draft model and an expert profile.
The local packer creates an additional copy of the model trunk. The repository contains no weights.

```sh
git clone https://github.com/Kotivskyi/qwen4-metal.git
cd qwen4-metal
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/prepare.py --download
make
python tools/check.py --sources
python tools/run.py --rust fresh
python tools/run.py --rust edit
python tools/run.py --prompt "Write a Rust function that merges sorted intervals." --tokens 2048
```

The runner writes generated text to stdout and metrics to stderr. Sampled output includes reasoning.
Each invocation loads the model and warms the engine before starting the request clock.
Use a trusted local machine. This research build targets one model and one request at a time.
[Reproduce the long prompts](benchmarks/README.md#reproduce-the-long-prompts) · [Pinned inputs](weights.json) · [Attribution](NOTICE.md)

## Optional Hermes LoRA

The tables above describe the original engine without adapters. After the base setup, run the following commands
to use the [Hermes adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted/tree/0f0d06794234584b0427724456b676bf9094c340).

```sh
python tools/hermes.py
make build/test-hermes
python tests/check_hermes.py
python tools/run.py --rust fresh --lora .weights/hermes
python tools/run.py --prompt "Write a Rust function that merges sorted intervals." --tokens 2048 --lora .weights/hermes
```

The download adds about 28 MB. The native binaries also accept `--lora DIR`.
Omit that flag to run the base model. The loader accepts only the pinned configuration and tensor file.
It checks both SHA-256 digests and all 80 tensor shapes. Keep both files together.

The adapter changes the target model's Q, K, V and output projections at layers 3, 7, …, 39.
It uses rank 32 and alpha 64. The runtime keeps the factors and intermediate vectors in BF16.
It adds the scaled update to the FP32 base result before rounding to BF16.
The GGUF files, packed weights and DFlash2 draft stay unchanged.
The Python runner uses a single-turn Qwen prompt. The adapter does not install Hermes Agent.

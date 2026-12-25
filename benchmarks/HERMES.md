# Hermes LoRA on the 24 GB M3

On December 25, 2026, we tested the [same Hermes adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted/tree/0f0d06794234584b0427724456b676bf9094c340) on Custom Metal and Splash 1.9.0.
Both engines used Qwen4-35B-A3B Ora 3.5 bpw on one MacBook Pro.

**Metal finished the short Rust edit 1.26 seconds sooner. Splash finished the four coding problems 2.56 seconds sooner.**
Metal passed three problems and Splash passed two. Four problems give too little evidence to rank the engines by answer quality.

[Run with Hermes](../README.md#optional-hermes-lora) · [Per-request measurements](hermes.csv) · [Engine source hashes](hermes-source-hashes.json)

## Rust speed tests

| Task | Engine | Input tokens | Prefill tok/s | TTFT s | Generation tok/s | Request s |
|---|---|---:|---:|---:|---:|---:|
| New code | Metal | 87 | 302.00 | 0.288 | 90.83 | 3.095 |
| New code | Splash | 87 | 275.30 | 0.317 | 82.36 | 3.412 |
| Rename a field | Metal | 463 | 387.10 | 1.196 | 244.24 | 2.240 |
| Rename a field | Splash | 463 | 401.14 | 1.156 | 108.78 | 3.497 |
| Long prompt | Metal | 4,096 | 396.10 | 10.342 | 77.07 | 13.651 |
| Long prompt | Splash | 4,096 | 428.92 | 9.555 | 74.13 | 12.995 |

We used greedy decoding with reasoning off and 256 output tokens per request.
Each short result is the median of three runs of the [same prompt](rust-prompts.json).
We ran the 4,096-token case once per engine. Splash saved 0.79 seconds before the first token.
That saved more time than Metal gained during generation.

Both engines produced identical text on the two short tasks, including the runs without Hermes.
Both returned all three requested tags on the long prompt. Their full responses differed.
We did not grade the Rust code. One control per short prompt cannot establish the cost of the adapter.

## LiveCodeBench v6 pilot

We chose four problems before the test. The set includes problems solved and missed in earlier runs.
Each engine had one attempt per problem. The table shows the grade and output token count, including reasoning.

| Problem ID | Level | Seed | Metal | Splash |
|---|---|---:|---:|---:|
| abc391_b | Easy | 42 | Pass · 216 | Pass · 210 |
| arc195_a | Medium | 92 | Pass · 4,882 | Fail · 6,920 |
| 3677 | Medium | 95 | Pass · 2,470 | Fail · 940 |
| 3739 | Hard | 77 | Fail · 2,201 | Pass · 2,140 |

| Metric | Metal | Splash |
|---|---:|---:|
| Passed | 3/4 | 2/4 |
| Total request time | 162.212 s | 159.656 s |
| Mean time to first token (TTFT) | 1.434 s | 1.539 s |
| Prefill | 376.74 tok/s | 351.34 tok/s |
| Generation | 62.41 tok/s | 66.49 tok/s |
| Output tokens | 9,769 | 10,210 |
| Peak engine memory | 15.658 GiB | 16.191 GiB |

We matched prompt tokens, seeds and grading. We used xhigh reasoning, temperature 0.6, top-k 20 and top-p 0.95.
All eight answers stopped before the 8,192-token limit. The earlier 60-problem run allowed 28,672 tokens per answer.
This pilot tests single-turn coding. It does not measure Hermes Agent performance or the effect of Hermes on scores.

## Measurement method

- We ran one engine at a time with the same base weights, DFlash2 draft, INT8 KV cache and 32,768-token context.
  We requested 17 GiB on each engine. Splash reported a limit of 16.8 GiB.
- TTFT starts at request submission and includes the first reasoning token when present.
  Metal used a local pipe. Splash used local HTTP. Request time excludes model loading and grading.
- Prefill uses each engine's prompt processing timer. Generation counts tokens after the first token.
  For the coding set, we divided total tokens for each phase by total time in that phase.
- Peak memory is the maximum reported native process footprint during the coding set.
  It excludes the separate Splash HTTP process.
- The [CSV](hermes.csv) contains four base controls, 14 adapted Rust requests and eight graded requests.
  Times are in seconds. Rates are in tokens per second. Peak memory is in GiB.
  Run `python tools/check.py --sources` after setup to check the pairs, rates and source files.

## Adapter checks

We verified both adapter file hashes on both engines. The [loader](../src/hermes.hpp) applies rank-32 updates
with scale 2 to 40 attention projections. The [GPU test](../tests/check_hermes.py) compared each projection
with NumPy for 1, 8 and 33 rows. All 120 checks passed across 4,730,880 values.
The largest error relative to the update norm was 0.040%. The loader rejected both damaged test files.

In a separate check, we repeated abc391_b at seed 42 without Hermes.
Enabling Hermes changed the output from 250 to 216 tokens on Metal and from 219 to 210 on Splash.
We tested greedy and sampled inference. We compiled the wide-context binary but did not test Hermes at 256K.

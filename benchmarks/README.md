# M3 benchmark notes

All runs used a MacBook Pro with a base Apple M3 and 24 GB of unified memory.
The benchmark compares our local builds with Splash 1.9.0. It covers one model and one machine.

## Long-context results

| Input | Engine | Runs | Prefill tok/s | TTFT s | Generation tok/s | Total s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | Metal | 2 | 421.85 | 9.710 | 77.12 | 13.017 | 15.165 |
| 4K | Splash | 3 | 419.70 | 9.769 | 74.06 | 13.212 | 16.231 |
| 32K | Metal | 2 | 420.25 | 77.983 | 74.10 | 81.426 | 15.486 |
| 32K | Splash | 3 | 412.01 | 79.568 | 66.92 | 83.379 | 16.219 |
| 64K | Metal | 1 | 422.80 | 155.014 | 66.09 | 158.875 | 15.857 |
| 64K | Splash | 2 | 404.69 | 162.009 | 66.76 | 165.828 | 16.242 |
| 128K | Metal | 1 | 414.60 | 316.204 | 63.04 | 320.257 | 16.155 |
| 128K | Splash | 2 | 395.69 | 331.382 | 62.88 | 335.438 | 16.248 |
| 256K | Metal | 1 | 392.60 | 667.736 | 46.92 | 673.198 | 16.223 |
| 256K | Splash | 2 | 381.67 | 687.108 | 58.53 | 691.464 | 16.285 |

Each K means 1,024 tokens. Each window held the input plus 1,024 tokens.
Each request used a fresh context and 256 greedy outputs with reasoning off.
Both engines used a 17 GiB budget. Splash verified all rows. Its prompt cache hit count was zero.

- Prefill uses each engine's prompt timer.
- Time to first token (TTFT) runs from request submission to the first streamed output. It includes prefill.
- Generation counts 255 tokens between the first and last streamed outputs.
- Total time ends at request completion. It excludes model loading and grading.
- Peak memory is the mean of sampled peak native process footprints. It excludes the Splash HTTP frontend and other system processes.

Step 126 matched the step 118 matrix reference on all seven Metal requests.
Compared with standard attention, 145, 132, 147, 145 and 210 output positions changed across the five sizes.
The prompts test source retrieval and generation speed. They provide no estimate of solution quality.

## Reproduce the long prompts

Prepare and build the engine as shown in the [main README](../README.md).
The fixture generator uses source text from the pinned upstream checkout.
It validates file hashes and token IDs before each request.

```sh
git clone https://github.com/chenwainuo/qwen4_fast.git ../qwen4_fast
git -C ../qwen4_fast checkout --detach d0e0fcf5b2a9223b30fd09f659c98610007fe9f5
python tools/run.py --long-k 32 --csrc ../qwen4_fast/csrc --check-input
python tools/run.py --long-k 32 --csrc ../qwen4_fast/csrc
```

Choose 4, 32, 64, 128 or 256. The runner selects the wide build for 256K.
Use `python tools/check.py` to recalculate the tables without downloading model weights.
Use `--sources` after preparation to check the source against the saved snapshots.

## Short Rust requests

The original run used three repetitions per task, in the order fresh, edit, edit, fresh, fresh, edit.
Both engines produced the same reference text on all six requests each.
The public runner executes one request per process. Short requests use an 8,192-token window on Metal.
A repeated rename gives the proposal engine many matching tokens. These results depend on that workload.

## Graded coding run

The [60 task IDs](livecodebench-v6.csv) define our LiveCodeBench v6 subset. It includes 15 easy, 18 medium and 27 hard questions.
Checkpoint 130 used xhigh reasoning, temperature 0.6, top-p 0.95 and top-k 20. The seed starts at 42 and increases by one.
Each question used a fresh process, a 32,768-token window and a 28,672-token answer limit.
We graded finished answers in isolation. We counted all 19 length stops as failures. Eight other answers failed.
We used Gravity and Twice Subsequence during tuning. This set includes those tasks.

Generation divides the total output tokens after each first token by total generation time.
Prefill divides total input tokens by the sum of input count divided by each engine rate.
Context includes input, reasoning, generated text and any emitted stop token.
The [context intervals](context.csv) split time proportionally when a streamed group crosses a boundary.
Thirty requests continued past 4K. Their remaining 584,537 tokens averaged 54.15 tok/s.

The [separate Gravity comparison](gravity.csv) used 757 input tokens, seed 99 and one request per engine.
Metal took 540.590 s. Splash took 544.175 s. Both hit the length limit.
This single comparison cannot establish a quality difference.

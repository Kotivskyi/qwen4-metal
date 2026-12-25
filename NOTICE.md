# Attribution

This research engine extends [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast/tree/d0e0fcf5b2a9223b30fd09f659c98610007fe9f5) under the [Apache License 2.0](LICENSE).
The original project supplied the Metal runtime, model format, shader code, speculative decoding support and GGUF packer.
We modified the runtime, shader dispatch, memory layout, expert readers, proposal logic, sampling and packing for Ora on the M3.
We moved the generated token rewrite table into a local build step.

The Metal shaders include lookup tables from [llama.cpp](https://github.com/ggml-org/llama.cpp).
The tokenizer uses the Qwen split rule. See the [ggml MIT license](LICENSE-ggml).
The upstream suffix automaton adapts SamLookup from [DankAttn](https://github.com/Dankpaws/DankAttn).
See the [DankAttn MIT license](LICENSE-DankAttn).

[Ora](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) provides the quantized Qwen model.
The [qwen4_fast model release](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) supplies the DFlash2 draft and expert profile.
Model files remain subject to their own terms. Users download them separately.

The optional [Harness Hub Hermes adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted)
is distributed separately by Harness Hub under Apache 2.0. The runtime verifies revision
`0f0d06794234584b0427724456b676bf9094c340` before applying its attention updates.

[Splash](https://github.com/incoai/splash) supplied the comparison engine.
[LiveCodeBench](https://livecodebench.github.io/) supplied the coding benchmark.
We include our measurements and task IDs. We exclude benchmark solutions and hidden tests.

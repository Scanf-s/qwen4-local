# Reference results

These measurements show serving latency, throughput, and VRAM usage on the [reference machine](../README.md#reference-machine) (RTX 3060 Ti, 8 GiB VRAM). To measure your own hardware and server settings, run `python3 -m qwen4 bench`.

The expert placement and batching tables below use one fixed C++ patch prompt (1,482 input tokens, 240 output tokens). That prompt came from a Streambrew coding test, which was later removed from this repository to focus on serving speed and VRAM usage. So `python3 -m qwen4 bench` cannot reproduce these exact numbers. Treat them as reference values for this machine, and use `bench` to compare profiles on your own hardware.

## Serving baseline

| Probe | First visible output | Decode speed |
| --- | ---: | ---: |
| First Korean CI summary, 82 input tokens | 7.44 s | 17.1 tokens/s |
| Two warm runs with prompt caching disabled | 1.09 to 1.19 s | 25.7 to 26.0 tokens/s |

The initial 4K server reached 4,095 tokens and truncated a long Rust answer. A separate 16K server completed a four-turn recall check with 6,202 input tokens and kept the first-turn identifier. It reused 4,135 cached tokens on the last turn. That server ran with 26 GPU layers alongside the first server, so its speed reflected shared VRAM.

A later Rust KV cache generation used high reasoning effort. The server reported 9,505 generated tokens at 22.9 tokens/s over 439 seconds of prompt processing plus decoding, and the output still failed to compile. Keep `--reasoning off` by default for routine coding agent turns, and track pass rate alongside total elapsed time if you enable reasoning.

## Single-server expert placement

Both earlier server instances were stopped. The GPU had 6,863 MiB free before loading the model. Each run used one 16K slot, six CPU threads, `-ngl all`, and disabled both reasoning and prompt caching. Every run used the same fixed C++ patch prompt (1,482 input tokens, 240 output tokens), with one warm-up request followed by three timed requests.

| Expert placement | First token, median | Prefill, median | Decode, median | Total, median | Minimum free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| All experts on CPU | 12.37 s | 119.84 tok/s | 26.42 tok/s | 21.42 s | 3,406 MiB |
| First 38 layers' experts on CPU | 11.92 s | 124.37 tok/s | 27.09 tok/s | 20.35 s | 2,530 MiB |
| First 36 layers' experts on CPU | 11.33 s | 130.89 tok/s | 28.18 tok/s | 19.81 s | 1,676 MiB |
| First 34 layers' experts on CPU | 10.61 s | 139.78 tok/s | 29.90 tok/s | 18.63 s | 805 MiB |

The 34-layer setting cut total response time by 13% for this request. The 36-layer setting cut it by 7.5% while leaving 871 MiB more GPU memory free.

## Prompt batching and multi-token prediction

The follow-up series used the same 1,482-input / 240-output prompt, single 16K slot, and warm-up protocol, with `--cache-ram 512 --ctx-checkpoints 2` and prompt caching disabled per timed request. MTP used a pinned `Q4_0` draft model on the GPU, up to three draft tokens, and a draft microbatch of 128 tokens, keeping the first 36 layers' experts on the CPU to leave room for draft buffers. [Pinned draft model](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/d41263c/mtp-Qwen4-35B-A3B-Q4_0.gguf)

| Expert layers on CPU | Batch / microbatch | MTP | First token, median | Prefill, median | Decode, median | Total, median | Minimum free VRAM |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 34 | 256 / 128 | Off | 11.01 s | 134.68 tok/s | 29.90 tok/s | 19.16 s | 569 MiB |
| 34 | 512 / 256 | Off | 6.80 s | 218.02 tok/s | 30.16 tok/s | 14.58 s | 628 MiB |
| 36 | 256 / 128 | On | 11.45 s | 129.47 tok/s | 37.63 tok/s | 17.80 s | 600 MiB |
| 36 | 512 / 256 | On | 6.85 s | 216.38 tok/s | 37.37 tok/s | 13.28 s | 746 MiB |

Doubling the batch and microbatch cut time to first token by 38% and total latency by 24% at the same expert placement. The combined batch and MTP profile cut total latency by 31% from the follow-up baseline and accepted 160 of 237 draft tokens (68%) in each timed run. The first three rows started with 6,683 MiB free VRAM, and the combined profile ran in a second series starting with 6,422 MiB free VRAM. Minimum free VRAM includes host desktop GPU usage, which varied during sampling.

On the combined profile, the 6,104-token Rust follow-up recalled the initial tracking ID in both runs. With `cache_prompt=true`, the server reused 4,076 cached tokens and finished in **7.21 s**. With caching disabled, it processed all 6,104 input tokens in **22.72 s**.

To start the combined server profile with the `qwen4` launcher:

```sh
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --batch-size 512 --microbatch-size 256 --mtp
```

## Reproduce metrics on your machine

Use the built-in benchmark command against any running `qwen4 serve` instance to measure throughput, latency, GPU VRAM, and OpenAI tool-calling readiness without external repositories:

```sh
python3 -m qwen4 bench
python3 -m qwen4 bench --runs 5 --json
```

`bench` runs one warm-up request, executes three timed streaming requests with prompt caching disabled, and polls `nvidia-smi` to capture peak used and minimum free VRAM. A separate `read_file` request with `tool_choice=required` checks the response format and arguments. The [OpenCode session](https://github.com/Scanf-s/agent-rangers/blob/main/docs/agents.md#verified-opencode-session) checks tool selection and execution in the agent itself.

With the combined batch and MTP profile, `python3 -m qwen4 bench --max-tokens 128` reached a median **3.01 s** to first token, **172.48 tok/s** prefill, **31.62 tok/s** decode, and **7.06 s** total. Each run processed 519 input tokens and reached the 128-token output cap. Peak used VRAM was **7,265 MiB**, the minimum reported free VRAM was **760 MiB**, and the `read_file` format check passed.

## Where to tune next

1. **Use one server for steady-state comparisons.** Running two servers at once left only 818 MiB free on the GPU. Use one server and one slot (`-np 1`) when comparing latency or running local agent sessions.
2. **Choose expert placement for your available VRAM.** `--cpu-expert-layers 34` was fastest without MTP, while `36` leaves headroom for MTP or shared desktop apps. The launcher passes `--n-cpu-moe N` to `llama.cpp`, keeping the first `N` layers' experts on the CPU. The table below estimates model, context, and compute buffers from the pinned GGUF using `llama-fit-params --fit-print on`, `-ngl all`, and the default batch settings. [llama.cpp placement options](https://github.com/ggml-org/llama.cpp/blob/b13024/tools/server/README.md)

   | Expert placement | Estimated VRAM | Increase from all experts on CPU |
   | --- | ---: | ---: |
   | `--cpu-moe` | 3,212 MiB | Baseline |
   | `--n-cpu-moe 38` | 4,076 MiB | +864 MiB |
   | `--n-cpu-moe 36` | 4,940 MiB | +1,728 MiB |
   | `--n-cpu-moe 34` | 5,804 MiB | +2,592 MiB |
   | `--n-cpu-moe 32` | 6,668 MiB | +3,456 MiB |

3. **Match CPU threads to your CPU.** The reference runs used six threads on a six-core CPU. The launcher passes `--threads N` to both `-t` and `-tb`. On another CPU, start with its physical core count and compare the results with `bench`.
4. **Keep agent turns scoped and cache-friendly.** In OpenCode and Orca, keep prompts focused on specific files and preserve the session prefix so `llama-server` reuses KV cache across follow-up turns.
5. **Watch host memory paging under WSL2.** If warm requests show sustained swap activity in `vmstat 1`, allocate more RAM to WSL2 so mapped MoE weights stay resident in host memory.

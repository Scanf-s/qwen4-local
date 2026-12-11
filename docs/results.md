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

`bench` runs one warm-up request, executes three timed streaming requests with prompt caching disabled, and polls `nvidia-smi` to capture peak used and minimum free VRAM. A separate `read_file` request with `tool_choice=required` checks the response format and arguments. This check covers the API response only. It does not test how an agent chooses and runs tools.

With the combined batch and MTP profile on WSL2, `python3 -m qwen4 bench --max-tokens 128` reached a median **3.01 s** to first token, **172.48 tok/s** prefill, **31.62 tok/s** decode, and **7.06 s** total. Each run processed 519 input tokens and reached the 128-token output cap. Peak used VRAM was **7,265 MiB**, the minimum reported free VRAM was **760 MiB**, and the `read_file` format check passed.

## Native Ubuntu Linux tuning (same hardware)

Running directly on native Ubuntu 24.04 (kernel `7.0.0-44-generic`, NVIDIA driver `595.112.07`, CUDA 13.2) on the same RTX 3060 Ti and Ryzen 5 5600X removed WSL2 GPU virtualization overhead, exposed all **46 GiB** of host RAM (44 GiB available), and left about **8,098 MiB** of VRAM free before loading (~94 MiB desktop usage). All runs below used the built-in `qwen4 bench` prompt (518 to 519 input tokens), 1 warm-up run, 3 timed runs with `cache_prompt=false`, `LLAMA_ARG_CACHE_RAM=512`, `LLAMA_ARG_CTX_CHECKPOINTS=2` (for batching and MTP runs), and `--max-tokens 128` unless noted. Every passing run also passed the `read_file` tool-calling check.

### Native vs WSL2 baseline (identical flags)

| Profile (`mmap`, `lazy-mode on`, 6 threads) | TTFT | Prefill | Decode | Total | Peak VRAM | Min free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WSL2 Fastest (`36` CPU, `512/256`, MTP `n=3`) | 3.01 s | 172.48 tok/s | 31.62 tok/s | 7.06 s | 7,265 MiB | 760 MiB |
| Native: All experts on CPU (`256/128`, MTP off) | 3.59 s | 144.45 tok/s | 38.72 tok/s | 6.89 s | 3,515 MiB | 4,326 MiB |
| Native: `36` CPU layers (`256/128`, MTP off) | 3.27 s | 158.31 tok/s | 41.53 tok/s | 6.36 s | 5,238 MiB | 2,603 MiB |
| Native: `34` CPU layers (`512/256`, MTP off) | 2.23 s | 232.60 tok/s | 42.74 tok/s | 5.22 s | 6,128 MiB | 1,713 MiB |
| Native: `36` CPU layers (`512/256`, MTP `n=3`) | 2.36 s | 219.31 tok/s | 44.43 tok/s | 5.24 s | 6,136 MiB | 1,705 MiB |

### Deeper GPU expert placement (`512/256`, `mmap`, 6 threads)

Moving each MoE expert layer from CPU to GPU used about 432 MiB of VRAM. Native Ubuntu reached `31` CPU layers without MTP and `33` CPU layers with MTP before hitting CUDA allocation limits (`30` without MTP and `32` with MTP failed with CUDA OOM).

| CPU expert layers | MTP | TTFT | Prefill | Decode | Total | Peak VRAM | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Off | 2.09 s | 248.08 tok/s | 43.05 tok/s | 5.06 s | 6,992 MiB | 849 MiB |
| 31 | Off | 2.04 s | 253.80 tok/s | 44.76 tok/s | 4.90 s | 7,426 MiB | 415 MiB |
| 35 | On (`n=3`) | 2.31 s | 224.24 tok/s | 46.85 tok/s | 5.04 s | 6,568 MiB | 1,273 MiB |
| 34 | On (`n=3`) | 2.24 s | 231.35 tok/s | 45.83 tok/s | 5.03 s | 7,000 MiB | 841 MiB |
| 33 | On (`n=3`) | 2.18 s | 238.05 tok/s | 46.83 tok/s | 4.91 s | 7,432 MiB | 409 MiB |

### Batching and MTP draft depth (`34` CPU layers, `1024/512`, `mmap`, 6 threads)

Raising batch and microbatch from `512 / 256` to `1024 / 512` added under 100 MiB of VRAM while cutting TTFT by 28%. Lowering `--mtp-draft-tokens` (`--spec-draft-n-max`) from `3` to `2` raised draft acceptance from `51%` to `70%` and lifted decode speed to `55.90 tok/s`. Drafting 4 or 5 tokens caused rejected tokens to bottleneck CPU MoE verification.

| `--mtp-draft-tokens` | Draft acceptance | TTFT | Prefill | Decode | Total | Min free VRAM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 168/210 (80%) | 1.64 s | 316.24 tok/s | 52.96 tok/s | 4.08 s | 746 MiB |
| **2** | **222/318 (70%)** | **1.62 s** | **320.15 tok/s** | **55.90 tok/s** | **3.91 s** | **744 MiB** |
| 3 | 228/444 (51%) | 1.62 s | 318.97 tok/s | 48.58 tok/s | 4.26 s | 744 MiB |
| 4 | 210/672 (31%) | 1.62 s | 318.97 tok/s | 37.41 tok/s | 5.05 s | 742 MiB |
| 5 | 210/837 (25%) | 1.62 s | 319.16 tok/s | 33.16 tok/s | 5.48 s | 740 MiB |

### Thread count and CPU weight repacking (`--load-mode none`)

On the 6-core / 12-thread Ryzen 5 5600X (`34` CPU layers, `1024/512`, MTP `n=2`):

- **Threads:** `4` to `8` threads stayed fast (`3.90 s` to `3.91 s` under `mmap`), while `12` threads (`-t 12 -tb 12` or even `-t 6 -tb 12`) dropped decode from `55.90` to `47.85` to `48.39 tok/s` because speculative batch verification uses `-tb` and suffers from SMT contention.
- **Model loading (`--load-mode none --lazy-mode off`):** Disabling `mmap` allows `llama.cpp` to repack CPU-offloaded MoE weights into memory (`23.6 s` load, ~27.2 GiB RSS, zero major page faults after load). With `8` threads, TTFT dropped to **1.09 s**, prefill jumped to **476.98 tok/s** (+49%), decode reached **56.86 tok/s**, and total time fell to **3.34 s** (`7,127 MiB` peak, `714 MiB` free VRAM).

### KV cache quantization and 32K to 64K context (`--load-mode none`, `1024/512`, MTP `n=2`)

| Context | KV type | CPU layers | Draft acceptance | TTFT | Prefill | Decode | Total | Peak VRAM | Min free VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | `f16` | 34 | 222/318 (70%) | 1.09 s | 476.98 tok/s | **56.86 tok/s** | **3.34 s** | 7,127 MiB | 714 MiB |
| 16,384 | `q8_0` | 34 | 207/345 (60%) | 1.10 s | 471.77 tok/s | 52.10 tok/s | 3.55 s | 6,949 MiB | 892 MiB |
| 32,768 | `f16` | 34 | 222/318 (70%) | 1.12 s | 463.74 tok/s | 51.57 tok/s | 3.60 s | 7,569 MiB | 272 MiB |
| 32,768 | `q8_0` | 34 | 207/345 (60%) | 1.10 s | 470.05 tok/s | 50.51 tok/s | 3.64 s | 7,239 MiB | 602 MiB |
| 65,536 | `q8_0` | 36 | 207/345 (60%) | 1.14 s | 452.80 tok/s | 50.41 tok/s | 3.68 s | 6,983 MiB | 858 MiB |

With `--reasoning off` and `--max-tokens 256`, both the 16K `f16` champion (`34` CPU layers, `8` threads: `1.11 s` TTFT, `468.83 tok/s` prefill, `50.43 tok/s` decode, `6.18 s` total, `714 MiB` free VRAM) and the 64K `q8_0` profile (`35` CPU layers, `8` threads: `1.13 s` TTFT, `459.29 tok/s` prefill, `52.37 tok/s` decode, `6.05 s` total, `430 MiB` free VRAM) passed both OpenAI tool calling and the 4-turn `context-check` recall test (6,159 input tokens, recalling `RCACHE-517` in 7.0 s to 7.5 s on Turn 4).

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

3. **Match CPU threads to physical cores (or slightly above, not full SMT).** On the 6-core Ryzen 5 5600X, `6` to `8` threads performed best. Setting `12` threads hurt MTP decode speed because speculative verification runs on `-tb` and contends across hyperthreads.
4. **Use `--load-mode none` when you have 32+ GiB of host RAM.** Disabling `mmap` allows `llama.cpp` to repack CPU-offloaded MoE weights and gave a +49% prefill speedup on native Ubuntu. Keep `--load-mode mmap` on WSL2 or smaller-RAM hosts so the OS can page inactive weights instead of running out of memory.
5. **Use `--mtp-draft-tokens 2` with MTP, and `--kv-cache-type q8_0` for 32K to 64K contexts.** At 16K, `f16` KV cache preserves higher draft acceptance (70% vs 60%). At 32K to 64K, `q8_0` KV cache keeps VRAM headroom safe for MTP on an 8 GiB GPU.
6. **Keep agent turns scoped and cache-friendly.** Keep prompts focused on specific files and preserve the session prefix so `llama-server` reuses KV cache across follow-up turns.
7. **Watch host memory paging under WSL2.** If warm requests show sustained swap activity in `vmstat 1`, allocate more RAM to WSL2 so mapped MoE weights stay resident in host memory.

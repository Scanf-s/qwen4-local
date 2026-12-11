# Qwen4-3060ti

Run and tune **Qwen4-35B-A3B (`Q4_K_M`, ~32.9 GB)** locally on an 8 GiB consumer NVIDIA GPU with `llama.cpp`. This repository provides a Python CLI for verified setup, serving, and benchmarking, along with measured performance results and a C++ coding evaluation.

The server exposes an OpenAI-compatible API with native tool calling, so local coding agents and other OpenAI clients can connect to it directly.

[Abstract](#Abstract) | [Key results](#key-results) | [Quick start](#quick-start) | [Choose a launch command](#choose-a-launch-command) | [Reference machine](#reference-machine) | [Repository layout](#repository-layout)

## Abstract

1. **Built a reproducible local stack (`qwen4` CLI):** Wrapped pinned `llama.cpp` `b13024` (CUDA 12.8) and `Qwen4-35B-A3B` (`Q4_K_M`, revision `d41263c`) with resumable downloads, SHA-256 verification, and a 16,384-token OpenAI-compatible server with `--jinja` tool calling.
2. **Tuned latency and VRAM for an 8 GiB GPU:** Tested expert placement, prompt batching, and the optional `Q4_0` multi-token prediction (MTP) draft model on an RTX 3060 Ti under WSL2, then re-ran and extended the sweep on native Ubuntu on the same hardware (46 GiB visible RAM) with CPU weight repacking (`--load-mode none`), 2-token MTP drafting, and 64K `q8_0` KV context.
3. **Added built-in checks (`bench` and `context-check`):** Built commands to measure time to first token (TTFT), prefill and decode speed, GPU VRAM usage via `nvidia-smi`, OpenAI tool-call formatting, and multi-turn recall past 4,096 tokens.
4. **Tested real coding tasks:** Evaluated Qwen4-35B-A3B on six C++ development tasks in an isolated copy of a local repository, checking every patch with the compiler and CTest.

![How a 32.9 GB model runs on an 8 GiB GPU](docs/assets/memory-architecture.svg)

## Key results

### 1. Speed and VRAM tuning

Keeping all MoE experts on the CPU works on an 8 GiB GPU and leaves 3,406 MiB of VRAM free, but responses take 21.42 s on the reference prompt. Combining GPU expert placement, larger prompt batches, and MTP cut median latency by **38%** (from **21.42 s** to **13.28 s**) while still leaving **746 MiB** of free VRAM. This combination also increased prefill speed by **1.8x** (to **216.38 tok/s**) and decode speed by **41%** (to **37.37 tok/s**).

| Step / Profile | What changed | Median latency | Prefill | Decode | Min free VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **Baseline (most free VRAM)** | All experts on CPU, 256 / 128 batch, MTP off | 21.42 s | 119.84 tok/s | 26.42 tok/s | 3,406 MiB |
| **Shared GPU** | First 36 expert layers on CPU (rest on GPU) | 19.81 s (-7.5%) | 130.89 tok/s | 28.18 tok/s | 1,676 MiB |
| **Expert placement only** | First 34 expert layers on CPU | 18.63 s (-13.0%) | 139.78 tok/s | 29.90 tok/s | 805 MiB |
| **Dedicated GPU** | 34 CPU expert layers + 512 / 256 batch | 14.58 s (-31.9%) | 218.02 tok/s | 30.16 tok/s | 628 MiB |
| **Fastest (batch + MTP)** | 36 CPU expert layers + 512 / 256 batch + MTP | **13.28 s (-38.0%)** | **216.38 tok/s** | **37.37 tok/s** | **746 MiB** |

What each step contributed:

- **Expert placement:** Moving the last four to six MoE expert layers onto the GPU cut total latency by 7.5% to 13.0% by using spare VRAM.
- **Larger prompt batching:** Doubling the batch and microbatch from `256 / 128` to `512 / 256` cut time to first token by 38% (from 11.01 s to 6.80 s at 34 CPU expert layers) and lifted prefill past 216 tok/s.
- **Multi-token prediction (MTP):** Adding the 1.09 GB `Q4_0` draft model accepted 160 of 237 draft tokens (68%) per timed run and lifted decode speed from ~30 tok/s to 37.37 tok/s. This profile keeps 36 expert layers on the CPU to leave VRAM for the draft buffers.

![Step-by-step latency and decode speed gains](docs/assets/tuning-progression.svg)

#### How these numbers were measured

- All rows ran on the [reference machine](#reference-machine) with `--gpu-layers all`, a 16,384-token context, six CPU threads, reasoning off, and prompt caching off. Each row used one fixed C++ patch prompt (1,482 input tokens, 240 output tokens), one warm-up request, and the median of three timed requests.
- The first three rows used default `llama.cpp` cache settings. The last two rows came from a follow-up series that set `LLAMA_ARG_CACHE_RAM=512` and `LLAMA_ARG_CTX_CHECKPOINTS=2`, where the 34-layer, `256 / 128` baseline took 19.16 s (making the combined batch and MTP profile 31% faster within that series).
- The patch prompt came from a Streambrew coding test that is no longer part of this repository. `python3 -m qwen4 bench` uses a shorter built-in prompt (519 input tokens on this model), so its absolute numbers differ. On the fastest profile under WSL2, `python3 -m qwen4 bench --max-tokens 128` reached **3.01 s** TTFT, **172.48 tok/s** prefill, **31.62 tok/s** decode, **7.06 s** total, **760 MiB** min free VRAM, and passed the `read_file` tool-call check.
- See [docs/results.md](docs/results.md) for the full measurements and tuning notes.

#### Native Ubuntu Linux results (same hardware)

Running on native Ubuntu on the same RTX 3060 Ti and Ryzen 5 5600X exposes all 46 GiB of host RAM (vs ~23 GiB in WSL2) and leaves ~8.0 GiB of VRAM free before loading. On `python3 -m qwen4 bench --max-tokens 128`, combining native execution with `--load-mode none` (enabling `llama.cpp` CPU weight repacking), `1024 / 512` batching, `8` threads, `34` CPU expert layers, and `--mtp-draft-tokens 2` cut total latency by **53%** compared to WSL2 (from **7.06 s** to **3.34 s**):

| Profile (`qwen4 bench --max-tokens 128`) | TTFT | Prefill | Decode | Total | Min free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **WSL2 Fastest** (`36` CPU, `512/256`, MTP `n=3`, `mmap`) | 3.01 s | 172.48 tok/s | 31.62 tok/s | 7.06 s | 760 MiB |
| **Native Ubuntu, identical flags** | 2.36 s | 219.31 tok/s | 44.43 tok/s | 5.24 s | 1,705 MiB |
| **Native 16K Fastest** (`34` CPU, `1024/512`, `8` thr, MTP `n=2`, `--load-mode none`) | **1.09 s** | **476.98 tok/s** | **56.86 tok/s** | **3.34 s** | **714 MiB** |
| **Native 64K Long-Context** (`36` CPU, `1024/512`, MTP `n=2`, `--load-mode none`, `q8_0` KV) | 1.14 s | 452.80 tok/s | 50.41 tok/s | 3.68 s | 858 MiB |

What drove the native Linux gains:

- **CPU weight repacking (`--load-mode none`):** `mmap` prevents `llama.cpp` from repacking CPU-offloaded MoE tensors. With 46 GiB RAM available, `--load-mode none` (which defaults `--lazy-mode` to `off`) lifted prefill from `320 tok/s` to `477 tok/s` (+49%) at ~27 GiB RSS with zero major page faults during steady-state runs.
- **2-token MTP drafting (`--mtp-draft-tokens 2`):** Lowering the draft limit from `3` to `2` lifted acceptance from `51%` to `70%` and raised decode speed from `48.58 tok/s` to `56.86 tok/s`.
- **`q8_0` KV cache for 32K to 64K context:** At 16K, `f16` KV keeps higher MTP acceptance (`70%` vs `60%`). At 64K, `--kv-cache-type q8_0` fits cleanly on 8 GiB VRAM alongside MTP and passed both tool calling and the 4-turn `context-check` recall test (at 35 CPU layers, `430 MiB` free VRAM).

### 2. Long-context recall and prompt caching

On the fastest profile, a four-turn Rust prompt with 6,104 input tokens recalled the initial tracking ID in both test runs. With prompt caching enabled (`cache_prompt=true`), the server reused 4,076 cached tokens and finished in **7.21 s**, compared to **22.72 s** without caching.

### 3. Real-world C++ coding evaluation

I also tested Qwen4-35B-A3B on six C++ tasks against an isolated `streambrew` snapshot (`ef8896f`), verifying every result with the local compiler and CTest.

![Real-world C++ coding evaluation across six tasks](docs/assets/coding-eval-summary.svg)

- **Worked well with focused context:** The model produced a minimal single-file bug fix in 22 s (passing 3 existing CTests) and caught an end-of-stream buffering bug during code review in 13 s (confirmed with a dedicated reproduction test). It also diagnosed a CTest failure and wrote a C++ regression test that caught three injected bugs once given compiler error logs.
- **Needed scoping or retries:** The model failed an open-ended exploration task until I provided the file range containing the `request_stop()` declaration. A two-file CLI feature hit output limits and compile errors when requested all at once, but passed 3 CTests and 21 CLI checks after splitting the parser and wiring into separate steps with compiler feedback.
- **Measurement scope:** These coding tests ran on an earlier 4,096-token server setup before switching to the 16,384-token context and tuned profiles above. See [evaluation/RESULTS.md](evaluation/RESULTS.md) (written in Korean) for the full task log and practical usage guidelines.

## Quick start

### Prerequisites

- **OS:** Linux x86-64 or WSL2 with a working NVIDIA driver
- **Tools:** Python 3.12+ and `curl`
- **Disk space:** About 36 GB free (about 37 GB with the optional 1.09 GB MTP draft model)

### 1. Download assets and start the server

Run these commands from the repository root:

```sh
python3 -m qwen4 setup
python3 -m qwen4 serve
```

- **Local chat UI:** [http://127.0.0.1:8080](http://127.0.0.1:8080)
- **OpenAI-compatible API:** `http://127.0.0.1:8080/v1` with model ID `qwen4` and a 16,384-token context

`setup` downloads the pinned [llama.cpp CUDA 12.8 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13024) and [three GGUF shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/d41263c) into `downloads/`, `runtime/`, and `models/` at the repository root. It resumes partial downloads and verifies SHA-256 checksums before moving files into place.

<details>
<summary>How download verification and caching work</summary>

`setup` saves each checksum result in a `<file>.verified` file next to the downloaded file. Later runs skip hashing when the file's inode, size, modification time, and change time have not changed. This cache detects ordinary changes to trusted local files, not deliberate tampering. To hash the archives, the model shards, and (with `--mtp`) the MTP draft model again, run `python3 -m qwen4 setup --verify`. `setup` does not hash the extracted runtime files.

</details>

### 2. Benchmark speed, VRAM, and tool calling

While the server is running, measure TTFT, prefill tok/s, decode tok/s, peak and minimum free VRAM (via `nvidia-smi`), and OpenAI tool-calling readiness in one command:

```sh
python3 -m qwen4 bench
```

To save raw metrics as JSON, pass `--json` (for example, `python3 -m qwen4 bench --json > bench.json`). To verify four-turn recall past 4,096 input tokens, run `python3 -m qwen4 context-check`.

### 3. Reuse existing assets or change the port (optional)

If you already downloaded the files elsewhere, point `serve` to a directory that contains `runtime/` and `models/` in the same layout:

```sh
python3 -m qwen4 serve --assets /path/to/existing/assets --port 8081
```

If you change the port, model ID, or context size, update your client settings to match: the base URL (`http://127.0.0.1:<port>/v1`), the model ID, and the context limit.

## Choose a launch command

Pick a profile based on how much GPU memory you want to keep free for other applications. The chart below shows how moving MoE expert layers onto the GPU trades free VRAM for lower latency with the default `256 / 128` batch and MTP off.

![Single-server expert placement on RTX 3060 Ti](docs/assets/expert-placement.svg)

All four profiles below use `--gpu-layers all`, a 16,384-token context, and six CPU threads.

| Profile | Best for | Expert layers on CPU | Batch / microbatch | MTP | Median latency | Decode speed | Min free VRAM |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Most free VRAM** | Running other heavy GPU workloads | All | 256 / 128 | Off | 21.42 s | 26.42 tok/s | 3,406 MiB |
| **Shared GPU** | Everyday desktop use with faster replies | First 36 | 256 / 128 | Off | 19.81 s | 28.18 tok/s | 1,676 MiB |
| **Dedicated GPU** | Fast prefill without the draft model | First 34 | 512 / 256 | Off | 14.58 s | 30.16 tok/s | 628 MiB |
| **Fastest** | Lowest latency and highest decode speed | First 36 | 512 / 256 | On | **13.28 s** | **37.37 tok/s** | 746 MiB |

If you choose the **Fastest** profile, download the optional 1.09 GB MTP draft model first with `python3 -m qwen4 setup --mtp`.

```sh
# Most free VRAM
python3 -m qwen4 serve --gpu-layers all

# Shared GPU
python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36

# Dedicated GPU
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 512 --microbatch-size 256

# Fastest (WSL2 / low-RAM hosts)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --batch-size 512 --microbatch-size 256 --mtp

# Native Linux Fastest 16K (hosts with 32+ GiB RAM, 714 MiB free VRAM)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --mtp --mtp-draft-tokens 2

# Native Linux 64K Long-Context (hosts with 32+ GiB RAM, 858 MiB free VRAM)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --context 65536 --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --kv-cache-type q8_0 --mtp --mtp-draft-tokens 2
```

Add `--reasoning off` to any profile for faster routine coding turns and `python3 -m qwen4 context-check` runs (the launcher sets `--reasoning-effort off` automatically to match Qwen4's chat template).

Notes for tuning on your own hardware:

- Running `python3 -m qwen4 serve` without options also keeps all experts on the CPU, but it passes `--gpu-layers auto` so `llama.cpp` chooses how many layers to place on the GPU. The measurements above did not include this default.
- If you need a smaller context window or more VRAM headroom, pass `--context 8192` or `--gpu-layers 26`.
- The reference CPU has six cores. On a different CPU, pass `--threads` with its physical core count and compare results with `python3 -m qwen4 bench`.
- See the [expert placement comparison](docs/results.md#single-server-expert-placement) and the [batching and MTP comparison](docs/results.md#prompt-batching-and-multi-token-prediction) for full tuning details.

## Default llama.cpp settings

The [launcher](qwen4/server.py) starts `llama-server` with these defaults. For full flag descriptions, see the [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/b13024/tools/server/README.md).

| Area | Default flags | Purpose |
| --- | --- | --- |
| **Tool calling** | `--jinja` | Enable Qwen4's native Jinja chat and tool-calling templates, which OpenAI tool calls require. |
| **Context and slots** | `-c 16384 -np 1` | One chat slot with 16,384 tokens shared by history, tool schemas, input, and output. |
| **CPU/GPU placement** | `--cpu-moe -ngl auto` | Keep MoE experts in host memory and let `llama.cpp` place other layers on the GPU. |
| **Model loading** | `--load-mode mmap --lazy-mode on` | Memory-map the GGUF shards and read rows of the large per-layer embedding table on demand. Pass `--load-mode none` on hosts with 32+ GiB RAM to enable CPU weight repacking (defaults `--lazy-mode` to `off`). |
| **CPU threads** | `-t 6 -tb 6` | Use six CPU threads for generation and prompt processing. Change both values with `--threads N`. |
| **Prompt batching** | `-b 256 -ub 128 -fa auto` | Use batches up to 256 tokens, microbatches up to 128, and automatic Flash Attention selection. |
| **KV cache type** | `f16` (server default) | Keep full `f16` KV precision by default. Pass `--kv-cache-type q8_0` (sets `-ctk` and `-ctv`) to save VRAM at 32K to 64K contexts. |
| **MTP drafting** | Off (`--spec-draft-n-max 3` with `--mtp`) | Enable the optional `Q4_0` draft model with `--mtp`, and tune draft length with `--mtp-draft-tokens N` (`2` is fastest on native Linux). |
| **Reasoning** | `--reasoning on --reasoning-effort high` | Enable thinking at high effort by default. Override with `--reasoning off` (which sets effort to `off` automatically) or `--reasoning-effort`, or per request with `reasoning_effort` or `chat_template_kwargs`. |

## Reference machine

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM |
| **CPU** | AMD Ryzen 5 5600X, 6 cores and 12 threads |
| **RAM** | 48 GB physical (about 23 GiB visible in WSL2, 46 GiB visible on native Ubuntu) |
| **OS** | Ubuntu 24.04.5 LTS on WSL2 (earlier series) and native Ubuntu 24.04 with NVIDIA driver `595.112.07` / CUDA 13.2 (native series) |
| **Runtime** | `llama.cpp` `b13024`, Ubuntu x64 CUDA 12.8 build |
| **Model** | `ggml-org` Qwen4-35B-A3B `Q4_K_M`, GGUF revision `d41263c` (~32.9 GB across three shards, plus optional 1.09 GB `Q4_0` MTP draft) |

## Repository layout

| Path | Responsibility |
| --- | --- |
| [`qwen4/`](qwen4/) | Verified downloads with a checksum cache, `llama-server` launcher, `bench`, and `context-check` |
| [`tests/`](tests/) | Unit tests for downloads, checksum cache, `llama-server` CLI args, benchmark metrics, SSE parsing, VRAM sampling, tool-call checks, and context checks (`python3 -m unittest discover -s tests`) |
| [`docs/`](docs/) | Measured results ([`results.md`](docs/results.md)) and SVG charts |
| [`evaluation/`](evaluation/) | C++ coding evaluation scripts and their [results](evaluation/RESULTS.md) |
| [`serve.sh`](serve.sh) | Standalone `llama-server` launch script without `--jinja` (use `python3 -m qwen4 serve` for agent tool calls) |
| `models/`, `runtime/`, `downloads/` | Git-ignored model weights, runtimes, and archives |
| `experiments/`, `evaluation/work/` | Git-ignored measurement runs, old server logs, and evaluation work directories |

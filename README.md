# Qwen4-3060ti

Run and tune **Qwen4-35B-A3B (`Q4_K_M`, ~32.9 GB)** locally on an 8 GiB consumer NVIDIA GPU with `llama.cpp`. This repository provides a Python CLI for verified setup, serving, and benchmarking on native Linux (and WSL2), along with measured performance results and a C++ coding evaluation.

The server exposes an OpenAI-compatible API with native tool calling, so local coding agents and other OpenAI clients can connect to it directly.

[Abstract](#abstract) | [Key results](#key-results) | [Quick start](#quick-start) | [Choose a launch command](#choose-a-launch-command) | [Default llama.cpp settings](#default-llamacpp-settings) | [Reference machine](#reference-machine) | [Repository layout](#repository-layout)

## Abstract

1. **Built a reproducible local stack (`qwen4` CLI):** Wrapped pinned `llama.cpp` `b13024` (CUDA 12.8) and `Qwen4-35B-A3B` (`Q4_K_M`, revision `d41263c`) with resumable downloads, SHA-256 verification, and a 16K to 64K OpenAI-compatible server with `--jinja` tool calling.
2. **Tuned latency, memory, and context on native Ubuntu (8 GiB VRAM, 46 GiB RAM):** Combined GPU expert placement (`34` CPU expert layers), `1024 / 512` prompt batching, 2-token MTP drafting (`--mtp-draft-tokens 2`), 8 CPU threads, and CPU weight repacking (`--load-mode none`) to cut median `qwen4 bench` latency by **51.5%** over the native all-CPU baseline (and **2.11x** over the earlier WSL2 Fastest profile), while also fitting a **64K context** with `q8_0` KV cache.
3. **Added built-in checks (`bench` and `context-check`):** Built commands to measure time to first token (TTFT), prefill and decode speed, GPU VRAM usage via `nvidia-smi`, OpenAI tool-call formatting, and multi-turn recall past 4,096 tokens.
4. **Tested real coding tasks:** Evaluated Qwen4-35B-A3B on six C++ development tasks in an isolated copy of a local repository, checking every patch with the compiler and CTest.

![How a 32.9 GB model runs on an 8 GiB GPU](docs/assets/memory-architecture.svg)

## Key results

### 1. Speed and VRAM tuning (Native Ubuntu)

All primary results below come from the built-in `python3 -m qwen4 bench --max-tokens 128` benchmark (518 input tokens, 128 output tokens, 1 warm-up run, median of 3 timed runs with `cache_prompt=false`, plus the required `read_file` tool-call check).

Keeping all MoE experts on the CPU leaves 4,326 MiB of VRAM free and finishes in **6.89 s** (`38.72 tok/s` decode). Combining GPU expert placement, `1024 / 512` batching, 2-token MTP drafting, 8 CPU threads, and `--load-mode none` CPU weight repacking cut total latency by **51.5%** (from **6.89 s** to **3.34 s**) while leaving **714 MiB** of free VRAM. This setup lifted prefill speed by **3.3x** (to **476.98 tok/s**) and decode speed by **47%** (to **56.86 tok/s**).

| Step / Profile (`qwen4 bench --max-tokens 128`) | What changed | TTFT | Prefill | Decode | Total | Min free VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **1. Baseline (most free VRAM)** | All experts on CPU, `256 / 128`, `mmap`, MTP off | 3.59 s | 144.45 tok/s | 38.72 tok/s | 6.89 s | 4,326 MiB |
| **2. GPU experts + batch** | `34` CPU layers, `512 / 256`, `mmap`, MTP off | 2.23 s | 232.60 tok/s | 42.74 tok/s | 5.22 s (-24.2%) | 1,713 MiB |
| **3. Larger batch + MTP (`n=3`)** | `34` CPU layers, `1024 / 512`, `mmap`, MTP `n=3` | 1.62 s | 318.97 tok/s | 48.58 tok/s | 4.26 s (-38.2%) | 744 MiB |
| **4. Tune MTP to `n=2`** | `34` CPU layers, `1024 / 512`, `mmap`, MTP `n=2` | 1.62 s | 320.15 tok/s | 55.90 tok/s | 3.91 s (-43.3%) | 744 MiB |
| **5. Fastest 16K (CPU repack)** | `34` CPU layers, `1024 / 512`, `8` thr, `none`, MTP `n=2` | **1.09 s** | **476.98 tok/s** | **56.86 tok/s** | **3.34 s (-51.5%)** | **714 MiB** |
| **Long-Context 64K (`q8_0` KV)** | `36` CPU layers, `65,536` ctx, `1024 / 512`, `none`, `q8_0`, MTP `n=2` | 1.14 s | 452.80 tok/s | 50.41 tok/s | 3.68 s (-46.6%) | 858 MiB |

What each tuning step contributed:

- **GPU expert placement (`--cpu-expert-layers`):** Moving each MoE expert layer from CPU to GPU uses ~432 MiB of VRAM. Native Ubuntu fits down to `31` CPU layers without MTP (`415 MiB` free) and `33` CPU layers with MTP (`409 MiB` free). Keeping `34` CPU layers with MTP leaves comfortable desktop VRAM headroom (`714 MiB` free).
- **Larger prompt batching (`1024 / 512`):** Raising batch and microbatch sizes from `512 / 256` to `1024 / 512` cut TTFT by 28% for under 100 MiB of extra VRAM.
- **2-token MTP drafting (`--mtp-draft-tokens 2`):** Lowering the draft limit from `3` to `2` lifted acceptance from `51%` (`228/444`) to `70%` (`222/318`) and raised decode speed from `48.58 tok/s` to `55.90 tok/s`. Drafting 4 or 5 tokens slowed decode because rejected tokens still run through CPU MoE verification.
- **CPU weight repacking (`--load-mode none`):** `mmap` prevents `llama.cpp` from repacking CPU-offloaded MoE tensors. Because native Ubuntu exposes 46 GiB of host RAM, `--load-mode none` (which defaults `--lazy-mode` to `off`) keeps ~27.2 GiB RSS resident with zero major page faults after load and lifted prefill from `320 tok/s` to `477 tok/s` (+49%).
- **Thread count (`--threads 8`):** On the 6-core / 12-thread Ryzen 5 5600X, `6` to `8` threads performed best. Setting `12` threads hurt MTP decode speed because speculative verification uses `-tb` and contends across hyperthreads.
- **`q8_0` KV cache for 32K to 64K context:** At 16K, keep `f16` KV cache so MTP draft acceptance stays at `70%` (vs `60%` with `q8_0`). At 32K to 64K, `--kv-cache-type q8_0` keeps VRAM headroom safe alongside MTP on an 8 GiB GPU.

![Step-by-step latency and decode speed gains on native Ubuntu](docs/assets/tuning-progression.svg)

#### Native Ubuntu vs earlier WSL2 results (same hardware)

Moving from WSL2 (~23 GiB visible RAM, WDDM GPU virtualization) to native Ubuntu (46 GiB visible RAM, native NVIDIA driver) cut total `qwen4 bench --max-tokens 128` latency by **2.11x**:

| Environment and profile (`qwen4 bench --max-tokens 128`) | TTFT | Prefill | Decode | Total | Min free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **WSL2 Fastest** (`36` CPU, `512 / 256`, `6` thr, `mmap`, MTP `n=3`) | 3.01 s | 172.48 tok/s | 31.62 tok/s | 7.06 s | 760 MiB |
| **Native Ubuntu, identical flags** | 2.36 s | 219.31 tok/s | 44.43 tok/s | 5.24 s | 1,705 MiB |
| **Native Ubuntu Tuned 16K** (`34` CPU, `1024 / 512`, `8` thr, `none`, MTP `n=2`) | **1.09 s** | **476.98 tok/s** | **56.86 tok/s** | **3.34 s** | **714 MiB** |

See [docs/results.md](docs/results.md) for the full native Ubuntu sweep tables as well as the earlier WSL2 measurements.

### 2. Long-context recall and prompt caching

With `--reasoning off` and `--max-tokens 256`, both the 16K `f16` profile and the 64K `q8_0` profile passed `python3 -m qwen4 context-check` (four-turn Rust recall with 6,159 input tokens, recalling `RCACHE-517`) and the `read_file` tool-calling check:

- **Native 16K (`f16` KV, `34` CPU layers, `8` threads):** `1.11 s` TTFT, `468.83 tok/s` prefill, `50.43 tok/s` decode (`6.18 s` for 256 output tokens, `714 MiB` free VRAM), and Turn 4 recall completed in **7.5 s** (244 output tokens).
- **Native 64K (`q8_0` KV, `35` CPU layers, `8` threads):** `1.13 s` TTFT, `459.29 tok/s` prefill, `52.37 tok/s` decode (`6.05 s` for 256 output tokens, `430 MiB` free VRAM), and Turn 4 recall completed in **7.0 s** (210 output tokens).
- **Prompt caching impact:** Keeping the conversation prefix stable lets `llama-server` reuse KV cache across turns. In earlier 6,104-token multi-turn tests, `cache_prompt=true` reused 4,076 cached tokens and finished in **7.21 s**, compared to **22.72 s** without caching.

### 3. Real-world C++ coding evaluation

I also tested Qwen4-35B-A3B on six C++ tasks against an isolated `streambrew` snapshot (`ef8896f`), verifying every result with the local compiler and CTest.

![Real-world C++ coding evaluation across six tasks](docs/assets/coding-eval-summary.svg)

- **Worked well with focused context:** The model produced a minimal single-file bug fix in 22 s (passing 3 existing CTests) and caught an end-of-stream buffering bug during code review in 13 s (confirmed with a dedicated reproduction test). It also diagnosed a CTest failure and wrote a C++ regression test that caught three injected bugs once given compiler error logs.
- **Needed scoping or retries:** The model failed an open-ended exploration task until I provided the file range containing the `request_stop()` declaration. A two-file CLI feature hit output limits and compile errors when requested all at once, but passed 3 CTests and 21 CLI checks after splitting the parser and wiring into separate steps with compiler feedback.
- **Measurement scope:** These coding tests ran on an earlier 4,096-token WSL2 server setup before moving to native Ubuntu and the 16K to 64K tuned profiles above. See [evaluation/RESULTS.md](evaluation/RESULTS.md) (written in Korean) for the full task log and practical usage guidelines.

## Quick start

### Prerequisites

- **OS:** Native Linux x86-64 (recommended, 32+ GiB RAM for `--load-mode none`) or WSL2 with a working NVIDIA driver
- **Tools:** Python 3.12+ and `curl`
- **Disk space:** About 36 GB free (about 37 GB with the optional 1.09 GB MTP draft model)

### 1. Download assets and start the server

Run these commands from the repository root (pass `--mtp` to download the optional `Q4_0` MTP draft model used by the fastest profiles):

```sh
python3 -m qwen4 setup --mtp
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --mtp --mtp-draft-tokens 2
```

- **Local chat UI:** [http://127.0.0.1:8080](http://127.0.0.1:8080)
- **OpenAI-compatible API:** `http://127.0.0.1:8080/v1` with model ID `qwen4` and a 16,384-token context (up to 65,536 tokens with `--context 65536 --kv-cache-type q8_0`)

`setup` downloads the pinned [llama.cpp CUDA 12.8 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13024), [three GGUF shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/d41263c), and (with `--mtp`) the `Q4_0` MTP draft model into `downloads/`, `runtime/`, and `models/` at the repository root. It resumes partial downloads and verifies SHA-256 checksums before moving files into place.

<details>
<summary>How download verification and caching work</summary>

`setup` saves each checksum result in a `<file>.verified` file next to the downloaded file. Later runs skip hashing when the file's inode, size, modification time, and change time have not changed. This cache detects ordinary changes to trusted local files, not deliberate tampering. To hash the archives, the model shards, and (with `--mtp`) the MTP draft model again, run `python3 -m qwen4 setup --verify`. `setup` does not hash the extracted runtime files.

</details>

### 2. Benchmark speed, VRAM, and tool calling

While the server is running, measure TTFT, prefill tok/s, decode tok/s, peak and minimum free VRAM (via `nvidia-smi`), and OpenAI tool-calling readiness in one command:

```sh
python3 -m qwen4 bench --max-tokens 128
```

To save raw metrics as JSON, pass `--json` (for example, `python3 -m qwen4 bench --json > bench.json`). To verify four-turn recall past 4,096 input tokens, start the server with `--reasoning off` and run `python3 -m qwen4 context-check`.

### 3. Reuse existing assets or change the port (optional)

If you already downloaded the files elsewhere, point `serve` to a directory that contains `runtime/` and `models/` in the same layout:

```sh
python3 -m qwen4 serve --assets /path/to/existing/assets --port 8081
```

If you change the port, model ID, or context size, update your client settings to match: the base URL (`http://127.0.0.1:<port>/v1`), the model ID, and the context limit.

## Choose a launch command

Pick a profile based on your host RAM, context window, and how much GPU memory you want to keep free for other applications. The chart below shows how moving MoE expert layers onto the GPU trades free VRAM for lower latency on native Ubuntu without MTP.

![Single-server expert placement on RTX 3060 Ti (Native Ubuntu)](docs/assets/expert-placement.svg)

All five native Ubuntu profiles below use `--gpu-layers all` and were measured with `python3 -m qwen4 bench --max-tokens 128` on an RTX 3060 Ti (8 GiB VRAM) and Ryzen 5 5600X (46 GiB visible RAM):

| Profile | Best for | Context / KV | CPU experts | Batch / ubatch | Load mode | MTP | Median total | Decode speed | Min free VRAM |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| **Most free VRAM** | Running other heavy GPU workloads | 16K / `f16` | All | 256 / 128 | `mmap` | Off | 6.89 s | 38.72 tok/s | 4,326 MiB |
| **Shared GPU** | Everyday desktop use with extra VRAM | 16K / `f16` | First 36 | 256 / 128 | `mmap` | Off | 6.36 s | 41.53 tok/s | 2,603 MiB |
| **Dedicated GPU (no MTP)** | Fast prefill without the draft model | 16K / `f16` | First 32 | 1024 / 512 | `mmap` | Off | 4.43 s | 43.84 tok/s | 771 MiB |
| **Fastest 16K** | Lowest latency and highest decode speed | 16K / `f16` | First 34 | 1024 / 512 | `none` | On (`n=2`) | **3.34 s** | **56.86 tok/s** | **714 MiB** |
| **Long-Context 64K** | Large coding sessions and multi-file context | 64K / `q8_0` | First 36 | 1024 / 512 | `none` | On (`n=2`) | 3.68 s | 50.41 tok/s | 858 MiB |

If you choose a profile with `--mtp`, download the optional 1.09 GB MTP draft model first with `python3 -m qwen4 setup --mtp`.

```sh
# Most free VRAM (4,326 MiB free)
python3 -m qwen4 serve --gpu-layers all

# Shared GPU (2,603 MiB free)
python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36

# Dedicated GPU without MTP (771 MiB free)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 32 \
  --batch-size 1024 --microbatch-size 512

# Fastest 16K on native Linux (hosts with 32+ GiB RAM, 714 MiB free VRAM)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --mtp --mtp-draft-tokens 2

# Long-Context 64K on native Linux (hosts with 32+ GiB RAM, 858 MiB free VRAM)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --context 65536 --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --kv-cache-type q8_0 --mtp --mtp-draft-tokens 2

# WSL2 or low-RAM fallback (< 32 GiB visible RAM, uses mmap)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --batch-size 512 --microbatch-size 256 --mtp --mtp-draft-tokens 2
```

Add `--reasoning off` to any profile for faster routine coding turns and `python3 -m qwen4 context-check` runs (the launcher sets `--reasoning-effort off` automatically to match Qwen4's chat template).

Notes for tuning on your own hardware:

- Running `python3 -m qwen4 serve` without options keeps all experts on the CPU and passes `--gpu-layers auto` so `llama.cpp` chooses how many layers to place on the GPU.
- On hosts with less than 32 GiB of visible RAM (including WSL2), keep the default `--load-mode mmap` so inactive weights can page instead of exhausting host memory.
- On a different CPU, start with `--threads` equal to your physical core count (or slightly above, avoiding full SMT saturation) and compare results with `python3 -m qwen4 bench`.
- See [docs/results.md](docs/results.md#native-ubuntu-linux-tuning-same-hardware) for the full native Ubuntu sweep tables (expert placement, batching, MTP draft depth, thread scaling, RAM residency, and 32K to 64K KV quantization).

## Default llama.cpp settings

The [launcher](qwen4/server.py) starts `llama-server` with conservative defaults that also work on WSL2 and lower-RAM hosts. For full flag descriptions, see the [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/b13024/tools/server/README.md).

| Area | Default flags | Purpose |
| --- | --- | --- |
| **Tool calling** | `--jinja` | Enable Qwen4's native Jinja chat and tool-calling templates, which OpenAI tool calls require. |
| **Context and slots** | `-c 16384 -np 1` | One chat slot with 16,384 tokens shared by history, tool schemas, input, and output. Increase with `--context N` (up to `65536` with `q8_0` KV on 8 GiB VRAM). |
| **CPU/GPU placement** | `--cpu-moe -ngl auto` | Keep MoE experts in host memory and let `llama.cpp` place other layers on the GPU. Override with `--gpu-layers all --cpu-expert-layers N`. |
| **Model loading** | `--load-mode mmap --lazy-mode on` | Memory-map the GGUF shards and read per-layer embeddings on demand. Pass `--load-mode none` on hosts with 32+ GiB RAM to enable CPU weight repacking (defaults `--lazy-mode` to `off`). |
| **CPU threads** | `-t 6 -tb 6` | Use six CPU threads for generation and prompt processing. Change both values with `--threads N` (`8` was fastest on the 6-core Ryzen 5 5600X with `--load-mode none`). |
| **Prompt batching** | `-b 256 -ub 128 -fa auto` | Use batches up to 256 tokens, microbatches up to 128, and automatic Flash Attention selection. Override with `--batch-size` and `--microbatch-size`. |
| **KV cache type** | `f16` (server default) | Keep full `f16` KV precision by default. Pass `--kv-cache-type q8_0` (sets `-ctk` and `-ctv`) to save VRAM at 32K to 64K contexts. |
| **MTP drafting** | Off (`--spec-draft-n-max 3` with `--mtp`) | Enable the optional `Q4_0` draft model with `--mtp`, and tune draft length with `--mtp-draft-tokens N` (`2` is fastest on native Linux). |
| **Reasoning** | `--reasoning on --reasoning-effort high` | Enable thinking at high effort by default. Override with `--reasoning off` (which sets effort to `off` automatically) or `--reasoning-effort`, or per request with `reasoning_effort` or `chat_template_kwargs`. |

## Reference machine

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM (~94 MiB desktop usage before load) |
| **Driver / CUDA** | Native NVIDIA driver `595.112.07`, CUDA 13.2 |
| **CPU** | AMD Ryzen 5 5600X, 6 cores and 12 threads (`powersave` governor) |
| **RAM** | 48 GB physical, 46 GiB visible on native Ubuntu (44 GiB available before load) |
| **OS** | Native Ubuntu 24.04 x86-64, kernel `7.0.0-44-generic` (earlier comparison series ran on Ubuntu 24.04.5 LTS under WSL2 with ~23 GiB visible RAM) |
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

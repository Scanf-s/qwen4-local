# Qwen4-3060ti

Run **Qwen4-35B-A3B (`Q4_K_M`, ~32.9 GB)** locally on an **8 GiB NVIDIA GPU** at up to **56.9 tokens/s** using `llama.cpp`.

This repository provides a Python CLI (`qwen4`) with no external packages. It downloads and verifies all files, runs an OpenAI-compatible local server with native tool calling, and benchmarks speed, VRAM, and recall.

[How it works](#how-it-works) | [Quick start](#quick-start) | [Choose a launch command](#choose-a-launch-command) | [Key results](#key-results) | [Default llama.cpp settings](#default-llamacpp-settings) | [Reference machine](#reference-machine) | [Repository layout](#repository-layout)

### Performance at a glance (RTX 3060 Ti 8 GiB + Ryzen 5 5600X)

| Profile | Context | First token (TTFT) | Prefill speed | Decode speed | Total time | Min free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fastest 16K** (32+ GiB RAM, native Ubuntu) | 16,384 | **1.09 s** | **476.98 tok/s** | **56.86 tok/s** | **3.34 s** | 714 MiB |
| **Long-Context 64K** (32+ GiB RAM, `q8_0` KV) | 65,536 | 1.14 s | 452.80 tok/s | 50.41 tok/s | 3.68 s | 858 MiB |
| **Shared GPU** (leaves VRAM for desktop apps) | 16,384 | 3.27 s | 158.31 tok/s | 41.53 tok/s | 6.36 s | 2,603 MiB |
| **Most free VRAM** (all MoE experts on CPU) | 16,384 | 3.59 s | 144.45 tok/s | 38.72 tok/s | 6.89 s | **4,326 MiB** |

*Measured with `python3 -m qwen4 bench --max-tokens 128` (518 input tokens, 128 output tokens, median of 3 timed runs after warm-up, plus an OpenAI tool-call check).*

<a id="abstract"></a>
## How it works

A 32.9 GB model runs fast on an 8 GiB GPU because Qwen4-35B-A3B does not run all 35 billion parameters on every token:

1. **Only 3B active parameters per token:** Qwen4-35B-A3B is a 40-layer sparse Mixture-of-Experts (MoE) model. The quantized weights take 32.9 GB on disk, **but each token activates only 3B parameters**.
2. **8 GiB GPU VRAM runs attention and token drafting:** Attention layers, dense weights, the KV cache, and the last few MoE expert layers stay on the GPU. You can also load an optional 1.09 GB `Q4_0` multi-token prediction (MTP) draft model onto the GPU.
3. **Host RAM holds the remaining MoE experts:** The earlier MoE expert layers run on the CPU. On Linux hosts with 32+ GiB of RAM, `--load-mode none` repacks those CPU weights in memory (~27.2 GiB RSS) and boosts prefill speed by 49%. On lower-RAM systems or WSL2, the default `mmap` mode streams weights through the OS file cache instead.

![How a 32.9 GB model runs on an 8 GiB GPU](docs/assets/memory-architecture.svg)

## Quick start

### Requirements

- **GPU:** NVIDIA GPU with 8+ GiB VRAM and a working NVIDIA driver
- **OS and RAM:** Native Linux x86-64 (32+ GiB RAM recommended for `--load-mode none`) or WSL2 / lower-RAM Linux (uses `mmap` by default)
- **Tools:** Python 3.12+ and `curl`
- **Disk space:** About 37 GB free (36 GB without the optional 1.09 GB MTP draft model)

### 1. Download and verify the runtime and model

Run this command from the repository root (omit `--mtp` if you do not want the optional 1.09 GB draft model):

```sh
python3 -m qwen4 setup --mtp
```

`setup` downloads the pinned [llama.cpp CUDA 12.8 build (`b13024`)](https://github.com/ggml-org/llama.cpp/releases/tag/b13024), [three Qwen4-35B-A3B `Q4_K_M` shards (`d41263c`)](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/d41263c), and the `Q4_0` MTP draft model into `downloads/`, `runtime/`, and `models/`. If a download stops early, running `setup` again resumes it and verifies every SHA-256 checksum before moving files into place.

<details>
<summary>How download verification and caching work</summary>

`setup` saves each checksum result in a `<file>.verified` file next to the downloaded file. Later runs skip hashing when the file's inode, size, modification time, and change time have not changed. This cache detects ordinary changes to trusted local files, not deliberate tampering. To hash the archives, the model shards, and (with `--mtp`) the MTP draft model again, run `python3 -m qwen4 setup --verify`. `setup` does not hash the extracted runtime files.

</details>

### 2. Start the local server

Pick the command that matches your available system RAM.

**Option A: Native Linux with 32+ GiB RAM (Fastest 16K profile, ~27.2 GiB RAM used)**

```sh
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --mtp --mtp-draft-tokens 2
```

**Option B: Less than 32 GiB RAM, WSL2, or shared desktop GPU (uses `mmap`)**

```sh
python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36
```

Once `llama-server` finishes loading, you can connect to:

- **Local web chat UI:** [http://127.0.0.1:8080](http://127.0.0.1:8080)
- **OpenAI-compatible API:** `http://127.0.0.1:8080/v1` (model ID: `qwen4`, native tool calling enabled)

> **Tip:** Add `--reasoning off` for faster routine coding turns without long thinking blocks. The launcher automatically sets `--reasoning-effort off` so Qwen4's chat template stays valid.

### 3. Benchmark speed, VRAM, and tool calling

While the server is running, open another terminal and run:

```sh
python3 -m qwen4 bench --max-tokens 128
```

This command runs one warm-up request, times three uncached streaming requests, and samples `nvidia-smi` for peak used and minimum free VRAM. It also checks that a `read_file` OpenAI tool call returns valid JSON arguments.

- **Save raw metrics as JSON:** `python3 -m qwen4 bench --json > bench.json`
- **Verify multi-turn recall past 4K tokens:** Start the server with `--reasoning off`, then run `python3 -m qwen4 context-check`
- **Reuse assets from another folder or change the port:** `python3 -m qwen4 serve --assets /path/to/assets --port 8081` (update your client base URL to `http://127.0.0.1:8081/v1`)

## Choose a launch command

Qwen4-35B-A3B has **40 layers**. `--cpu-expert-layers N` keeps the first `N` layers of MoE experts in RAM and places the remaining `40 - N` layers on the GPU (~**432 MiB VRAM per layer**). A **smaller** number puts more experts on the GPU for lower latency, while a **larger** number leaves more free VRAM for your desktop.

![Single-server expert placement on RTX 3060 Ti (Native Ubuntu)](docs/assets/expert-placement.svg)

### Ready-to-run profiles (8 GiB GPU)

All measurements below used `python3 -m qwen4 bench --max-tokens 128` on the [reference machine](#reference-machine):

| Profile | Best for | Host RAM | Context / KV | MoE split (CPU / GPU) | MTP | Median total | Decode | Min free VRAM |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| **Fastest 16K** | Lowest latency and fastest generation | 32+ GiB (`none`) | 16K / `f16` | `34 / 6` | On (`n=2`) | **3.34 s** | **56.86 tok/s** | **714 MiB** |
| **Long-Context 64K** | Multi-file coding and long sessions | 32+ GiB (`none`) | 64K / `q8_0` | `36 / 4` | On (`n=2`) | 3.68 s | 50.41 tok/s | 858 MiB |
| **Low-RAM 16K (`mmap`)** | Fast generation when RAM is under 32 GiB | < 32 GiB (`mmap`) | 16K / `f16` | `34 / 6` | On (`n=2`) | 3.91 s | 55.90 tok/s | 744 MiB |
| **Dedicated GPU (no MTP)** | Fast prompt reading without the draft model | Any (`mmap`) | 16K / `f16` | `32 / 8` | Off | 4.43 s | 43.84 tok/s | 771 MiB |
| **Shared GPU** | Everyday desktop use with extra free VRAM | Any (`mmap`) | 16K / `f16` | `36 / 4` | Off | 6.36 s | 41.53 tok/s | 2,603 MiB |
| **Most free VRAM** | Running other heavy GPU apps alongside Qwen4 | Any (`mmap`) | 16K / `f16` | `40 / 0` | Off | 6.89 s | 38.72 tok/s | 4,326 MiB |

#### 1. Fastest 16K (recommended on native Linux with 32+ GiB RAM)

Requires `python3 -m qwen4 setup --mtp`.

```sh
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --mtp --mtp-draft-tokens 2
```

#### 2. Long-Context 64K (native Linux with 32+ GiB RAM)

Quantizes the KV cache to `q8_0` and keeps two more expert layers in RAM so a 65,536-token context fits alongside MTP on 8 GiB VRAM.

```sh
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --context 65536 --batch-size 1024 --microbatch-size 512 --threads 8 \
  --load-mode none --kv-cache-type q8_0 --mtp --mtp-draft-tokens 2
```

#### 3. Lower-RAM Linux or WSL2 (< 32 GiB visible RAM, uses `mmap`)

Keep the default `--load-mode mmap` so inactive MoE weights stream through the OS file cache instead of exhausting RAM:

```sh
# Native Linux with < 32 GiB RAM (744 MiB free VRAM)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 1024 --microbatch-size 512 --mtp --mtp-draft-tokens 2

# WSL2 (leaves extra VRAM for Windows and WDDM overhead)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --batch-size 512 --microbatch-size 256 --mtp --mtp-draft-tokens 2
```

#### 4. No-MTP profiles (no draft model needed)

```sh
# Dedicated GPU without MTP (771 MiB free VRAM)
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 32 \
  --batch-size 1024 --microbatch-size 512

# Shared GPU (2,603 MiB free VRAM)
python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36

# Most free VRAM (4,326 MiB free VRAM, all experts on CPU)
python3 -m qwen4 serve --gpu-layers all
```

### Tuning tips for other hardware

- **More or less VRAM:** Adjust `--cpu-expert-layers` by 1 or 2 layers at a time (~432 MiB VRAM per layer). On an 8 GiB RTX 3060 Ti at 16K `f16`, the tightest limits before CUDA out-of-memory errors are `31` without MTP (`415 MiB` free) and `33` with MTP (`409 MiB` free).
- **Different CPU core count:** Start with `--threads` equal to your physical core count (or slightly above), and avoid full hyperthread saturation when `--mtp` is active. Run `python3 -m qwen4 bench` to compare.
- **Conservative default:** Running `python3 -m qwen4 serve` with no flags keeps all MoE experts on the CPU and passes `--gpu-layers auto` so `llama.cpp` fits non-expert layers automatically.

## Key results

### 1. Step-by-step tuning on native Ubuntu

Starting from the all-CPU-experts baseline (`6.89 s`), five targeted changes cut total `qwen4 bench --max-tokens 128` latency by **51.5%** (to **3.34 s**). Together, these changes raised prefill speed by **3.3x** (to **476.98 tok/s**) and decode speed by **47%** (to **56.86 tok/s**) with **714 MiB** of free VRAM.

![Step-by-step latency and decode speed gains on native Ubuntu](docs/assets/tuning-progression.svg)

| Step / Profile (`qwen4 bench --max-tokens 128`) | What changed | TTFT | Prefill | Decode | Total | Min free VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **1. Baseline (most free VRAM)** | `40 / 0` CPU/GPU experts, `256 / 128`, `mmap`, MTP off | 3.59 s | 144.45 tok/s | 38.72 tok/s | 6.89 s | 4,326 MiB |
| **2. GPU experts + batch** | `34 / 6` experts, `512 / 256`, `mmap`, MTP off | 2.23 s | 232.60 tok/s | 42.74 tok/s | 5.22 s (-24.2%) | 1,713 MiB |
| **3. Larger batch + MTP (`n=3`)** | `34 / 6` experts, `1024 / 512`, `mmap`, MTP `n=3` | 1.62 s | 318.97 tok/s | 48.58 tok/s | 4.26 s (-38.2%) | 744 MiB |
| **4. Tune MTP to `n=2`** | `34 / 6` experts, `1024 / 512`, `mmap`, MTP `n=2` | 1.62 s | 320.15 tok/s | 55.90 tok/s | 3.91 s (-43.3%) | 744 MiB |
| **5. Fastest 16K (CPU repack)** | `34 / 6` experts, `1024 / 512`, `8` thr, `none`, MTP `n=2` | **1.09 s** | **476.98 tok/s** | **56.86 tok/s** | **3.34 s (-51.5%)** | **714 MiB** |
| **Long-Context 64K (`q8_0` KV)** | `36 / 4` experts, `65,536` ctx, `1024 / 512`, `none`, `q8_0`, MTP `n=2` | 1.14 s | 452.80 tok/s | 50.41 tok/s | 3.68 s (-46.6%) | 858 MiB |

Why each change helped:

- **GPU expert placement (`--cpu-expert-layers 34`):** Places the last 6 MoE layers on the GPU (~2.5 GiB VRAM) while leaving room for the MTP draft model and desktop apps.
- **Larger prompt batching (`1024 / 512`):** Raising batch sizes from `512 / 256` to `1024 / 512` cut time to first token by 28% for under 100 MiB of extra VRAM.
- **2-token MTP drafting (`--mtp-draft-tokens 2`):** Lowering the draft limit from `3` to `2` raised draft acceptance from `51%` (`228/444`) to `70%` (`222/318`). Decode speed rose from `48.58` to `55.90 tok/s`, whereas drafting 4 or 5 tokens slowed generation because rejected tokens still run on the CPU.
- **CPU weight repacking (`--load-mode none`):** `mmap` prevents `llama.cpp` from repacking CPU-offloaded MoE tensors. Loading weights into RAM (~23.6 s startup, ~27.2 GiB RSS, zero major page faults after load) raised prefill speed from `320` to `477 tok/s` (+49%).
- **8 CPU threads (`--threads 8`):** On the 6-core / 12-thread Ryzen 5 5600X, `6` to `8` threads performed best. Using all `12` threads caused hyperthread contention during speculative batch verification (`-tb`) and dropped decode speed below `48.5 tok/s`.
- **`f16` KV at 16K, `q8_0` KV at 32K to 64K:** At 16K, `q8_0` KV cache lowered MTP draft acceptance from `70%` to `60%` (`56.86` down to `52.10 tok/s`), so keep `f16`. At 32K to 64K, `--kv-cache-type q8_0` saves the VRAM needed to run long contexts safely on an 8 GiB card.

#### Native Ubuntu compared to WSL2 (same PC)

Moving the same PC from WSL2 (~23 GiB visible RAM, WDDM virtualized GPU) to native Ubuntu 24.04 (46 GiB visible RAM, native NVIDIA driver) cut total `qwen4 bench --max-tokens 128` latency by **2.11x**:

| Environment and profile (`qwen4 bench --max-tokens 128`) | TTFT | Prefill | Decode | Total | Min free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **WSL2 Fastest** (`36 / 4` experts, `512 / 256`, `6` thr, `mmap`, MTP `n=3`) | 3.01 s | 172.48 tok/s | 31.62 tok/s | 7.06 s | 760 MiB |
| **Native Ubuntu, identical flags** | 2.36 s | 219.31 tok/s | 44.43 tok/s | 5.24 s | 1,705 MiB |
| **Native Ubuntu Fastest 16K** (`34 / 6` experts, `1024 / 512`, `8` thr, `none`, MTP `n=2`) | **1.09 s** | **476.98 tok/s** | **56.86 tok/s** | **3.34 s** | **714 MiB** |

See [docs/results.md](docs/results.md) for the full 40-run native Ubuntu sweep tables and earlier WSL2 measurements.

### 2. Multi-turn recall and prompt caching

With `--reasoning off` and `--max-tokens 256`, both the 16K `f16` and 64K `q8_0` profiles passed the `read_file` tool-call check and `python3 -m qwen4 context-check` (four Rust turns, 6,159 input tokens, recalling `RCACHE-517`):

- **Native 16K (`f16` KV, `34 / 6` experts, `8` threads):** `1.11 s` TTFT, `468.83 tok/s` prefill, `50.43 tok/s` decode (`6.18 s` for 256 tokens, `714 MiB` free VRAM), and **7.5 s** on Turn 4 recall.
- **Native 64K (`q8_0` KV, `35 / 5` experts, `8` threads):** `1.13 s` TTFT, `459.29 tok/s` prefill, `52.37 tok/s` decode (`6.05 s` for 256 tokens, `430 MiB` free VRAM), and **7.0 s** on Turn 4 recall.
- **Keep prompt prefixes stable:** When the conversation prefix stays unchanged across turns (`cache_prompt=true`), `llama-server` reuses cached KV states instead of reprocessing the whole history. In a 6,104-token multi-turn test, reusing 4,076 cached tokens cut response time from **22.72 s** to **7.21 s** (3.1x faster).

### 3. Real-world C++ coding evaluation

Qwen4-35B-A3B (`Q4_K_M`) was also tested on six C++ tasks in an isolated `streambrew` snapshot (`ef8896f`), checking every output with the local C++ compiler and CTest.

![Real-world C++ coding evaluation across six tasks](docs/assets/coding-eval-summary.svg)

- **Strong on focused tasks:** The model fixed a single-file bug in 22 s (passing 3 existing CTests) and caught an end-of-stream buffering bug during code review in 13 s. Given compiler error logs, it also diagnosed a CTest failure and wrote a regression test that caught three injected bugs.
- **Split multi-file changes and pass exact file ranges:** Open-ended repository search failed until given the file lines declaring `request_stop()`. A two-file CLI feature hit output limits in a single prompt, but passed all 3 CTests and 21 CLI checks when split per file with compiler feedback.
- **Evaluation scope:** These six tasks ran on an earlier 4,096-token WSL2 server setup before moving to native Ubuntu and the 16K to 64K profiles above. See [evaluation/RESULTS.md](evaluation/RESULTS.md) (in Korean) for the full task log and agent prompting tips.

## Default llama.cpp settings

The [launcher](qwen4/server.py) starts `llama-server` with conservative defaults that work without extra configuration on both native Linux and lower-RAM WSL2 machines. See the [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/b13024/tools/server/README.md) for full upstream flag details.

| Area | `qwen4 serve` option | Default `llama-server` flags | Purpose |
| --- | --- | --- | --- |
| **Tool calling** | *(always on)* | `--jinja` | Enables Qwen4's native Jinja chat and tool-calling template. |
| **Context and slots** | `--context N` | `-c 16384 -np 1` | Allocates one 16,384-token slot (up to `65536` with `--kv-cache-type q8_0` on 8 GiB VRAM). |
| **CPU/GPU placement** | `--gpu-layers`, `--cpu-expert-layers N` | `--cpu-moe -ngl auto` | Keeps all MoE experts on CPU by default, or keeps the first `N` layers on CPU (`--n-cpu-moe N`). |
| **Model loading** | `--load-mode`, `--lazy-mode` | `--load-mode mmap --lazy-mode on` | Memory-maps GGUF shards by default. `--load-mode none` defaults `--lazy-mode` to `off` for CPU weight repacking. |
| **CPU threads** | `--threads N` | `-t 6 -tb 6` | Sets both generation and batch thread counts (`8` was fastest on the 6-core Ryzen 5 5600X). |
| **Prompt batching** | `--batch-size`, `--microbatch-size` | `-b 256 -ub 128 -fa auto` | Sets logical and physical prompt batch sizes with automatic Flash Attention selection. |
| **KV cache type** | `--kv-cache-type TYPE` | `f16` *(server default)* | Sets `-ctk` and `-ctv` together when specified (use `q8_0` for 32K to 64K contexts). |
| **MTP drafting** | `--mtp`, `--mtp-draft-tokens N` | *(off by default)* | Enables the `Q4_0` GPU draft model (`--spec-type draft-mtp`, default `N=3`, fastest at `N=2`). |
| **Reasoning** | `--reasoning`, `--reasoning-effort` | `--reasoning on --reasoning-effort high` | Controls thinking mode (`--reasoning off` automatically sets `--reasoning-effort off`). |
| **Endpoint** | `--port`, `--model` | `--host 127.0.0.1 --port 8080 --alias qwen4` | Binds to localhost only and sets the OpenAI model ID. |

## Reference machine

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM (~94 MiB desktop usage before load) |
| **Driver / CUDA** | Native NVIDIA driver `595.112.07`, CUDA 13.2 |
| **CPU** | AMD Ryzen 5 5600X, 6 cores / 12 threads (`powersave` governor) |
| **RAM** | 48 GB physical, 46 GiB visible on native Ubuntu (44 GiB available before load) |
| **OS** | Native Ubuntu 24.04 x86-64, kernel `7.0.0-44-generic` (WSL2 comparison ran on Ubuntu 24.04.5 LTS with ~23 GiB visible RAM) |
| **Runtime** | `llama.cpp` `b13024`, Ubuntu x64 CUDA 12.8 build |
| **Model** | `ggml-org` Qwen4-35B-A3B `Q4_K_M`, GGUF revision `d41263c` (~32.9 GB across three shards, plus optional 1.09 GB `Q4_0` MTP draft) |

## Repository layout

| Path | Responsibility |
| --- | --- |
| [`qwen4/`](qwen4/) | Python CLI for verified downloads (`setup`), server launching (`serve`), benchmarking (`bench`), and recall checks (`context-check`) |
| [`tests/`](tests/) | Unit test suite (`python3 -m unittest discover -s tests`) |
| [`docs/`](docs/) | Detailed benchmark tables ([`results.md`](docs/results.md)) and SVG diagrams |
| [`evaluation/`](evaluation/) | C++ coding evaluation harness and [detailed report](evaluation/RESULTS.md) |
| [`serve.sh`](serve.sh) | Minimal standalone `llama-server` script without `--jinja` (use `python3 -m qwen4 serve` for tool calling) |
| `models/`, `runtime/`, `downloads/` | Git-ignored GGUF weights, `llama.cpp` runtime, and downloaded archives |
| `experiments/`, `evaluation/work/` | Git-ignored benchmark runs, server logs, and evaluation workspaces |

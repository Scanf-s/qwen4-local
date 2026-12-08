# qwen4-local

Serve and measure **Qwen4-35B-A3B Q4_K_M** with `llama.cpp` on an 8 GiB consumer NVIDIA GPU. The server exposes an OpenAI-compatible API with tool calling, so local coding agents and other OpenAI clients can use it.

[Quick start](#quick-start) | [Performance and VRAM tuning](#performance-and-vram-tuning) | [Reference machine](#reference-machine) | [Repository layout](#repository-layout)

## At a glance

| Item | Details |
| --- | --- |
| **Runtime** | Pinned `llama.cpp` `b13024` (CUDA 12.8, `--jinja`) serving `Qwen4-35B-A3B` (`Q4_K_M`, ~32.9 GB, revision `d41263c`) with optional `Q4_0` MTP draft |
| **API** | `http://127.0.0.1:8080/v1` with model ID `qwen4` and a 16,384-token context |
| **Best local speed** | **13.28 s** median latency, **216.38 tok/s** prefill, **37.37 tok/s** decode, **746 MiB** min free VRAM (512 batch + MTP on RTX 3060 Ti, [reference prompt](#about-these-figures)) |
| **Full measurements** | [Measured results and tuning notes](docs/results.md) |

## Quick start

### Prerequisites

- **OS:** Linux x86-64 or WSL2 with a working NVIDIA driver
- **Tools:** Python 3.12+ and `curl`
- **Disk space:** About 36 GB free (about 37 GB with the optional 1.09 GB MTP draft model)

### 1. Start the server

Run these commands from the repository root:

```sh
python3 -m qwen4 setup
python3 -m qwen4 serve
```

- **Local chat UI:** [http://127.0.0.1:8080](http://127.0.0.1:8080)
- **OpenAI-compatible API:** `http://127.0.0.1:8080/v1` with model ID `qwen4`

`setup` downloads the pinned [llama.cpp CUDA 12.8 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13024) and [three GGUF shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/d41263c) into `downloads/`, `runtime/`, and `models/` at the repository root. It resumes partial downloads and verifies SHA-256 digests before moving files into place.

`setup` saves each checksum result in a `<file>.verified` file next to the downloaded file. Later runs skip the hash when the file's inode, size, modification time, and change time have not changed. This cache detects ordinary changes to trusted local files, not deliberate tampering. To hash the archives, the model shards, and (with `--mtp`) the MTP draft model again, run `python3 -m qwen4 setup --verify`. `setup` does not hash the extracted runtime files.

### 2. Benchmark speed, VRAM, and tool calling

While the server is running, measure TTFT, prefill tok/s, decode tok/s, peak and minimum free VRAM (via `nvidia-smi`), and OpenAI tool-calling readiness in one command:

```sh
python3 -m qwen4 bench
```

Pass `--json` to print the metrics as JSON (for example, `python3 -m qwen4 bench --json > bench.json`), or run `python3 -m qwen4 context-check` to verify four-turn recall past 4,096 input tokens.

### 3. Reuse existing assets or change the port (optional)

If you already downloaded the files elsewhere, point `serve` to a directory that contains `runtime/` and `models/` in the same layout:

```sh
python3 -m qwen4 serve --assets /path/to/existing/assets --port 8081
```

## Performance and VRAM tuning

On an 8 GiB GPU, keeping all MoE experts on the CPU leaves generous VRAM headroom. Moving later layers' experts onto the GPU, increasing prompt batch size, and enabling optional multi-token prediction (MTP) cut response times sharply.

The chart shows the single-server expert placement comparison with the default 256/128 batch and MTP off.

![Single-server expert placement on RTX 3060 Ti](docs/assets/expert-placement.svg)

### Choose a launch command

Pick a profile based on how much GPU memory you want to keep free for other applications. All four profiles use `--gpu-layers all`, a 16,384-token context, and six CPU threads.

| Profile | Expert layers on CPU | Batch / microbatch | MTP | Median latency | Decode speed | Min free VRAM |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Most free VRAM** | All | 256 / 128 | Off | 21.42 s | 26.42 tok/s | 3,406 MiB |
| **Shared GPU** | First 36 | 256 / 128 | Off | 19.81 s (-7.5%) | 28.18 tok/s | 1,676 MiB |
| **Dedicated GPU** | First 34 | 512 / 256 | Off | 14.58 s | 30.16 tok/s | 628 MiB |
| **Fastest** | First 36 | 512 / 256 | On | **13.28 s** | **37.37 tok/s** | 746 MiB |

Start the server with the command for your profile. The fastest profile needs the optional 1.09 GB MTP draft model, so run `python3 -m qwen4 setup --mtp` first. That profile keeps the first 36 layers' experts on the CPU to leave VRAM for the draft buffers.

```sh
# Most free VRAM
python3 -m qwen4 serve --gpu-layers all

# Shared GPU
python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36

# Dedicated GPU
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 34 \
  --batch-size 512 --microbatch-size 256

# Fastest
LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=2 \
  python3 -m qwen4 serve --gpu-layers all --cpu-expert-layers 36 \
  --batch-size 512 --microbatch-size 256 --mtp
```

`python3 -m qwen4 serve` without options also keeps all experts on the CPU. However, it passes `--gpu-layers auto`, which lets `llama.cpp` choose how many layers to put on the GPU. The measurements did not include this default.

#### About these figures

- They are reference measurements on the [reference machine](#reference-machine). Each profile used one fixed C++ patch prompt (1,482 input tokens, 240 output tokens), one warm-up request, and the median of three timed requests.
- The patch prompt came from a Streambrew coding test that is no longer part of this repository. `python3 -m qwen4 bench` uses a shorter built-in prompt (519 input tokens on this model), so its absolute numbers differ. Use `bench` to compare profiles on your own machine.
- The first two rows come from a series that used the default `llama.cpp` cache settings. The last two rows come from later series that set `LLAMA_ARG_CACHE_RAM=512` and `LLAMA_ARG_CTX_CHECKPOINTS=2`, so their commands include these settings.

If you need a smaller context window or more room for another GPU workload, pass `--context 8192` or `--gpu-layers 26`. The reference CPU has six cores. On a CPU with a different number of cores, try `--threads` with its physical core count and compare the results with `bench`. See the [expert placement comparison](docs/results.md#single-server-expert-placement) and the [batching and MTP comparison](docs/results.md#prompt-batching-and-multi-token-prediction) for full measurement details.

### Default llama.cpp settings

The [launcher](qwen4/server.py) starts `llama-server` with these defaults. For full flag descriptions, see the [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/b13024/tools/server/README.md).

| Area | Default flags | Purpose |
| --- | --- | --- |
| **Tool calling** | `--jinja` | Enable Qwen4's native Jinja chat and tool-calling templates, which OpenAI tool calls require. |
| **Context and slots** | `-c 16384 -np 1` | One chat slot with 16,384 tokens shared by history, tool schemas, input, and output. |
| **CPU/GPU placement** | `--cpu-moe -ngl auto` | Keep MoE experts in host memory and let `llama.cpp` place other layers on the GPU. |
| **Model loading** | `--load-mode mmap --lazy-mode on` | Memory-map the GGUF shards and read rows of the large per-layer embedding table on demand. |
| **CPU threads** | `-t 6 -tb 6` | Use six CPU threads for generation and prompt processing. Change both values with `--threads N`. |
| **Prompt batching** | `-b 256 -ub 128 -fa auto` | Use batches up to 256 tokens, microbatches up to 128, and automatic Flash Attention selection. |
| **Reasoning** | `--reasoning on --reasoning-effort high` | Enable thinking at high effort for better answers. A request can still override the effort with `reasoning_effort` or `chat_template_kwargs`. The model template accepts `xhigh`, `high`, `low`, and `off`. |

If you change the port, model ID, or context size, update your client settings to match: the base URL (`http://127.0.0.1:<port>/v1`), the model ID, and the context limit.

## Reference machine

| Component | Specification |
| --- | --- |
| **GPU** | NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM |
| **CPU** | AMD Ryzen 5 5600X, 6 cores and 12 threads |
| **RAM** | 48 GB on the Windows host, about 23 GiB visible to WSL2 |
| **OS** | Ubuntu 24.04.5 LTS on WSL2, x86-64 |
| **Runtime** | `llama.cpp` `b13024`, Ubuntu x64 CUDA 12.8 build |
| **Model** | `ggml-org` Qwen4-35B-A3B `Q4_K_M`, GGUF revision `d41263c` (~32.9 GB across three shards, plus optional 1.09 GB `Q4_0` MTP draft) |

## Repository layout

| Path | Responsibility |
| --- | --- |
| [`qwen4/`](qwen4/) | Verified downloads with a checksum cache, `llama-server` launcher, `bench`, and `context-check` |
| [`tests/`](tests/) | Unit tests for downloads and the checksum cache, the `llama-server` command line, benchmark metrics, SSE parsing, VRAM sampling, tool-call checks, and the context check. Run them with `python3 -m unittest discover -s tests`. |
| [`docs/`](docs/) | Measured results ([`results.md`](docs/results.md)) and SVG charts |
| [`evaluation/`](evaluation/) | Coding evaluation scripts and their [results](evaluation/RESULTS.md) |
| [`serve.sh`](serve.sh) | Standalone `llama-server` launch script without `--jinja` (use `python3 -m qwen4 serve` for agent tool calls) |
| `models/`, `runtime/`, `downloads/` | Git-ignored model weights, runtimes, and archives |
| `experiments/`, `evaluation/work/` | Git-ignored measurement runs, old server logs, and evaluation work directories |

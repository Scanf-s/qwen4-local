"""Launch llama-server and call its loopback API."""

import json
import os
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener

from .assets import CUDA_DIR, MODEL_FILE, MTP_DRAFT, RUNTIME_DIR, SHARDS


class LocalServer:
    def __init__(self, port: int, model: str):
        self.url = f'http://127.0.0.1:{port}'
        self.model = model
        self.opener = build_opener(ProxyHandler({}))

    def get(self, path: str) -> dict:
        with self.opener.open(self.url + path, timeout=10) as response:
            return json.load(response)

    def chat(self, messages: list[dict], max_tokens: int, **options) -> dict:
        payload = {'model': self.model, 'messages': messages, 'max_tokens': max_tokens,
                   'temperature': 0, 'seed': 42, **options}
        request = Request(self.url + '/v1/chat/completions', json.dumps(payload).encode(),
                          {'Content-Type': 'application/json'})
        start = time.monotonic()
        with self.opener.open(request, timeout=180) as response:
            result = json.load(response)
        return {'seconds': round(time.monotonic() - start, 3), 'response': result}

    def chat_stream(self, messages: list[dict], max_tokens: int, **options) -> dict:
        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens,
            'temperature': 0,
            'seed': 42,
            'stream': True,
            'stream_options': {'include_usage': True},
            **options,
        }
        request = Request(self.url + '/v1/chat/completions', json.dumps(payload).encode(),
                          {'Content-Type': 'application/json'})
        start = time.monotonic()
        ttft: float | None = None
        chunks: list[str] = []
        usage: dict = {}
        timings: dict = {}
        finish_reason: str | None = None

        with self.opener.open(request, timeout=180) as response:
            for raw_line in response:
                line = raw_line.decode('utf-8', errors='replace').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                event = json.loads(data)
                if 'usage' in event and event['usage']:
                    usage = event['usage']
                if 'timings' in event and event['timings']:
                    timings = event['timings']
                choices = event.get('choices') or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get('finish_reason'):
                    finish_reason = choice['finish_reason']
                delta = choice.get('delta') or {}
                token_text = delta.get('content') or delta.get('reasoning_content') or ''
                if token_text or delta.get('tool_calls'):
                    if ttft is None:
                        ttft = time.monotonic() - start
                    if token_text:
                        chunks.append(token_text)

        total = time.monotonic() - start
        return {
            'seconds': round(total, 3),
            'ttft_seconds': round(ttft if ttft is not None else total, 3),
            'content': ''.join(chunks),
            'usage': usage,
            'timings': timings,
            'finish_reason': finish_reason,
        }


def launch(root: Path, context: int, port: int, gpu_layers: str, model: str, *,
           cpu_expert_layers: int | None = None, batch_size: int = 256,
           microbatch_size: int = 128, threads: int = 6, mtp: bool = False) -> None:
    if cpu_expert_layers is not None and cpu_expert_layers < 0:
        raise ValueError('--cpu-expert-layers must be nonnegative')
    if batch_size < 1 or microbatch_size < 1:
        raise ValueError('--batch-size and --microbatch-size must be positive')
    if threads < 1:
        raise ValueError('--threads must be positive')
    runtime = root / 'runtime' / RUNTIME_DIR
    cuda = root / 'runtime' / CUDA_DIR
    executable = runtime / 'llama-server'
    required = [executable, cuda / 'libcudart.so.12', *(root / shard.path for shard in SHARDS)]
    draft = root / MTP_DRAFT.path
    if mtp:
        required.append(draft)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        setup_command = 'python3 -m qwen4 setup --mtp' if mtp else 'python3 -m qwen4 setup'
        raise ValueError(f'Missing assets. Run `{setup_command}` first.\n' + '\n'.join(missing))

    libraries = [str(cuda), str(runtime)]
    wsl = Path('/usr/lib/wsl/lib')
    if wsl.is_dir():
        libraries.append(str(wsl))
    if existing := os.environ.get('LD_LIBRARY_PATH'):
        libraries.append(existing)

    experts = ['--cpu-moe'] if cpu_expert_layers is None else ['--n-cpu-moe', str(cpu_expert_layers)]
    # Keep Qwen4's native chat template active for tool calls.
    args = [str(executable), '-m', str(root / 'models' / MODEL_FILE),
            '--jinja', '--load-mode', 'mmap', '--lazy-mode', 'on', *experts, '-ngl', gpu_layers,
            '-c', str(context), '-np', '1', '-b', str(batch_size), '-ub', str(microbatch_size),
            '-t', str(threads), '-tb', str(threads),
            '-fa', 'auto', '--reasoning', 'on', '--reasoning-effort', 'high',
            '--host', '127.0.0.1', '--port', str(port),
            '--alias', model]
    if mtp:
        args.extend(['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3',
                     '--spec-draft-model', str(draft), '--spec-draft-ngl', 'all',
                     '--spec-draft-n-ubatch', '128'])
    os.execve(executable, args, {**os.environ, 'LD_LIBRARY_PATH': os.pathsep.join(libraries)})

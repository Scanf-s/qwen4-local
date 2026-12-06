"""Measure local serving throughput, latency, VRAM usage, and tool calling."""

from dataclasses import asdict, dataclass
import json
import statistics
import subprocess
import threading
import time

from .server import LocalServer


SAMPLE_MODULE = '''"""Retryable HTTP client with bounded exponential backoff."""

from dataclasses import dataclass
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.25
    max_delay_s: float = 4.0
    retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504)


class BoundedHttpClient:
    def __init__(self, policy: RetryPolicy | None = None, timeout_s: float = 10.0):
        self.policy = policy or RetryPolicy()
        self.timeout_s = timeout_s
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def fetch_json(self, url: str, headers: dict[str, str] | None = None) -> bytes:
        attempt = 0
        while True:
            attempt += 1
            request = Request(url, headers=headers or {})
            try:
                with urlopen(request, timeout=self.timeout_s) as response:
                    return response.read()
            except HTTPError as error:
                if error.code not in self.policy.retry_statuses or attempt >= self.policy.max_attempts:
                    raise
                delay = min(self.policy.base_delay_s * (2 ** (attempt - 1)), self.policy.max_delay_s)
                time.sleep(delay)
            except URLError:
                if attempt >= self.policy.max_attempts:
                    raise
                delay = min(self.policy.base_delay_s * (2 ** (attempt - 1)), self.policy.max_delay_s)
                time.sleep(delay)
'''

BENCH_MESSAGES = [
    {
        'role': 'system',
        'content': (
            'You are a concise code reviewer. Identify concrete bugs, edge cases, '
            'and minimal fixes. Keep responses tight and structured.'
        ),
    },
    {
        'role': 'user',
        'content': (
            'Review the module below for lifecycle bugs, retry edge cases, and resource handling.\n'
            'Return:\n'
            '1. Up to three concrete issues in severity order.\n'
            '2. A short replacement implementation of `fetch_json` that rejects calls after `close()`, '
            'validates `max_attempts >= 1`, and respects a `Retry-After` numeric header when present.\n\n'
            f'```python\n{SAMPLE_MODULE}```\n'
        ),
    },
]

TOOL_CHECK_TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'read_file',
            'description': 'Read a UTF-8 text file from the workspace.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {
                        'type': 'string',
                        'description': 'Relative path inside the repository.',
                    }
                },
                'required': ['path'],
                'additionalProperties': False,
            },
        },
    }
]

TOOL_CHECK_MESSAGES = [
    {
        'role': 'system',
        'content': 'Use the provided tools when asked to inspect files.',
    },
    {
        'role': 'user',
        'content': 'Read qwen4/server.py using the read_file tool before answering.',
    },
]


@dataclass(frozen=True)
class VramSnapshot:
    gpu_name: str
    total_mib: int
    used_mib: int
    free_mib: int


def query_vram() -> VramSnapshot | None:
    """Query the first NVIDIA GPU via nvidia-smi, returning None if unavailable."""
    try:
        output = subprocess.check_output(
            [
                'nvidia-smi',
                '--query-gpu=name,memory.total,memory.used,memory.free',
                '--format=csv,noheader,nounits',
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    first_line = next((line.strip() for line in output.splitlines() if line.strip()), '')
    parts = [part.strip() for part in first_line.split(',')]
    if len(parts) < 4:
        return None
    try:
        return VramSnapshot(
            gpu_name=parts[0],
            total_mib=int(float(parts[1])),
            used_mib=int(float(parts[2])),
            free_mib=int(float(parts[3])),
        )
    except ValueError:
        return None


class VramSampler:
    """Poll GPU VRAM on a background thread to capture peak usage during inference."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[VramSnapshot] = []

    def __enter__(self) -> 'VramSampler':
        initial = query_vram()
        if initial is not None:
            self.samples.append(initial)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        final = query_vram()
        if final is not None:
            self.samples.append(final)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            snap = query_vram()
            if snap is not None:
                self.samples.append(snap)

    def summary(self) -> dict | None:
        if not self.samples:
            return None
        first = self.samples[0]
        return {
            'gpu_name': first.gpu_name,
            'total_mib': first.total_mib,
            'baseline_used_mib': first.used_mib,
            'peak_used_mib': max(item.used_mib for item in self.samples),
            'min_free_mib': min(item.free_mib for item in self.samples),
            'samples': len(self.samples),
        }


def extract_run_metrics(result: dict) -> dict:
    """Compute latency and throughput figures from a streamed chat completion."""
    usage = result.get('usage') or {}
    timings = result.get('timings') or {}

    prompt_tokens = int(usage.get('prompt_tokens') or timings.get('prompt_n') or 0)
    completion_tokens = int(usage.get('completion_tokens') or timings.get('predicted_n') or 0)
    total_s = float(result['seconds'])
    ttft_s = float(result['ttft_seconds'])
    if timings.get('prompt_ms') and ttft_s <= 0:
        ttft_s = float(timings['prompt_ms']) / 1000.0

    if timings.get('prompt_per_sec'):
        prefill_tok_s = float(timings['prompt_per_sec'])
    elif prompt_tokens > 0 and ttft_s > 0:
        prefill_tok_s = prompt_tokens / ttft_s
    else:
        prefill_tok_s = 0.0

    decode_s = max(total_s - ttft_s, 1e-6)
    if timings.get('predicted_per_sec'):
        decode_tok_s = float(timings['predicted_per_sec'])
    elif completion_tokens > 0:
        decode_tok_s = completion_tokens / decode_s
    else:
        decode_tok_s = 0.0

    return {
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'ttft_s': round(ttft_s, 3),
        'total_s': round(total_s, 3),
        'prefill_tok_s': round(prefill_tok_s, 2),
        'decode_tok_s': round(decode_tok_s, 2),
        'finish_reason': result.get('finish_reason'),
    }


def check_tool_calling(server: LocalServer) -> dict:
    """Check OpenAI-format tool serialization with a required call."""
    exchange = server.chat(
        TOOL_CHECK_MESSAGES,
        max_tokens=128,
        tools=TOOL_CHECK_TOOLS,
        tool_choice='required',
        cache_prompt=False,
    )
    response = exchange['response']
    choices = response.get('choices') or []
    if not choices:
        return {'passed': False, 'seconds': exchange['seconds'], 'error': 'Empty choices list'}

    message = choices[0].get('message') or {}
    tool_calls = message.get('tool_calls') or []
    if not tool_calls:
        return {
            'passed': False,
            'seconds': exchange['seconds'],
            'error': 'Server returned no required read_file call (verify --jinja on llama-server)',
        }

    first_call = tool_calls[0].get('function') or {}
    name = first_call.get('name')
    raw_args = first_call.get('arguments', '')
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError as error:
        return {
            'passed': False,
            'seconds': exchange['seconds'],
            'tool_name': name,
            'error': f'Invalid JSON arguments: {error}',
        }

    path = parsed_args.get('path') if isinstance(parsed_args, dict) else None
    passed = name == 'read_file' and path == 'qwen4/server.py'
    return {
        'passed': passed,
        'seconds': exchange['seconds'],
        'tool_name': name,
        'arguments': parsed_args,
        'error': None if passed else f'Unexpected tool call: {name}({parsed_args})',
    }


def summarize_runs(runs: list[dict]) -> dict:
    """Aggregate median serving metrics across timed runs."""
    return {
        'prompt_tokens': int(statistics.median(item['prompt_tokens'] for item in runs)),
        'completion_tokens': int(statistics.median(item['completion_tokens'] for item in runs)),
        'ttft_s': round(statistics.median(item['ttft_s'] for item in runs), 3),
        'total_s': round(statistics.median(item['total_s'] for item in runs), 3),
        'prefill_tok_s': round(statistics.median(item['prefill_tok_s'] for item in runs), 2),
        'decode_tok_s': round(statistics.median(item['decode_tok_s'] for item in runs), 2),
    }


def run_benchmark(
    server: LocalServer,
    *,
    runs: int = 3,
    warmup: int = 1,
    max_tokens: int = 256,
    skip_tool_check: bool = False,
) -> dict:
    if runs < 1:
        raise ValueError('--runs must be at least 1')
    if warmup < 0:
        raise ValueError('--warmup must be nonnegative')
    if max_tokens < 16:
        raise ValueError('--max-tokens must be at least 16')

    props = server.get('/props')
    context_size = props.get('default_generation_settings', {}).get('n_ctx')

    timed_runs: list[dict] = []
    with VramSampler() as sampler:
        for _ in range(warmup):
            server.chat_stream(BENCH_MESSAGES, max_tokens=max_tokens, cache_prompt=False)
        for _ in range(runs):
            stream_result = server.chat_stream(
                BENCH_MESSAGES,
                max_tokens=max_tokens,
                cache_prompt=False,
            )
            timed_runs.append(extract_run_metrics(stream_result))
        tool_check = None if skip_tool_check else check_tool_calling(server)

    return {
        'server': {
            'url': server.url,
            'model': server.model,
            'context_tokens': context_size,
        },
        'config': {
            'warmup_runs': warmup,
            'timed_runs': runs,
            'max_tokens': max_tokens,
            'cache_prompt': False,
        },
        'median': summarize_runs(timed_runs),
        'runs': timed_runs,
        'vram': sampler.summary(),
        'tool_calling': tool_check,
    }


def format_report(report: dict) -> str:
    server = report['server']
    median = report['median']
    vram = report['vram']
    tool = report['tool_calling']

    ctx = f"{server['context_tokens']:,}" if server.get('context_tokens') else 'unknown'
    lines = [
        f"Server: {server['url']} (model={server['model']}, context={ctx} tokens)",
        '',
        'Timed runs (cache_prompt=false):',
        '  Run  Prompt  Output    TTFT   Prefill    Decode    Total  Finish',
    ]
    for index, run in enumerate(report['runs'], start=1):
        lines.append(
            f"  {index:>3}  {run['prompt_tokens']:>6}  {run['completion_tokens']:>6}  "
            f"{run['ttft_s']:>5.2f}s  {run['prefill_tok_s']:>7.1f}/s  "
            f"{run['decode_tok_s']:>7.1f}/s  {run['total_s']:>6.2f}s  {run['finish_reason'] or '-'}"
        )

    lines.extend([
        '',
        'Median:',
        f"  Tokens:   {median['prompt_tokens']} input / {median['completion_tokens']} output",
        f"  Latency:  {median['ttft_s']:.2f} s TTFT, {median['total_s']:.2f} s total",
        f"  Speed:    {median['prefill_tok_s']:.2f} tok/s prefill, {median['decode_tok_s']:.2f} tok/s decode",
    ])

    if vram:
        lines.extend([
            '',
            f"GPU VRAM ({vram['gpu_name']}, {vram['total_mib']:,} MiB total):",
            f"  Peak used: {vram['peak_used_mib']:,} MiB | Min free: {vram['min_free_mib']:,} MiB "
            f"({vram['samples']} samples)",
        ])
    else:
        lines.extend(['', 'GPU VRAM: unavailable (nvidia-smi not detected)'])

    if tool is not None:
        status = 'PASS' if tool['passed'] else 'FAIL'
        detail = (
            f"{tool['tool_name']}({json.dumps(tool['arguments'])})"
            if tool['passed']
            else tool.get('error', 'unknown failure')
        )
        lines.extend(['', f"Tool calling check: {status} ({tool['seconds']:.2f} s) {detail}"])

    return '\n'.join(lines)

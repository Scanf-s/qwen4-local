"""Unit tests for qwen4 serving metrics, VRAM sampling, and tool-call checks."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch

from qwen4.bench import (
    VramSnapshot,
    check_tool_calling,
    extract_run_metrics,
    format_report,
    query_vram,
    run_benchmark,
    summarize_runs,
)
from qwen4.server import LocalServer


class FakeHTTPResponse:
    def __init__(self, lines: list[bytes]):
        self._stream = BytesIO(b''.join(lines))

    def __enter__(self):
        return self._stream

    def __exit__(self, *_):
        self._stream.close()


class BenchTests(unittest.TestCase):
    def test_extract_run_metrics_prefers_server_timings(self) -> None:
        result = {
            'seconds': 10.0,
            'ttft_seconds': 2.0,
            'usage': {'prompt_tokens': 1000, 'completion_tokens': 200},
            'timings': {
                'prompt_n': 1000,
                'prompt_ms': 1800.0,
                'prompt_per_sec': 555.55,
                'predicted_n': 200,
                'predicted_ms': 6000.0,
                'predicted_per_sec': 33.33,
            },
            'finish_reason': 'stop',
        }
        metrics = extract_run_metrics(result)
        self.assertEqual(metrics['prompt_tokens'], 1000)
        self.assertEqual(metrics['completion_tokens'], 200)
        self.assertEqual(metrics['prefill_tok_s'], 555.55)
        self.assertEqual(metrics['decode_tok_s'], 33.33)
        self.assertEqual(metrics['ttft_s'], 2.0)
        self.assertEqual(metrics['total_s'], 10.0)

    def test_extract_run_metrics_falls_back_without_timings(self) -> None:
        result = {
            'seconds': 5.0,
            'ttft_seconds': 1.0,
            'usage': {'prompt_tokens': 500, 'completion_tokens': 100},
            'timings': {},
            'finish_reason': 'length',
        }
        metrics = extract_run_metrics(result)
        self.assertEqual(metrics['prefill_tok_s'], 500.0)
        self.assertEqual(metrics['decode_tok_s'], 25.0)
        self.assertEqual(metrics['finish_reason'], 'length')

    def test_summarize_runs_computes_medians(self) -> None:
        runs = [
            {'prompt_tokens': 400, 'completion_tokens': 120, 'ttft_s': 2.0,
             'total_s': 8.0, 'prefill_tok_s': 200.0, 'decode_tok_s': 20.0},
            {'prompt_tokens': 400, 'completion_tokens': 120, 'ttft_s': 1.5,
             'total_s': 6.0, 'prefill_tok_s': 266.7, 'decode_tok_s': 26.7},
            {'prompt_tokens': 400, 'completion_tokens': 120, 'ttft_s': 1.8,
             'total_s': 7.0, 'prefill_tok_s': 222.2, 'decode_tok_s': 23.1},
        ]
        summary = summarize_runs(runs)
        self.assertEqual(summary['ttft_s'], 1.8)
        self.assertEqual(summary['total_s'], 7.0)
        self.assertEqual(summary['decode_tok_s'], 23.1)

    def test_query_vram_parses_nvidia_smi_csv(self) -> None:
        csv_output = 'NVIDIA GeForce RTX 3060 Ti, 8192, 6810, 1382\n'
        with patch('qwen4.bench.subprocess.check_output', return_value=csv_output):
            snap = query_vram()
        self.assertEqual(
            snap,
            VramSnapshot('NVIDIA GeForce RTX 3060 Ti', 8192, 6810, 1382),
        )

    def test_query_vram_handles_missing_binary(self) -> None:
        with patch('qwen4.bench.subprocess.check_output', side_effect=FileNotFoundError):
            self.assertIsNone(query_vram())

    def test_chat_stream_parses_sse_chunks_and_usage(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":42,"completion_tokens":2},'
            b'"timings":{"prompt_per_sec":150.0,"predicted_per_sec":32.5}}\n\n',
            b'data: [DONE]\n\n',
        ]
        server = LocalServer(8080, 'qwen4')
        with patch.object(server.opener, 'open', return_value=FakeHTTPResponse(sse_lines)):
            result = server.chat_stream([{'role': 'user', 'content': 'hi'}], max_tokens=16)

        self.assertEqual(result['content'], 'Hello world')
        self.assertEqual(result['finish_reason'], 'stop')
        self.assertEqual(result['usage']['prompt_tokens'], 42)
        self.assertEqual(result['timings']['predicted_per_sec'], 32.5)
        self.assertGreaterEqual(result['seconds'], result['ttft_seconds'])

    def test_check_tool_calling_accepts_valid_read_file_call(self) -> None:
        server = LocalServer(8080, 'qwen4')
        fake_exchange = {
            'seconds': 1.25,
            'response': {
                'choices': [
                    {
                        'message': {
                            'tool_calls': [
                                {
                                    'type': 'function',
                                    'function': {
                                        'name': 'read_file',
                                        'arguments': json.dumps({'path': 'qwen4/server.py'}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
        }
        with patch.object(server, 'chat', return_value=fake_exchange) as chat:
            result = check_tool_calling(server)

        self.assertEqual(chat.call_args.kwargs['tool_choice'], 'required')
        self.assertTrue(result['passed'])
        self.assertEqual(result['tool_name'], 'read_file')

    def test_run_benchmark_and_format_report(self) -> None:
        server = LocalServer(8080, 'qwen4')
        fake_stream = {
            'seconds': 5.2,
            'ttft_seconds': 1.2,
            'content': 'review',
            'usage': {'prompt_tokens': 410, 'completion_tokens': 120},
            'timings': {'prompt_per_sec': 341.6, 'predicted_per_sec': 30.0},
            'finish_reason': 'stop',
        }
        fake_tool = {
            'seconds': 0.9,
            'response': {
                'choices': [
                    {
                        'message': {
                            'tool_calls': [
                                {
                                    'function': {
                                        'name': 'read_file',
                                        'arguments': '{"path":"qwen4/server.py"}',
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        }
        snap = VramSnapshot('RTX 3060 Ti', 8192, 6500, 1692)
        with (
            patch.object(server, 'get', return_value={'default_generation_settings': {'n_ctx': 16384}}),
            patch.object(server, 'chat_stream', return_value=fake_stream),
            patch.object(server, 'chat', return_value=fake_tool),
            patch('qwen4.bench.query_vram', return_value=snap),
        ):
            report = run_benchmark(server, runs=2, warmup=1, max_tokens=128)

        text = format_report(report)
        self.assertEqual(len(report['runs']), 2)
        self.assertEqual(report['median']['decode_tok_s'], 30.0)
        self.assertEqual(report['vram']['min_free_mib'], 1692)
        self.assertTrue(report['tool_calling']['passed'])
        self.assertIn('Tool calling check: PASS', text)
        self.assertIn('RTX 3060 Ti', text)


if __name__ == '__main__':
    unittest.main()

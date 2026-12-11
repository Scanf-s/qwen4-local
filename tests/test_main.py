"""Unit tests for how the command line forwards options."""

from contextlib import redirect_stderr
from io import StringIO
import sys
import unittest
from unittest.mock import patch

from qwen4 import __main__ as cli


class MainTests(unittest.TestCase):
    def run_main(self, *args: str) -> None:
        with patch.object(sys, 'argv', ['qwen4', *args]):
            cli.main()

    def test_serve_uses_six_threads_by_default(self) -> None:
        with patch('qwen4.__main__.launch') as launch:
            self.run_main('serve')
        self.assertEqual(launch.call_args.kwargs['threads'], 6)

    def test_serve_forwards_threads_and_profile_options(self) -> None:
        with patch('qwen4.__main__.launch') as launch:
            self.run_main('serve', '--threads', '12', '--cpu-expert-layers', '36', '--batch-size', '512',
                          '--microbatch-size', '256', '--mtp')
        self.assertEqual(launch.call_args.kwargs, {
            'cpu_expert_layers': 36, 'batch_size': 512, 'microbatch_size': 256, 'threads': 12, 'mtp': True,
            'mtp_draft_tokens': 3, 'load_mode': 'mmap', 'lazy_mode': None, 'kv_cache_type': None,
            'reasoning': 'on', 'reasoning_effort': None,
        })

    def test_serve_forwards_native_linux_tuning_options(self) -> None:
        with patch('qwen4.__main__.launch') as launch:
            self.run_main(
                'serve', '--threads', '8', '--cpu-expert-layers', '34', '--batch-size', '1024',
                '--microbatch-size', '512', '--mtp', '--mtp-draft-tokens', '2',
                '--load-mode', 'none', '--lazy-mode', 'off', '--kv-cache-type', 'q8_0',
                '--reasoning', 'off', '--reasoning-effort', 'off',
            )
        self.assertEqual(launch.call_args.kwargs, {
            'cpu_expert_layers': 34, 'batch_size': 1024, 'microbatch_size': 512, 'threads': 8, 'mtp': True,
            'mtp_draft_tokens': 2, 'load_mode': 'none', 'lazy_mode': 'off', 'kv_cache_type': 'q8_0',
            'reasoning': 'off', 'reasoning_effort': 'off',
        })

    def test_setup_forwards_verify(self) -> None:
        with patch('qwen4.__main__.setup') as setup:
            self.run_main('setup', '--verify')
        self.assertEqual(setup.call_args.kwargs, {'mtp': False, 'verify': True})

    def test_setup_does_not_force_verification_by_default(self) -> None:
        with patch('qwen4.__main__.setup') as setup:
            self.run_main('setup', '--mtp')
        self.assertEqual(setup.call_args.kwargs, {'mtp': True, 'verify': False})

    def test_value_error_exits_with_message(self) -> None:
        errors = StringIO()
        with (
            patch('qwen4.__main__.launch', side_effect=ValueError('--threads must be positive')),
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_main('serve', '--threads', '0')
        self.assertEqual(raised.exception.code, 1)
        self.assertIn('--threads must be positive', errors.getvalue())


if __name__ == '__main__':
    unittest.main()

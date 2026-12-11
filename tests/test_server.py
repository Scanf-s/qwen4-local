"""Unit tests for the llama-server command line that the launcher builds."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen4.assets import CUDA_DIR, MODEL_FILE, MTP_DRAFT, RUNTIME_DIR, SHARDS
from qwen4.server import launch


def option(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


class LaunchTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.executable = self.root / 'runtime' / RUNTIME_DIR / 'llama-server'
        required = [self.executable, self.root / 'runtime' / CUDA_DIR / 'libcudart.so.12',
                    *(self.root / shard.path for shard in SHARDS)]
        for path in required:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def launch(self, **options) -> tuple[Path, list[str], dict]:
        with patch('qwen4.server.os.execve') as execve:
            launch(self.root, 16384, 8080, 'auto', 'qwen4', **options)
        execve.assert_called_once()
        return execve.call_args.args

    def test_default_arguments(self) -> None:
        executable, args, environment = self.launch()
        self.assertEqual(executable, self.executable)
        self.assertEqual(option(args, '-m'), str(self.root / 'models' / MODEL_FILE))
        self.assertIn('--jinja', args)
        self.assertEqual(option(args, '--load-mode'), 'mmap')
        self.assertEqual(option(args, '--lazy-mode'), 'on')
        self.assertIn('--cpu-moe', args)
        self.assertNotIn('--n-cpu-moe', args)
        self.assertNotIn('-ctk', args)
        self.assertNotIn('-ctv', args)
        self.assertEqual(option(args, '-ngl'), 'auto')
        self.assertEqual(option(args, '-c'), '16384')
        self.assertEqual(option(args, '-np'), '1')
        self.assertEqual(option(args, '-b'), '256')
        self.assertEqual(option(args, '-ub'), '128')
        self.assertEqual(option(args, '-t'), '6')
        self.assertEqual(option(args, '-tb'), '6')
        self.assertEqual(option(args, '--reasoning'), 'on')
        self.assertEqual(option(args, '--reasoning-effort'), 'high')
        self.assertEqual(option(args, '--host'), '127.0.0.1')
        self.assertEqual(option(args, '--port'), '8080')
        self.assertEqual(option(args, '--alias'), 'qwen4')
        self.assertNotIn('--spec-type', args)
        self.assertTrue(environment['LD_LIBRARY_PATH'].startswith(str(self.root / 'runtime' / CUDA_DIR)))

    def test_threads_option_sets_generation_and_batch_threads(self) -> None:
        _, args, _ = self.launch(threads=12)
        self.assertEqual(option(args, '-t'), '12')
        self.assertEqual(option(args, '-tb'), '12')

    def test_cpu_expert_layers_replace_cpu_moe(self) -> None:
        _, args, _ = self.launch(cpu_expert_layers=36, batch_size=512, microbatch_size=256)
        self.assertNotIn('--cpu-moe', args)
        self.assertEqual(option(args, '--n-cpu-moe'), '36')
        self.assertEqual(option(args, '-b'), '512')
        self.assertEqual(option(args, '-ub'), '256')

    def test_mtp_adds_draft_model_flags(self) -> None:
        draft = self.root / MTP_DRAFT.path
        draft.touch()
        _, args, _ = self.launch(mtp=True, mtp_draft_tokens=2)
        self.assertEqual(option(args, '--spec-type'), 'draft-mtp')
        self.assertEqual(option(args, '--spec-draft-n-max'), '2')
        self.assertEqual(option(args, '--spec-draft-model'), str(draft))
        self.assertEqual(option(args, '--spec-draft-ngl'), 'all')
        self.assertEqual(option(args, '--spec-draft-n-ubatch'), '128')

    def test_load_mode_none_defaults_lazy_mode_to_off(self) -> None:
        _, args, _ = self.launch(load_mode='none')
        self.assertEqual(option(args, '--load-mode'), 'none')
        self.assertEqual(option(args, '--lazy-mode'), 'off')

    def test_explicit_lazy_mode_and_kv_cache_type_are_forwarded(self) -> None:
        _, args, _ = self.launch(load_mode='none', lazy_mode='auto', kv_cache_type='q8_0')
        self.assertEqual(option(args, '--load-mode'), 'none')
        self.assertEqual(option(args, '--lazy-mode'), 'auto')
        self.assertEqual(option(args, '-ctk'), 'q8_0')
        self.assertEqual(option(args, '-ctv'), 'q8_0')

    def test_reasoning_off_defaults_effort_to_off(self) -> None:
        _, args, _ = self.launch(reasoning='off')
        self.assertEqual(option(args, '--reasoning'), 'off')
        self.assertEqual(option(args, '--reasoning-effort'), 'off')

    def test_reasoning_effort_override_is_forwarded(self) -> None:
        _, args, _ = self.launch(reasoning='on', reasoning_effort='low')
        self.assertEqual(option(args, '--reasoning'), 'on')
        self.assertEqual(option(args, '--reasoning-effort'), 'low')

    def test_missing_draft_model_suggests_mtp_setup(self) -> None:
        with patch('qwen4.server.os.execve') as execve:
            with self.assertRaisesRegex(ValueError, r'python3 -m qwen4 setup --mtp'):
                launch(self.root, 16384, 8080, 'auto', 'qwen4', mtp=True)
        execve.assert_not_called()

    def test_missing_shard_suggests_setup(self) -> None:
        (self.root / SHARDS[1].path).unlink()
        with patch('qwen4.server.os.execve') as execve:
            with self.assertRaisesRegex(ValueError, r'Run `python3 -m qwen4 setup` first') as raised:
                launch(self.root, 16384, 8080, 'auto', 'qwen4')
        self.assertIn(SHARDS[1].path, str(raised.exception))
        execve.assert_not_called()

    def test_invalid_values_are_rejected_before_launch(self) -> None:
        cases = [
            ({'threads': 0}, '--threads must be positive'),
            ({'batch_size': 0}, '--batch-size and --microbatch-size must be positive'),
            ({'microbatch_size': 0}, '--batch-size and --microbatch-size must be positive'),
            ({'cpu_expert_layers': -1}, '--cpu-expert-layers must be nonnegative'),
            ({'mtp_draft_tokens': 0}, '--mtp-draft-tokens must be positive'),
            ({'load_mode': 'invalid'}, '--load-mode must be one of'),
            ({'lazy_mode': 'invalid'}, '--lazy-mode must be one of'),
            ({'kv_cache_type': 'int8'}, '--kv-cache-type must be one of'),
            ({'reasoning': 'maybe'}, '--reasoning must be one of'),
            ({'reasoning_effort': 'max'}, '--reasoning-effort must be one of'),
            ({'reasoning': 'off', 'reasoning_effort': 'high'}, '--reasoning off requires --reasoning-effort off'),
        ]
        for options, message in cases:
            with self.subTest(options=options):
                with patch('qwen4.server.os.execve') as execve:
                    with self.assertRaisesRegex(ValueError, message):
                        launch(self.root, 16384, 8080, 'auto', 'qwen4', **options)
                execve.assert_not_called()


if __name__ == '__main__':
    unittest.main()

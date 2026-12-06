"""Unit tests for verified downloads, the checksum cache, and runtime extraction."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from qwen4 import assets
from qwen4.assets import Download, download_file, extract_runtime, file_identity, setup, verify_file


PAYLOAD = b'qwen4 test payload\n'
FIVE_SECONDS_NS = 5_000_000_000


def make_download(payload: bytes = PAYLOAD) -> Download:
    return Download('models/test.gguf', 'https://example.invalid/test.gguf', len(payload),
                    hashlib.sha256(payload).hexdigest())


def fake_curl(payload: bytes) -> Mock:
    def write_output(args, check):
        Path(args[args.index('--output') + 1]).write_bytes(payload)
    return Mock(side_effect=write_output)


def move_mtime(path: Path, offset_ns: int = FIVE_SECONDS_NS) -> None:
    # Five seconds is larger than the timestamp resolution of common filesystems.
    status = path.stat()
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + offset_ns))


class AssetTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.download = make_download()
        self.path = self.root / self.download.path
        self.partial = self.path.with_name(self.path.name + '.part')
        self.record = self.path.with_name(self.path.name + '.verified')
        self.output = StringIO()
        self.errors = StringIO()
        streams = ExitStack()
        streams.enter_context(redirect_stdout(self.output))
        streams.enter_context(redirect_stderr(self.errors))
        self.addCleanup(streams.close)

    def download_once(self) -> None:
        with patch('qwen4.assets.subprocess.run', fake_curl(PAYLOAD)):
            download_file(self.root, self.download)

    def count_hashes(self, **options) -> int:
        with patch('qwen4.assets.file_digest', wraps=hashlib.file_digest) as digest:
            download_file(self.root, self.download, **options)
        return digest.call_count

    def read_record(self) -> dict:
        return json.loads(self.record.read_text())

    def leftover_files(self) -> list[str]:
        return sorted(path.name for path in self.path.parent.iterdir())

    def test_verify_file_reports_expected_and_actual_size(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b'abc')
        with self.assertRaisesRegex(ValueError, rf'expected {len(PAYLOAD)} bytes, found 3; move the file aside'):
            verify_file(self.path, self.download)

    def test_verify_file_rejects_checksum_mismatch(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b'x' * len(PAYLOAD))
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            verify_file(self.path, self.download)

    def test_verify_file_rejects_file_that_changes_during_hash(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(PAYLOAD)

        def change_file_while_hashing(stream, name):
            move_mtime(self.path)
            return hashlib.file_digest(stream, name)

        with patch('qwen4.assets.file_digest', side_effect=change_file_while_hashing):
            with self.assertRaisesRegex(ValueError, 'changed while setup was verifying it'):
                verify_file(self.path, self.download)

    def test_download_moves_file_into_place_and_saves_checksum(self) -> None:
        self.download_once()
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        self.assertEqual(self.leftover_files(), ['test.gguf', 'test.gguf.verified'])
        self.assertEqual(self.read_record(),
                         {**file_identity(self.path.stat()), 'sha256': self.download.sha256})

    def test_unchanged_file_uses_cached_checksum(self) -> None:
        self.download_once()
        with patch('qwen4.assets.subprocess.run') as curl:
            self.assertEqual(self.count_hashes(), 0)
        curl.assert_not_called()
        self.assertIn('Verified models/test.gguf (cached checksum)', self.output.getvalue())

    def test_each_file_status_field_invalidates_the_cache(self) -> None:
        self.download_once()
        for key in ('inode', 'size', 'mtime_ns', 'ctime_ns'):
            with self.subTest(key=key):
                record = self.read_record()
                self.record.write_text(json.dumps({**record, key: record[key] + 1}))
                self.assertEqual(self.count_hashes(), 1)
                self.assertEqual(self.read_record(), record)
                self.assertEqual(self.count_hashes(), 0)

    def test_malformed_checksum_record_hashes_again(self) -> None:
        self.download_once()
        for contents in ('not json', '[]', '{"size": 19}'):
            with self.subTest(contents=contents):
                self.record.write_text(contents)
                self.assertEqual(self.count_hashes(), 1)
                self.assertEqual(self.read_record()['sha256'], self.download.sha256)

    def test_checksum_record_for_another_release_is_ignored(self) -> None:
        self.download_once()
        self.record.write_text(json.dumps({**self.read_record(), 'sha256': '0' * 64}))
        self.assertEqual(self.count_hashes(), 1)

    def test_verify_option_always_hashes(self) -> None:
        self.download_once()
        self.assertEqual(self.count_hashes(verify=True), 1)
        self.assertEqual(self.count_hashes(verify=True), 1)

    def test_changed_contents_fail_and_remove_stale_record(self) -> None:
        self.download_once()
        self.path.write_bytes(b'Y' * len(PAYLOAD))
        move_mtime(self.path)
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            download_file(self.root, self.download)
        self.assertFalse(self.record.exists())

    def test_undeletable_old_record_still_allows_full_verification(self) -> None:
        self.download_once()
        with patch.object(Path, 'unlink', side_effect=PermissionError('read-only')):
            self.assertEqual(self.count_hashes(verify=True), 1)
        self.assertIn('could not remove the old checksum result', self.errors.getvalue())

    def test_unwritable_checksum_record_only_warns(self) -> None:
        with (
            patch('qwen4.assets.subprocess.run', fake_curl(PAYLOAD)),
            patch('qwen4.assets.mkstemp', side_effect=PermissionError('read-only')),
        ):
            download_file(self.root, self.download)
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        self.assertEqual(self.leftover_files(), ['test.gguf'])
        self.assertIn('could not save the checksum result', self.errors.getvalue())

    def test_failed_record_rename_removes_temporary_file(self) -> None:
        self.download_once()
        self.record.unlink()
        with patch.object(Path, 'replace', side_effect=OSError('rename failed')):
            download_file(self.root, self.download)
        self.assertEqual(self.leftover_files(), ['test.gguf'])
        self.assertIn('rename failed', self.errors.getvalue())

    def test_oversized_partial_download_fails_before_curl(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(PAYLOAD + b'extra')
        with patch('qwen4.assets.subprocess.run') as curl:
            with self.assertRaisesRegex(ValueError, 'larger than expected .*delete it and run setup again'):
                download_file(self.root, self.download)
        curl.assert_not_called()
        self.assertTrue(self.partial.exists())

    def test_complete_partial_download_skips_curl(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(PAYLOAD)
        with patch('qwen4.assets.subprocess.run') as curl:
            download_file(self.root, self.download)
        curl.assert_not_called()
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        self.assertTrue(self.record.exists())

    def test_partial_replaced_after_verification_is_not_recorded(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(PAYLOAD)
        replacement = self.partial.with_name('replacement')

        def verify_then_replace(path, download):
            status = verify_file(path, download)
            replacement.write_bytes(b'Z' * len(PAYLOAD))
            os.replace(replacement, path)
            return status

        with patch('qwen4.assets.verify_file', side_effect=verify_then_replace):
            with self.assertRaisesRegex(ValueError, 'changed during setup; move the file aside'):
                download_file(self.root, self.download)
        self.assertFalse(self.record.exists())
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            download_file(self.root, self.download)

    def test_setup_passes_verify_option_to_every_download(self) -> None:
        archive = self.root / 'archive.tar.gz'
        with (
            patch('qwen4.assets.download_file', return_value=archive) as download,
            patch('qwen4.assets.extract_runtime') as extract,
        ):
            setup(self.root, mtp=True, verify=True)
        self.assertEqual(download.call_count, len(assets.ARCHIVES) + len(assets.SHARDS) + 1)
        self.assertTrue(all(call.kwargs == {'verify': True} for call in download.call_args_list))
        self.assertEqual(extract.call_count, 2)


class ExtractRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def make_archive(self, member: str) -> Path:
        source = self.root / 'source'
        (source / member).parent.mkdir(parents=True)
        (source / member).write_text('binary\n')
        archive = self.root / 'runtime.tar.gz'
        top = member.split('/')[0]
        with tarfile.open(archive, 'w:gz') as contents:
            contents.add(source / top, arcname=top)
        return archive

    def test_extract_runtime_moves_directory_into_place(self) -> None:
        archive = self.make_archive('llama-test/llama-server')
        runtime = self.root / 'runtime'
        extract_runtime(archive, runtime, 'llama-test', 'llama-server')
        self.assertTrue((runtime / 'llama-test' / 'llama-server').is_file())
        self.assertEqual([path.name for path in runtime.iterdir()], ['llama-test'])

    def test_extract_runtime_rejects_archive_without_entry(self) -> None:
        archive = self.make_archive('llama-test/other-file')
        runtime = self.root / 'runtime'
        with self.assertRaisesRegex(ValueError, 'does not contain llama-test/llama-server'):
            extract_runtime(archive, runtime, 'llama-test', 'llama-server')
        self.assertEqual(list(runtime.iterdir()), [])

    def test_extract_runtime_rejects_incomplete_directory(self) -> None:
        (self.root / 'runtime' / 'llama-test').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'Incomplete runtime'):
            extract_runtime(self.root / 'unused.tar.gz', self.root / 'runtime', 'llama-test', 'llama-server')


if __name__ == '__main__':
    unittest.main()

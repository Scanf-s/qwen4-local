"""Pinned, checksum-verified model and runtime downloads."""

from contextlib import suppress
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, mkstemp


RELEASE = 'b13024'
RUNTIME_DIR = f'llama-{RELEASE}'
CUDA_DIR = f'cudart-llama-{RELEASE}-bin-ubuntu-cuda-12.8-x64'
MODEL_NAME = 'Qwen4-35B-A3B-Q4_K_M'
MODEL_REVISION = 'd41263c'
MODEL_FILE = f'{MODEL_NAME}-00001-of-00003.gguf'

RELEASE_URL = f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}'
MODEL_URL = f'https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/{MODEL_REVISION}'


@dataclass(frozen=True)
class Download:
    path: str
    url: str
    size: int
    sha256: str


ARCHIVES = (
    Download('downloads/llama.tar.gz', f'{RELEASE_URL}/llama-{RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz',
             229_950_281, 'f8af3ef71741a4f5c74abcc53753a9ff5e83ed108f8a0e170bbee3a729e7d236'),
    Download('downloads/cudart.tar.gz', f'{RELEASE_URL}/{CUDA_DIR}.tar.gz',
             594_379_547, '3c9026a42f4ee1b9fd800f715481aa24f8fe4aa0d69540067bb3b7a25e9a75e2'),
)

def model_shard(index: int, size: int, checksum: str) -> Download:
    filename = f'{MODEL_NAME}-{index:05d}-of-00003.gguf'
    return Download(f'models/{filename}', f'{MODEL_URL}/{filename}', size, checksum)


SHARDS = (
    model_shard(1, 10_948_032, '3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c'),
    model_shard(2, 27_989_660_224, '5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634'),
    model_shard(3, 4_897_230_240, '70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7'),
)

MTP_FILE = 'mtp-Qwen4-35B-A3B-Q4_0.gguf'
MTP_DRAFT = Download(f'models/{MTP_FILE}', f'{MODEL_URL}/{MTP_FILE}',
                     1_087_188_640, '65db70f620a446b38b027c5e74ae6414b4a082b0fb357fc2d92cdd245f1256e5')


def file_identity(status: os.stat_result) -> dict[str, int]:
    """Return the file status fields that change when a file is replaced or rewritten."""
    return {'inode': status.st_ino, 'size': status.st_size, 'mtime_ns': status.st_mtime_ns,
            'ctime_ns': status.st_ctime_ns}


def verify_file(path: Path, download: Download) -> os.stat_result:
    """Hash the open file and return its status, which stayed the same during the hash."""
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if before.st_size != download.size:
            raise ValueError(f'Unexpected size for {path}: expected {download.size:,} bytes, '
                             f'found {before.st_size:,}; move the file aside and run setup again')
        checksum = file_digest(stream, 'sha256').hexdigest()
        after = os.fstat(stream.fileno())
    if file_identity(after) != file_identity(before):
        raise ValueError(f'{path} changed while setup was verifying it; run setup again')
    if checksum != download.sha256:
        raise ValueError(f'Checksum mismatch for {path}; move the file aside and run setup again')
    return before


def checksum_record(path: Path) -> Path:
    return path.with_name(path.name + '.verified')


def has_cached_checksum(path: Path, download: Download) -> bool:
    # The file status detects ordinary changes to trusted local files, such as a new download, an
    # edit, or a copy. It does not detect deliberate tampering, so `setup --verify` hashes again.
    try:
        record = json.loads(checksum_record(path).read_text())
        current = file_identity(path.stat())
        return (record['sha256'] == download.sha256 and record['size'] == download.size
                and all(record[key] == value for key, value in current.items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def discard_checksum(path: Path) -> None:
    try:
        checksum_record(path).unlink(missing_ok=True)
    except OSError as error:
        print(f'Warning: could not remove the old checksum result for {path}: {error}', file=sys.stderr)


def save_checksum(path: Path, download: Download, status: os.stat_result) -> None:
    record = checksum_record(path)
    contents = json.dumps({**file_identity(status), 'sha256': download.sha256}) + '\n'
    staging: Path | None = None
    try:
        descriptor, name = mkstemp(dir=record.parent, prefix=record.name + '.', suffix='.tmp')
        staging = Path(name)
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(contents)
        staging.replace(record)
    except OSError as error:
        if staging is not None:
            with suppress(OSError):
                staging.unlink()
        # The file itself is verified, so a read-only asset directory only loses the cache.
        print(f'Warning: could not save the checksum result for {path}: {error}', file=sys.stderr)


def download_file(root: Path, download: Download, *, verify: bool = False) -> Path:
    path = root / download.path
    if path.is_file():
        if not verify and has_cached_checksum(path, download):
            print(f'Verified {download.path} (cached checksum)', flush=True)
            return path
        discard_checksum(path)
        status = verify_file(path, download)
        save_checksum(path, download, status)
        print(f'Verified {download.path}', flush=True)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    partial_size = partial.stat().st_size if partial.exists() else 0
    if partial_size > download.size:
        raise ValueError(f'{partial} is larger than expected ({partial_size:,} bytes, expected '
                         f'{download.size:,}); delete it and run setup again')
    if partial_size < download.size:
        print(f'Downloading {download.path}', flush=True)
        subprocess.run(['curl', '--fail', '--location', '--retry', '2', '--continue-at', '-',
                        '--connect-timeout', '20', '--progress-bar', '--output', str(partial),
                        download.url], check=True)
    verified = verify_file(partial, download)
    partial.replace(path)
    installed = path.stat()
    # A rename updates ctime, so only the fields that a rename keeps can show that this is the
    # verified file. The record then stores the status after the rename.
    if (installed.st_ino, installed.st_size, installed.st_mtime_ns) != (
            verified.st_ino, verified.st_size, verified.st_mtime_ns):
        raise ValueError(f'{path} changed during setup; move the file aside and run setup again')
    save_checksum(path, download, installed)
    return path


def extract_runtime(archive: Path, runtime_root: Path, directory: str, entry: str) -> None:
    destination = runtime_root / directory
    if (destination / entry).is_file():
        return
    if destination.exists():
        raise ValueError(f'Incomplete runtime at {destination}; move it aside and run setup again')

    runtime_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=runtime_root) as staging:
        with tarfile.open(archive) as contents:
            contents.extractall(staging, filter='data')
        extracted = Path(staging) / directory
        if not (extracted / entry).is_file():
            raise ValueError(f'{archive} does not contain {directory}/{entry}')
        extracted.rename(destination)


def setup(root: Path, *, mtp: bool = False, verify: bool = False) -> None:
    runtime_archive, cuda_archive = (download_file(root, item, verify=verify) for item in ARCHIVES)
    extract_runtime(runtime_archive, root / 'runtime', RUNTIME_DIR, 'llama-server')
    extract_runtime(cuda_archive, root / 'runtime', CUDA_DIR, 'libcudart.so.12')
    for shard in SHARDS:
        download_file(root, shard, verify=verify)
    if mtp:
        download_file(root, MTP_DRAFT, verify=verify)

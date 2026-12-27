"""Private run storage and a standard-library-only local installer."""

import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest, sha256
from io import BufferedReader
from pathlib import Path
from tempfile import NamedTemporaryFile

from contract import Export
from errors import PipelineError, Reason

MAX_RECORD_BYTES = 16 << 20


def private_directory(directory: Path) -> Path:
    directory = directory.expanduser().absolute()
    for entry in reversed((directory, *directory.parents)):
        if entry.is_symlink():
            # macOS exposes its system temporary directories through these aliases.
            if (
                sys.platform == "darwin"
                and entry in (Path("/tmp"), Path("/var"))
                and entry.resolve() == Path("/private") / entry.name
            ):
                continue
            raise PipelineError(Reason.SYMLINKED_DIRECTORY)
    root = directory.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]) or any(
        (p / ".git").exists(follow_symlinks=False) for p in (root, *root.parents)
    ):
        raise PipelineError(Reason.INSIDE_CHECKOUT)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = root.stat(follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
        raise PipelineError(Reason.DIRECTORY_PERMISSIONS)
    return root


@contextmanager
def exclusive(root: Path) -> Iterator[None]:
    """Serialize commands in a run without leaving lock files after a crash."""
    import fcntl

    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PipelineError(Reason.RUN_BUSY) from error
        yield
    finally:
        os.close(fd)


@contextmanager
def open_file(path: Path) -> Iterator[BufferedReader]:
    """Open a regular file without following a final link."""
    if not path.is_file(follow_symlinks=False):
        raise PipelineError(Reason.INVALID_FILE)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with open(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PipelineError(Reason.INVALID_FILE)
        yield stream


@contextmanager
def verified_file(
    path: Path, digest: str, *, size: int | None = None, mismatch: Reason = Reason.ARCHIVE_DIGEST
) -> Iterator[BufferedReader]:
    """Keep the authenticated descriptor open through the last read."""
    with open_file(path) as stream:
        info = os.fstat(stream.fileno())
        if size is not None and info.st_size != size:
            raise PipelineError(Reason.ARCHIVE_LENGTH)
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise PipelineError(mismatch)
        stream.seek(0)
        yield stream
        # A renamed replacement cannot redirect an open file. Also reject
        # observed in-place changes before committing a streamed result.
        final = os.fstat(stream.fileno())
        if final.st_size != info.st_size or final.st_mtime_ns != info.st_mtime_ns:
            raise PipelineError(mismatch)


def read_file(path: Path, limit: int = MAX_RECORD_BYTES) -> bytes:
    with open_file(path) as stream:
        size = os.fstat(stream.fileno()).st_size
        if not 0 < size <= limit:
            raise PipelineError(Reason.INVALID_FILE)
        payload = stream.read(size + 1)
    if len(payload) != size:
        raise PipelineError(Reason.FILE_LENGTH)
    return payload


def reviewed_graph(path: Path, export: Export) -> bytes:
    payload = read_file(path, export.max_model_bytes)
    if sha256(payload).hexdigest() != export.sha256:
        raise PipelineError(Reason.UNKNOWN_EXPORT)
    return payload


def publish(path: Path, payload: bytes) -> None:
    """Only expose complete files. A concurrent writer cannot be replaced."""
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(payload)
        tmp.close()
        path.hardlink_to(tmp.name)


def json_bytes(record: object) -> bytes:
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


def digest(value: object) -> str:
    """Compare JSON values independent of field order, preserving numeric types."""
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def records_digest(*records: bytes) -> str:
    """Bind the exact published bytes in a fixed order, including record boundaries."""
    return sha256(b"".join(sha256(blob).digest() for blob in records)).hexdigest()


def publish_pair(first: Path, payload: bytes, final: Path, commit: bytes) -> None:
    """Publish the completion marker last. An interrupted first step can be reused
    only when reproducing the exact same bytes."""
    if final.exists(follow_symlinks=False):
        raise FileExistsError
    if first.exists(follow_symlinks=False):
        if read_file(first) != payload:
            raise FileExistsError
    else:
        publish(first, payload)
    publish(final, commit)


def install(source: Path, directory: Path, export: Export) -> None:
    payload = reviewed_graph(source, export)
    target = private_directory(directory) / export.filename
    if target.exists(follow_symlinks=False):
        if not target.is_file(follow_symlinks=False) or target.stat().st_size != len(payload):
            raise FileExistsError
        if read_file(target, export.max_model_bytes) != payload:
            raise FileExistsError
        return
    publish(target, payload)

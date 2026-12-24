"""Private run storage and a standard-library-only local installer."""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from contract import CONTRACT
from errors import PipelineError


def private_directory(directory: Path) -> Path:
    directory = directory.expanduser()
    if directory.is_symlink() or directory.parent.is_symlink():
        raise PipelineError("Use a local directory without symlinks")
    root = directory.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]) or any(
        (p / ".git").exists(follow_symlinks=False) for p in (root, *root.parents)
    ):
        raise PipelineError("Use a private directory outside all checkouts")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = root.stat(follow_symlinks=False)
    if info.st_mode & 0o077 or info.st_uid != os.getuid():
        raise PipelineError("Use an owner-only directory")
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
            raise PipelineError("Run directory is busy") from error
        yield
    finally:
        os.close(fd)


def read_file(path: Path, limit: int = CONTRACT.max_model_bytes) -> bytes:
    if not path.is_file(follow_symlinks=False) or not 0 < path.stat().st_size <= limit:
        raise PipelineError("Expected a bounded regular file")
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if not 0 < len(payload) <= limit:
        raise PipelineError("Unexpected file length")
    return payload


def reviewed_graph(path: Path) -> bytes:
    payload = read_file(path)
    if sha256(payload).hexdigest() != CONTRACT.sha256:
        raise PipelineError("Unrecognized export")
    return payload


def publish(path: Path, payload: bytes) -> None:
    """Only expose complete files. A concurrent writer cannot be replaced."""
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(payload)
        tmp.close()
        path.hardlink_to(tmp.name)


def json_bytes(record: object) -> bytes:
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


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


def install(source: Path, directory: Path) -> None:
    payload = reviewed_graph(source)
    target = private_directory(directory) / CONTRACT.filename
    if target.exists(follow_symlinks=False):
        if not target.is_file(follow_symlinks=False) or target.stat().st_size != len(payload):
            raise FileExistsError
        if read_file(target) != payload:
            raise FileExistsError
        return
    publish(target, payload)

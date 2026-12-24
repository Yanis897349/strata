"""Private run storage and a standard-library-only local installer."""

import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from contract import CONTRACT
from errors import PipelineError, Reason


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


def read_file(path: Path, limit: int = CONTRACT.max_model_bytes) -> bytes:
    if not path.is_file(follow_symlinks=False):
        raise PipelineError(Reason.INVALID_FILE)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise PipelineError(Reason.INVALID_FILE)
        payload = stream.read(info.st_size + 1)
    if len(payload) != info.st_size:
        raise PipelineError(Reason.FILE_LENGTH)
    return payload


def reviewed_graph(path: Path) -> bytes:
    payload = read_file(path)
    if sha256(payload).hexdigest() != CONTRACT.sha256:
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

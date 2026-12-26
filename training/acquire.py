"""Explicit downloads. Publish only complete, byte-verified research archives."""

import os
import re
import stat
from dataclasses import dataclass
from hashlib import file_digest
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo

from contract import json_object
from errors import PipelineError, Reason

HEADERS = {"User-Agent": "StrataResearch/1.0"}


@dataclass(frozen=True, slots=True)
class Archive:
    name: str
    url: str
    size: int
    sha256: str

    def check(self, path: Path) -> None:
        if not path.is_file(follow_symlinks=False) or path.stat().st_size != self.size:
            raise PipelineError(Reason.ARCHIVE_LENGTH)
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise PipelineError(Reason.ARCHIVE_DIGEST)

    def fetch(self, root: Path) -> None:
        path = root / self.name
        if path.exists(follow_symlinks=False):
            self.check(path)
        else:
            self._fetch(path)

    def _fetch(self, path: Path) -> None:
        with NamedTemporaryFile(dir=path.parent, suffix=".zip.part", delete_on_close=False) as tmp:
            self._write(tmp.file)
            tmp.close()
            part = Path(tmp.name)
            self.check(part)
            path.hardlink_to(part)

    def _write(self, stream: IO[bytes]) -> None:
        with urlopen(Request(self.url, headers=HEADERS), timeout=120) as response:
            self._copy(response, stream)

    def _copy(self, response: IO[bytes], stream: IO[bytes]) -> None:
        remaining = self.size - stream.tell()
        while chunk := response.read(1 << 20):
            if len(chunk) > remaining:
                raise PipelineError(Reason.EXCESS_DOWNLOAD)
            stream.write(chunk)
            remaining -= len(chunk)


class Resumable(Archive):
    """Keep interrupted transfers for resumption. Discard a proven corrupt partial."""

    def _fetch(self, path: Path) -> None:
        part = path.with_name(self.name + ".part")
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(part, flags, 0o600), "ab") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                raise PipelineError(Reason.INVALID_FILE)
            start = info.st_size
            if start < self.size:
                headers = HEADERS | {"Range": f"bytes={start}-{self.size - 1}"}
                with urlopen(Request(self.url, headers=headers), timeout=120) as response:
                    expected = f"bytes {start}-{self.size - 1}/{self.size}"
                    partial = (
                        response.status == 206 and response.headers.get("Content-Range") == expected
                    )
                    complete = (
                        start == 0
                        and response.status == 200
                        and response.headers.get("Content-Length") == str(self.size)
                    )
                    if not partial and not complete:
                        raise PipelineError(Reason.ARCHIVE_LENGTH)
                    self._copy(response, stream)
        try:
            self.check(part)
        except PipelineError as error:
            # A complete file with the wrong digest can never be resumed. Preserve
            # short transfers and never remove a replacement file or a published copy.
            if error.reason is Reason.ARCHIVE_DIGEST and os.path.samestat(
                info, part.stat(follow_symlinks=False)
            ):
                part.unlink()
            raise
        path.hardlink_to(part)
        part.unlink()


class Series(Archive):
    """Build a byte-reproducible ZIP from a versioned Zenodo collection of loose PNGs."""

    def manifest(self) -> dict[str, int]:
        limit = 2 << 20
        with urlopen(Request(self.url, headers=HEADERS), timeout=120) as response:
            record = response.read(limit + 1)
        if len(record) > limit:
            raise PipelineError(Reason.EXCESS_DOWNLOAD)
        metadata = json_object(record, Reason.INVALID_COHORT)
        files = metadata.get("files")
        if not isinstance(files, list) or not 0 < len(files) <= 100:
            raise PipelineError(Reason.INVALID_COHORT)
        sizes: dict[str, int] = {}
        for item in files:
            if not isinstance(item, dict):
                raise PipelineError(Reason.INVALID_COHORT)
            key, size = item.get("key"), item.get("size")
            if (
                not isinstance(key, str)
                or not re.fullmatch("[0-9]+_(pa|lat)[.]png", key.lower())
                or key in sizes
                or type(size) is not int
                or not 0 < size <= 16 << 20
            ):
                raise PipelineError(Reason.INVALID_FILE)
            sizes[key] = size
        if sum(sizes.values()) >= self.size:
            raise PipelineError(Reason.EXCESS_DOWNLOAD)
        return sizes

    def member(self, name: str, size: int) -> bytes:
        request = Request(f"{self.url}/files/{name}/content", headers=HEADERS)
        # A dropped connection late in a hundred-file series should not require
        # starting again. Respect server responses, including rate limits.
        retries = 2
        while True:
            try:
                with urlopen(request, timeout=120) as response:
                    blob = response.read(size + 1)
                if len(blob) != size:
                    raise PipelineError(Reason.FILE_LENGTH)
                return bytes(blob)
            except HTTPError:
                raise
            except ConnectionError, TimeoutError, IncompleteRead, URLError:
                if not retries:
                    raise
                retries -= 1

    def _write(self, stream: IO[bytes]) -> None:
        with ZipFile(stream, "w") as archive:
            for name, size in sorted(self.manifest().items()):
                archive.writestr(ZipInfo(name), self.member(name, size))

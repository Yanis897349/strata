"""Adult Shenzhen frontal series. Protocol PA is weak supervision for training only."""

import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import IO
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

import preprocess
from acquire import Archive, download
from errors import PipelineError, Reason
from view import raster
from view.sources import Case, Label, Part

URL = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/"
READINGS = "38ed8ea5253cadc36eed46548dc81f239d70c867a936204795dafd04766a8dfa"


def adult(raw: bytes) -> bool:
    """Accept only explicit adult ages in years. Never retain free-text reports."""
    header = raw.splitlines()[0].strip().lower() if raw else b""
    match = re.fullmatch(rb"(?:male|female)\s*(\d{1,3})\s*(?:yr|yrs|year|years|y)[.]?", header)
    return match is not None and 18 <= int(match[1]) <= 99


class Series(Archive):
    def inclusion(self, key: str) -> tuple[bool, bytes]:
        raw = download(f"{self.url}ClinicalReadings/{key}.txt", 32 << 10)
        return adult(raw), sha256(raw).digest()

    def image(self, key: str) -> bytes:
        return download(f"{self.url}CXR_png/{key}.png", preprocess.IMAGE_RULES.max_bytes)

    def _write(self, stream: IO[bytes]) -> None:
        listing = download(self.url + "CXR_png/index.html", 2 << 20)
        names = sorted(re.findall(rb"href='([a-zA-Z0-9_]+)[.]png'", listing))
        if len(names) != 662 or len(set(names)) != 662:
            raise PipelineError(Reason.COHORT_SIZE)
        keys = [name.decode("ascii") for name in names]
        with ThreadPoolExecutor(max_workers=4) as pool:
            flags, proofs = zip(*pool.map(self.inclusion, keys, buffersize=12), strict=True)
            if sha256(b"".join(proofs)).hexdigest() != READINGS:
                raise PipelineError(Reason.ARCHIVE_DIGEST)
            retained = [i for i, keep in enumerate(flags) if keep]
            selected = (keys[i] for i in retained)
            with ZipFile(stream, "w") as archive:
                images = pool.map(self.image, selected, buffersize=8)
                for i, image in zip(retained, images, strict=True):
                    if stream.tell() + len(image) > self.size:
                        raise PipelineError(Reason.EXCESS_DOWNLOAD)
                    archive.writestr(ZipInfo(f"{i:05d}.png"), image)


ARCHIVE = Series(
    "shenzhen.zip",
    URL,
    3532926770,
    "5f54c510280eaebb8f3cd40bd08674dd590a87a2f3e7727f9384039410e9969a",
)


def convert(blob: bytes) -> preprocess.Pixels:
    """Resolve the source palette before any resizing. Half run white to black."""
    image, _ = preprocess.read_png(blob, allow_conversion=True)
    if image.mode == "P":
        palette = image.getpalette()
        if palette is None or len(palette) != 768:
            raise PipelineError(Reason.EXPECTED_GRAYSCALE)
        levels = np.arange(256, dtype=np.uint8).repeat(3)
        if not (np.array_equal(levels, palette) or np.array_equal(levels[::-1], palette)):
            raise PipelineError(Reason.EXPECTED_GRAYSCALE)
    elif image.mode == "RGB":
        r, g, b = image.split()
        if r != g or g != b:
            raise PipelineError(Reason.EXPECTED_GRAYSCALE)
    else:
        raise PipelineError(Reason.EXPECTED_GRAYSCALE)
    size = preprocess.SIDE, preprocess.SIDE
    gray = image.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.uint8)


def examples(root: Path) -> Iterator[raster.Example]:
    with ARCHIVE.open_zip(root) as archive:
        if len(archive.filelist) != 607:
            raise PipelineError(Reason.COHORT_SIZE)
        # No longitudinal linkage is available. Keep every case on the same
        # side of the split and let the global audit remove any linked copy.
        for entry in archive.infolist():
            case = Case("shenzhen", entry.filename, Label.PA, Part.TRAIN)
            yield raster.from_pixels(case, convert(archive.read(entry)))

"""Native inputs and the narrower set of allowed research conversions."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import preprocess
from errors import PipelineError, Reason
from view import sources
from view.sources import Case, Label, Part


@dataclass(frozen=True, slots=True, repr=False)
class Example:
    case: Case
    pixels: preprocess.Pixels
    original: bytes | None
    usable: bool
    grouping_only: bool = False

    def png(self) -> bytes:
        if self.original is not None:
            return self.original
        stream = BytesIO()
        Image.fromarray(self.pixels).save(stream, format="PNG", compress_level=1)
        return stream.getvalue()


def _jpeg_end(blob: bytes, *, stored: bool) -> int:
    """Find the first actual EOI, skipping length-delimited data and stuffed scan bytes."""
    if len(blob) > preprocess.IMAGE_RULES.max_bytes or blob[128:132] == b"DICM":
        raise PipelineError(Reason.INVALID_JPEG)
    start = 2  # SOI
    scan = exif = False
    while start < len(blob):
        marker = blob.find(b"\xff", start)
        if marker < 0 or marker + 1 >= len(blob) or (not scan and marker != start):
            break
        code = blob[marker + 1]
        if code == 0xFF:
            start = marker + 1
            continue
        start = marker + 2
        if scan and (code == 0 or 0xD0 <= code <= 0xD7):
            continue
        if code == 0xD9 and scan:
            return start
        if code in (0, 0xD8, 0xD9):
            break
        length = int.from_bytes(blob[start : start + 2])
        end = start + length
        if length < 2 or end > len(blob):
            break
        if code == 0xE1 and blob.startswith(b"Exif\0\0", start + 2, end):
            if exif or scan:
                break
            direction = preprocess.orientation(memoryview(blob)[start + 8 : end])
            if direction != 1 and not stored:
                break
            exif = True
        if code == 0xDA:
            scan = True
        start = end
    raise PipelineError(Reason.INVALID_JPEG)


def _convert(image: Image.Image) -> preprocess.Pixels:
    if image.mode == "I;16":
        codes = np.asarray(image, dtype=np.float32)
        codes -= codes.min()
        gray = Image.fromarray(np.rint(codes * (255 / max(float(codes.max()), 1))).astype(np.uint8))
    elif image.mode in ("L", "RGB") or (
        image.mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255)
    ):
        gray = image.convert("L")
    else:
        raise PipelineError(Reason.EXPECTED_GRAYSCALE)
    pixels: preprocess.Pixels = np.asarray(
        gray.resize((preprocess.SIDE, preprocess.SIDE), Image.Resampling.BILINEAR)
    )
    return pixels


def decode(pair: tuple[Case, bytes]) -> Example:
    case, blob = pair
    original = None
    grouping_only = False
    if blob.startswith(b"\xff\xd8"):
        # Only FracAtlas training negatives have orientation-independent targets.
        # Retain their stored orientation. Trailing copies can link clean duplicates
        # during the audit, but neither copy can be used to train.
        negative = case.source == "frac" and case.part is Part.TRAIN and case.label is Label.OTHER
        end = _jpeg_end(blob, stored=negative)
        grouping_only = end != len(blob)
        if grouping_only and not negative:
            raise PipelineError(Reason.INVALID_JPEG)
        try:
            with Image.open(BytesIO(blob[:end]), formats=["JPEG"]) as jpeg:
                preprocess.check_size(*jpeg.size)
                pixels = _convert(jpeg)
        except PipelineError:
            raise
        except (SyntaxError, ValueError, OSError, Image.DecompressionBombError) as error:
            raise PipelineError(Reason.INVALID_JPEG) from error
    else:
        image, native = preprocess.read_png(blob, allow_conversion=True)
        if native:
            original = blob
            pixels = preprocess.reduce_pixels(np.asarray(image))
        else:
            pixels = _convert(image)
    return from_pixels(case, pixels, original, grouping_only=grouping_only)


def from_pixels(
    case: Case,
    pixels: preprocess.Pixels,
    original: bytes | None = None,
    *,
    grouping_only: bool = False,
) -> Example:
    """Preserve low-contrast cases for subject linkage and evaluation denominators."""
    try:
        preprocess.check_contrast(pixels)
    except PipelineError as error:
        if error.reason != Reason.LOW_CONTRAST:
            raise
        return Example(case, pixels, original, usable=False, grouping_only=grouping_only)
    return Example(case, pixels, original, usable=True, grouping_only=grouping_only)


def examples(root: Path, *, testing: bool, excluded: list[Case] | None = None) -> Iterator[Example]:
    """Preserve archive order while bounding the queue of full-size images."""

    def checked(pair: tuple[Case, bytes]) -> Example | Case:
        try:
            return decode(pair)
        except PipelineError as error:
            case, _ = pair
            if (
                error.reason != Reason.PNG_PROFILE
                or case.source != "nih"
                or case.part is not Part.TRAIN
                or excluded is None
                or testing
            ):
                raise
            return case

    with ThreadPoolExecutor(max_workers=4) as pool:
        for item in pool.map(checked, sources.read(root, testing=testing), buffersize=8):
            if isinstance(item, Example):
                yield item
            else:
                assert excluded is not None
                excluded.append(item)

"""Convert original PNG samples to the fixed quality input, independently of the desktop."""

from io import BytesIO
from struct import iter_unpack, unpack_from
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from contract import CONTRACT, Split, image_rules
from errors import PipelineError, Reason

type Pixels = NDArray[np.uint8]
type FloatImage = NDArray[np.float32]
SIDE = CONTRACT.side
IMAGE_RULES = image_rules()


def _check_dimensions(w: int, h: int) -> None:
    major, minor = CONTRACT.max_aspect
    if (
        min(h, w) < SIDE
        or max(h, w) > IMAGE_RULES.max_side
        or max(h, w) * minor > min(h, w) * major
        or h * w > IMAGE_RULES.max_pixels
    ):
        raise PipelineError(Reason.UNSUPPORTED_DIMENSIONS)


def check_contrast(pixels: Pixels) -> None:
    if pixels.shape != (SIDE, SIDE) or pixels.dtype != np.uint8:
        raise PipelineError(Reason.EXPECTED_GRAYSCALE)
    # Match the integer comparison in Rust, including equality at the limit.
    n = pixels.size
    total = int(pixels.sum())
    squares = int(np.square(pixels, dtype=np.uint32).sum())
    if squares * n - total**2 < (CONTRACT.min_stddev * n) ** 2:
        raise PipelineError(Reason.LOW_CONTRAST)


def reduce_pixels(gray: Pixels) -> Pixels:
    """Disjoint floor-bounded boxes, rounded half up. Mirrored by Rust."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise PipelineError(Reason.EXPECTED_GRAYSCALE)
    h, w = gray.shape
    _check_dimensions(w, h)
    if (h, w) == (SIDE, SIDE):
        return gray
    rows, cols = (np.arange(SIDE + 1) * n // SIDE for n in (h, w))
    sums = np.add.reduceat(gray, rows[:-1], axis=0, dtype=np.uint32)
    sums = np.add.reduceat(sums, cols[:-1], axis=1, dtype=np.uint32)
    areas = np.outer(np.diff(rows), np.diff(cols))
    result: Pixels = ((sums + areas // 2) // areas).astype(np.uint8)
    return result


def _check_orientation(exif: memoryview[int]) -> None:
    """Inspect only the primary TIFF directory before a decoder can merge tags."""
    if len(exif) < 8:
        raise PipelineError(Reason.PNG_PRESENTATION)
    magic = exif[:4].tobytes()
    if magic == b"II*\0":
        order = "<"
    elif magic == b"MM\0*":
        order = ">"
    else:
        raise PipelineError(Reason.PNG_PRESENTATION)
    (offset,) = unpack_from(order + "I", exif, 4)
    if not 8 <= offset <= len(exif) - 2:
        raise PipelineError(Reason.PNG_PRESENTATION)
    (count,) = unpack_from(order + "H", exif, offset)
    start = offset + 2
    end = start + 12 * count
    if end + 4 > len(exif):  # The directory ends with a next-IFD offset.
        raise PipelineError(Reason.PNG_PRESENTATION)
    seen = False
    for tag, kind, size, value in iter_unpack(order + "HHIH2x", exif[start:end]):
        if tag == 0x0112:  # Orientation must be one SHORT with value 1.
            if seen or (kind, size, value) != (3, 1, 1):
                raise PipelineError(Reason.PNG_PRESENTATION)
            seen = True


def _check_png_presentation(blob: bytes) -> None:
    """Inspect metadata before Pillow merges duplicates or converts density to DPI."""
    offset = 8
    seen_idat = density = exif = False
    while offset + 12 <= len(blob):
        length, kind = unpack_from(">I4s", blob, offset)
        start = offset + 8
        offset = start + length + 4  # Include the CRC, checked by Pillow up to IEND.
        if offset > len(blob):
            raise PipelineError(Reason.PNG_LENGTH)
        if kind == b"IEND":
            if length or blob[start:offset] != bytes.fromhex("ae426082"):
                raise PipelineError(Reason.PNG_LENGTH)
            if offset != len(blob):
                raise PipelineError(Reason.TRAILING_PNG_DATA)
            return
        if kind == b"IDAT":
            seen_idat = True
        elif kind in (b"acTL", b"fcTL", b"fdAT"):
            raise PipelineError(Reason.UNSUPPORTED_PNG)
        elif kind == b"tRNS":
            raise PipelineError(Reason.PNG_PRESENTATION)
        elif kind == b"pHYs":
            if seen_idat or density or length != 9:
                raise PipelineError(Reason.PNG_PRESENTATION)
            x, y, unit = unpack_from(">IIB", blob, start)
            if unit > 1:
                raise PipelineError(Reason.PNG_PRESENTATION)
            if x != y or not x:
                raise PipelineError(Reason.NON_SQUARE_PIXELS)
            density = True
        elif kind == b"eXIf":
            if seen_idat or exif:
                raise PipelineError(Reason.PNG_PRESENTATION)
            _check_orientation(memoryview(blob)[start : start + length])
            exif = True
        elif kind in (b"iTXt", b"tEXt", b"zTXt"):
            # Pillow can use these as alternative orientation sources. The
            # keyword is uncompressed and at most 79 bytes in every text chunk.
            keyword = blob[start : start + min(length, 80)].partition(b"\0")[0]
            if keyword in IMAGE_RULES.unsupported_png_profiles:
                raise PipelineError(Reason.PNG_PRESENTATION)
    raise PipelineError(Reason.PNG_LENGTH)


def decode(blob: bytes, split: Split | Literal["generated"]) -> Pixels:
    if len(blob) > IMAGE_RULES.max_bytes:
        raise PipelineError(Reason.PNG_LENGTH)
    # The desktop gives Part 10 precedence even if the preamble looks like a PNG.
    if not blob.startswith(b"\x89PNG\r\n\x1a\n") or blob[128:132] == b"DICM":
        raise PipelineError(Reason.EXPECTED_PNG)
    _check_png_presentation(blob)
    try:
        with Image.open(BytesIO(blob), formats=["PNG"]) as header:
            _check_dimensions(*header.size)
            header.verify()
        with Image.open(BytesIO(blob), formats=["PNG"]) as image:
            image.load()
            pixels = np.asarray(image)
            if blob[24:26] == bytes((8, 0)) and image.mode == "L":
                return reduce_pixels(pixels)
            # One training record has identical channels and opaque alpha.
            if (
                split == "train"
                and blob[24:26] == bytes((8, 6))
                and image.mode == "RGBA"
                and np.all(pixels[:, :, 3] == 255)
                and np.all(pixels[:, :, :3] == pixels[:, :, :1])
            ):
                return reduce_pixels(pixels[:, :, 0])
            raise PipelineError(Reason.PNG_ENCODING)
    except PipelineError:
        raise
    except (SyntaxError, ValueError, OSError, Image.DecompressionBombError) as error:
        raise PipelineError(Reason.INVALID_PNG) from error


def normalize(pixels: Pixels) -> FloatImage:
    check_contrast(pixels)
    return np.divide(pixels, 255, dtype=np.float32)

"""Compare exact inputs, graph measurements and decisions through private pipes."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import Struct
from subprocess import DEVNULL, PIPE, Popen
from typing import IO

import numpy as np
import torch
from PIL import Image

import data
import metrics
from contract import CONTRACT
from errors import PipelineError
from network import Quality

PROBE = Path(__file__).resolve().parents[1] / "target/release/examples/check_quality"
RESPONSE = Struct("<32s6f2b")


@dataclass(frozen=True, slots=True)
class Pipe:
    stdin: IO[bytes]
    stdout: IO[bytes]


def handshake(pipe: Pipe) -> None:
    """An old probe may pass the fixtures while using different eligibility rules."""
    pipe.stdin.write(b"SQA1")
    pipe.stdin.flush()
    expected = Struct("<32sQI").pack(CONTRACT.source_sha256, data.MAX_FILE, data.MAX_PIXELS)
    if pipe.stdout.read(len(expected)) != expected:
        raise PipelineError("Rebuild check_quality with the current contract and viewer limits")


def compare(
    pipe: Pipe, blob: bytes, image: data.FloatImage, expected: data.FloatImage
) -> tuple[data.FloatImage, float]:
    pipe.stdin.write(len(blob).to_bytes(4, "little") + blob)
    pipe.stdin.flush()
    response = pipe.stdout.read(RESPONSE.size)
    if len(response) != RESPONSE.size:
        raise PipelineError("Incomplete Rust response")
    digest, *fields = RESPONSE.unpack(response)
    if digest != sha256(image.astype("<f4").tobytes()).digest():
        raise PipelineError("Rust preprocessing mismatch")
    actual = np.array(fields[:-2], np.float32)
    decisions = np.array(fields[-2:], np.int8)
    if expected.shape != actual.shape:
        raise PipelineError("Invalid comparison shape")
    error = float(np.max(np.abs(actual - expected)))
    if (
        not error <= CONTRACT.verification.absolute_tolerance
        or not np.array_equal(metrics.signals(expected[None])[0], decisions)
        or not np.array_equal(metrics.signals(actual[None])[0], decisions)
    ):
        raise PipelineError("Export parity failed")
    return actual, error


@contextmanager
def connect(root: Path) -> Iterator[Pipe]:
    with Popen(
        [PROBE, "compare"],
        stdin=PIPE,
        stdout=PIPE,
        stderr=DEVNULL,
        env={**os.environ, "STRATA_QUALITY_MODEL": str(root / CONTRACT.filename)},
    ) as process:
        try:
            if process.stdin is None or process.stdout is None:
                raise PipelineError("Missing Rust pipes")
            pipe = Pipe(process.stdin, process.stdout)
            handshake(pipe)
            yield pipe
            process.stdin.write(bytes(4))
            process.stdin.close()
            if process.wait() != 0:
                raise PipelineError("Rust probe failed")
        finally:
            if process.poll() is None:
                process.kill()


def pattern(width: int, height: int) -> data.Pixels:
    y, x = np.ogrid[:height, :width]
    result: data.Pixels = ((x // 11 + y // 7 + (x * y) % 29) % 256).astype(np.uint8)
    return result


SIZES = (
    (512, 512),
    (684, 513),
    (513, 684),
    (732, 549),
    (768, 1024),
    (1024, 768),
    (1251, 1426),
    (1952, 2215),
    (2571, 2811),
    (2680, 2460),
    (3155, 3100),
    (4096, 4096),
)


def patterns(w: int, h: int, rng: np.random.Generator) -> Iterator[data.Pixels]:
    y, x = np.ogrid[:h, :w]
    yield (x * 135 // w + y * 119 // h).astype(np.uint8)
    yield np.broadcast_to(np.where(y >= h // 2, 136, 120), (h, w)).astype(np.uint8)
    yield np.where((x - w // 2) ** 2 + (y - h // 2) ** 2 < min(w, h) ** 2 / 9, 255, 25).astype(
        np.uint8
    )
    yield rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    yield (np.sin(34 * x / w + np.sin(28 * y / h)) * 90 + 115).astype(np.uint8)
    yield (np.abs((x * 3 // 23 - y * 7 // 17) % 11) * 24).astype(np.uint8)


def generated(stress: bool) -> Iterator[data.Pixels]:
    if stress:
        rng = np.random.default_rng(2401)
        for w, h in SIZES:
            yield from patterns(w, h, rng)
    else:
        for width, height in [(512, 512), (1023, 979), (2788, 2446), (4096, 4096)]:
            yield pattern(width, height)


def check(net: Quality, pipe: Pipe, *, stress: bool = False) -> dict[str, float]:
    errors = []
    accepted = 0
    for pixels in generated(stress):
        out = BytesIO()
        Image.fromarray(pixels).save(out, format="PNG", compress_level=1 if stress else 6)
        blob = out.getvalue()
        image = data.normalize(data.decode(blob, "generated"))
        expected = net(torch.from_numpy(image)[None, None])[0].numpy()
        actual, error = compare(pipe, blob, image, expected)
        errors.append(error)
        accepted += int((metrics.signals(actual[None]) >= 0).any())
    result = {"max_abs_error": max(errors)}
    if stress:
        result.update(patterns=len(errors), non_radiographs_with_measurements=accepted)
    else:
        result["fixtures"] = len(errors)
    return result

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
from typing import IO, TYPE_CHECKING

import numpy as np
import torch
from PIL import Image

import measurements
import preprocess
from contract import CONTRACT, INPUT_SHAPE, OUTPUT_SHAPE, TASKS
from errors import PipelineError, Reason
from network import Quality

if TYPE_CHECKING:
    from view.contract import ViewContract

PROBE = Path(__file__).resolve().parents[1] / "target/release/examples/check_quality"
RESPONSE = Struct(f"<32s{OUTPUT_SHAPE[1]}f{len(TASKS)}b")


@dataclass(frozen=True, slots=True)
class Pipe:
    stdin: IO[bytes]
    stdout: IO[bytes]

    def send(self, blob: bytes) -> None:
        # A zero length ends the session. The reader rejects frames over the file limit.
        if not 0 < len(blob) <= preprocess.IMAGE_RULES.max_bytes:
            raise PipelineError(Reason.FILE_LENGTH)
        self.stdin.write(len(blob).to_bytes(4, "little"))
        self.stdin.write(blob)
        self.stdin.flush()


def handshake(pipe: Pipe, view: ViewContract | None = None) -> None:
    """An old probe may pass the fixtures while using different eligibility rules."""
    pipe.stdin.write(b"SQA3" if view is None else view.profile.protocol)
    pipe.stdin.flush()
    expected = CONTRACT.export.source_sha256 + preprocess.IMAGE_RULES.source_sha256
    if view is not None:
        expected += view.export.source_sha256
    if pipe.stdout.read(len(expected)) != expected:
        raise PipelineError(Reason.STALE_PROBE)


def compare(
    pipe: Pipe, blob: bytes, image: preprocess.FloatImage, expected: measurements.Values
) -> tuple[measurements.Values, float]:
    if (
        image.shape != INPUT_SHAPE[2:]
        or image.dtype != np.float32
        or expected.shape != OUTPUT_SHAPE[1:]
    ):
        raise PipelineError(Reason.COMPARISON_SHAPE)
    expected_decisions = measurements.signals(expected[None])[0]
    pipe.send(blob)
    response = pipe.stdout.read(RESPONSE.size)
    if len(response) != RESPONSE.size:
        raise PipelineError(Reason.SHORT_RESPONSE)
    digest, *fields = RESPONSE.unpack(response)
    if digest != sha256(image.astype("<f4", copy=False).tobytes()).digest():
        raise PipelineError(Reason.PREPROCESSING_MISMATCH)
    actual = np.array(fields[: -len(TASKS)], np.float32)
    decisions = np.array(fields[-len(TASKS) :], np.int8)
    error = float(np.max(np.abs(actual - expected)))
    if (
        not error <= CONTRACT.verification.absolute_tolerance
        or not np.array_equal(expected_decisions, decisions)
        or not np.array_equal(measurements.signals(actual[None])[0], decisions)
    ):
        raise PipelineError(Reason.PARITY_MISMATCH)
    return actual, error


@contextmanager
def connect(root: Path, view: ViewContract | None = None) -> Iterator[Pipe]:
    var, name = (
        ("STRATA_QUALITY_MODEL", CONTRACT.export.filename)
        if view is None
        else ("STRATA_VIEW_MODEL", view.export.filename)
    )
    with Popen(
        [PROBE, "compare"],
        stdin=PIPE,
        stdout=PIPE,
        stderr=DEVNULL,
        env={**os.environ, var: str(root / name)},
    ) as process:
        try:
            if process.stdin is None or process.stdout is None:
                raise PipelineError(Reason.MISSING_PIPES)
            pipe = Pipe(process.stdin, process.stdout)
            handshake(pipe, view)
            yield pipe
            process.stdin.write(bytes(4))
            process.stdin.close()
            if process.wait() != 0:
                raise PipelineError(Reason.PROBE_FAILED)
        finally:
            if process.poll() is None:
                process.kill()


def pattern(width: int, height: int) -> preprocess.Pixels:
    y, x = np.ogrid[:height, :width]
    result: preprocess.Pixels = ((x // 11 + y // 7 + (x * y) % 29) % 256).astype(np.uint8)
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


def patterns(w: int, h: int, rng: np.random.Generator) -> Iterator[preprocess.Pixels]:
    y, x = np.ogrid[:h, :w]
    yield (x * 135 // w + y * 119 // h).astype(np.uint8)
    yield np.broadcast_to(np.where(y >= h // 2, 136, 120), (h, w)).astype(np.uint8)
    yield np.where((x - w // 2) ** 2 + (y - h // 2) ** 2 < min(w, h) ** 2 / 9, 255, 25).astype(
        np.uint8
    )
    yield rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    yield (np.sin(34 * x / w + np.sin(28 * y / h)) * 90 + 115).astype(np.uint8)
    yield (np.abs((x * 3 // 23 - y * 7 // 17) % 11) * 24).astype(np.uint8)


def generated(*, stress: bool) -> Iterator[preprocess.Pixels]:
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
    for pixels in generated(stress=stress):
        out = BytesIO()
        Image.fromarray(pixels).save(out, format="PNG", compress_level=1 if stress else 6)
        blob = out.getvalue()
        image = preprocess.normalize(preprocess.decode(blob, "generated"))
        expected = net.measure_one(torch.from_numpy(image)[None, None])
        actual, error = compare(pipe, blob, image, expected)
        errors.append(error)
        accepted += int((measurements.signals(actual[None]) >= 0).any())
    result = {"max_abs_error": max(errors)}
    if stress:
        result.update(patterns=len(errors), non_radiographs_with_measurements=accepted)
    else:
        result["fixtures"] = len(errors)
    return result

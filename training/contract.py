"""The reviewed graph, input geometry and decision rules shared with Rust."""

import json
import math
import re
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, get_args

from errors import PipelineError, Reason

Task = Literal["inspiration", "rotation"]
DeviceChoice = Literal["auto", "mps", "cuda", "cpu"]
Partition = Literal["train", "validation", "test"]
Split = Literal[Partition, "excluded"]
TASKS: tuple[Task, ...] = get_args(Task)
SPEC = Path(__file__).with_name("quality-v1.json")
IMAGE_RULES_FILE = "../core/image-rules.json"


@dataclass(frozen=True, slots=True)
class ImageRules:
    source_sha256: bytes
    max_bytes: int
    max_side: int
    max_pixels: int
    unsupported_png_profiles: frozenset[bytes]


@dataclass(frozen=True, slots=True)
class Verification:
    absolute_tolerance: float
    validation_sha256: str
    published_records_sha256: str


@dataclass(frozen=True, slots=True)
class Export:
    source_sha256: bytes
    filename: str
    sha256: str
    max_model_bytes: int


@dataclass(frozen=True, slots=True)
class Contract:
    export: Export
    side: int
    max_aspect: tuple[int, int]
    min_stddev: int
    lung_mean: tuple[float, float]
    rib_energy: tuple[float, float]
    clavicle_span: tuple[float, float]
    rotation_cutoff: float
    verification: Verification


def json_object(blob: bytes, reason: Reason) -> dict[str, object]:
    """Reject ambiguous records, including duplicate fields in nested objects."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError
        return result

    def finite(text: str) -> float:
        value = float(text)
        if not math.isfinite(value):
            raise ValueError
        return value

    try:
        obj: object = json.loads(
            blob, object_pairs_hook=unique, parse_float=finite, parse_constant=finite
        )
    except (ValueError, RecursionError) as error:
        raise PipelineError(reason) from error
    if not isinstance(obj, dict):
        raise PipelineError(reason)
    return obj


def checked_digest(value: object, reason: Reason = Reason.INVALID_CONTRACT) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise PipelineError(reason)
    return value


def _positive(value: object, maximum: int) -> int:
    if type(value) is not int or not 0 < value <= maximum:
        raise PipelineError(Reason.INVALID_CONTRACT)
    return value


def image_rules() -> ImageRules:
    """Load the decoder rules only for commands that process images."""
    source = (SPEC.parent / IMAGE_RULES_FILE).read_bytes()
    fields = json_object(source, Reason.INVALID_CONTRACT)
    profiles = fields.pop("unsupported_png_profiles", None)
    if (
        not isinstance(profiles, list)
        or not profiles
        or any(not isinstance(key, str) or not re.fullmatch("[ -~]{1,79}", key) for key in profiles)
        or len(profiles) != len(set(profiles))
    ):
        raise PipelineError(Reason.INVALID_CONTRACT)
    rules = ImageRules(
        source_sha256=sha256(source).digest(),
        max_bytes=_positive(fields.pop("max_bytes", None), 2**32 - 1),
        max_side=_positive(fields.pop("max_side", None), 2**32 - 1),
        max_pixels=_positive(fields.pop("max_pixels", None), 2**32 - 1),
        unsupported_png_profiles=frozenset(key.encode("ascii") for key in profiles),
    )
    if fields:
        raise PipelineError(Reason.INVALID_CONTRACT)
    return rules


def _fraction(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 < value <= 1:
        raise PipelineError(Reason.INVALID_CONTRACT)
    return float(value)


def fp32(value: float) -> float:
    # Installation uses only the standard library. Decisions use FP32 in both runtimes.
    return float(struct.unpack("f", struct.pack("f", value))[0])


def _bounds(value: object) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise PipelineError(Reason.INVALID_CONTRACT)
    lo, hi = map(_fraction, value)
    if not 0 < fp32(lo) < fp32(hi):
        raise PipelineError(Reason.INVALID_CONTRACT)
    return lo, hi


def read_spec(path: Path) -> tuple[Export, dict[str, object]]:
    """Parse the common export identity using only the standard library."""
    source = path.read_bytes()
    fields = json_object(source, Reason.INVALID_CONTRACT)
    filename = fields.pop("filename", None)
    if not isinstance(filename, str) or filename != path.with_suffix(".onnx").name:
        raise PipelineError(Reason.INVALID_CONTRACT)
    return Export(
        source_sha256=sha256(source).digest(),
        filename=filename,
        sha256=checked_digest(fields.pop("sha256", None)),
        max_model_bytes=_positive(fields.pop("max_model_bytes", None), 64 * 1024**2),
    ), fields


def load() -> Contract:
    export, fields = read_spec(SPEC)
    aspect = fields.pop("max_aspect", None)
    rules = fields.pop("verification", None)
    if not isinstance(aspect, list) or len(aspect) != 2 or not isinstance(rules, dict):
        raise PipelineError(Reason.INVALID_CONTRACT)
    major, minor = (_positive(x, 2**32 - 1) for x in aspect)
    side = _positive(fields.pop("side", None), 4096)
    cutoff = _fraction(fields.pop("rotation_cutoff", None))
    tolerance = _fraction(rules.pop("absolute_tolerance", None))
    if major < minor or side % 64 or not 0 < fp32(cutoff) < 1 or tolerance >= 1:
        raise PipelineError(Reason.INVALID_CONTRACT)
    contract = Contract(
        export=export,
        side=side,
        max_aspect=(major, minor),
        min_stddev=_positive(fields.pop("min_stddev", None), 127),
        lung_mean=_bounds(fields.pop("lung_mean", None)),
        rib_energy=_bounds(fields.pop("rib_energy", None)),
        clavicle_span=_bounds(fields.pop("clavicle_span", None)),
        rotation_cutoff=cutoff,
        verification=Verification(
            absolute_tolerance=tolerance,
            validation_sha256=checked_digest(rules.pop("validation_sha256", None)),
            published_records_sha256=checked_digest(rules.pop("published_records_sha256", None)),
        ),
    )
    if fields or rules:
        raise PipelineError(Reason.INVALID_CONTRACT)
    return contract


CONTRACT = load()
INPUT_SHAPE = (1, 1, CONTRACT.side, CONTRACT.side)
OUTPUT_SHAPE = (1, 6)

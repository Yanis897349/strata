"""The reviewed graph, input geometry and decision rules shared with Rust."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, get_args

from errors import PipelineError

Task = Literal["inspiration", "rotation"]
TASKS: tuple[Task, ...] = get_args(Task)
SPEC = Path(__file__).with_name("quality-v1.json")


@dataclass(frozen=True, slots=True)
class Verification:
    absolute_tolerance: float
    validation_sha256: str
    published_records_sha256: str


@dataclass(frozen=True, slots=True)
class Contract:
    source_sha256: bytes
    filename: str
    sha256: str
    max_model_bytes: int
    side: int
    max_aspect: tuple[int, int]
    min_stddev: int
    lung_mean: tuple[float, float]
    rib_energy: tuple[float, float]
    clavicle_span: tuple[float, float]
    rotation_cutoff: float
    verification: Verification


def load() -> Contract:
    source = SPEC.read_bytes()
    fields = json.loads(source)
    rules = Verification(**fields.pop("verification"))
    for name in ("max_aspect", "lung_mean", "rib_energy", "clavicle_span"):
        fields[name] = tuple(fields[name])
    c = Contract(**fields, source_sha256=sha256(source).digest(), verification=rules)
    if (
        not re.fullmatch(r"[\w-]+\.onnx", c.filename)
        or not all(
            re.fullmatch("[0-9a-f]{64}", digest)
            for digest in (c.sha256, rules.validation_sha256, rules.published_records_sha256)
        )
        or not 0 < c.max_model_bytes <= 64 * 1024**2
        or not 0 < c.min_stddev < 128
        or not 0 < c.side <= 4096
        or c.side % 64
        or not c.max_aspect[0] >= c.max_aspect[1] > 0
        or not all(0 < lo < hi <= 1 for lo, hi in (c.lung_mean, c.rib_energy, c.clavicle_span))
        or not 0 < c.rotation_cutoff < 1
        or not 0 < rules.absolute_tolerance < 1
    ):
        raise PipelineError("Invalid quality release contract")
    return c


CONTRACT = load()

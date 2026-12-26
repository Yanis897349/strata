"""Reviewed export and decisions shared with Rust. The installer needs only stdlib."""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from contract import Export, checked_digest, fp32, read_spec
from errors import PipelineError, Reason

SPEC = Path(__file__).parents[1] / "view-v1.json"
SIDES = (64, 128)
HEADS = ("chest", "frontal", "pa")
OUTPUT_SHAPE = (1, len(HEADS))


class Decision(IntEnum):
    UNCERTAIN = -1
    PA = 0
    AP = 1
    LATERAL = 2
    OTHER = 3


@dataclass(frozen=True, slots=True)
class Thresholds:
    chest: float
    other: float
    frontal: float
    lateral: float
    pa: float
    ap: float

    def __post_init__(self) -> None:
        for low, high in (
            (self.other, self.chest),
            (self.lateral, self.frontal),
            (self.ap, self.pa),
        ):
            if (
                type(low) is not float
                or type(high) is not float
                or not 0 < low < high < 1
                or not 0 < fp32(low) < 0.5 < fp32(high) < 1
            ):
                raise PipelineError(Reason.INVALID_CONTRACT)


@dataclass(frozen=True, slots=True)
class ViewContract:
    export: Export
    thresholds: Thresholds
    validation_sha256: str
    published_audit_sha256: str
    published_records_sha256: str
    reproduction_sha256: str


def load() -> ViewContract:
    export, fields = read_spec(SPEC)
    raw = fields.pop("thresholds", None)
    if (
        export.max_model_bytes != 2 << 20
        or not isinstance(raw, dict)
        or raw.keys() != Thresholds.__annotations__.keys()
    ):
        raise PipelineError(Reason.INVALID_CONTRACT)
    pin = ViewContract(
        export=export,
        thresholds=Thresholds(**raw),
        validation_sha256=checked_digest(fields.pop("validation_sha256", None)),
        published_audit_sha256=checked_digest(fields.pop("published_audit_sha256", None)),
        published_records_sha256=checked_digest(fields.pop("published_records_sha256", None)),
        reproduction_sha256=checked_digest(fields.pop("reproduction_sha256", None)),
    )
    if fields:
        raise PipelineError(Reason.INVALID_CONTRACT)
    return pin

"""Build one ordered development stream and validate domains before dropping source keys."""

from collections.abc import Iterator
from pathlib import Path

from torch import Tensor

from errors import PipelineError, Reason
from view import cohort, raster
from view.sources import Case, Label, Part
from view2 import bedside, outpatient

CODE = ("view2/__init__.py", "view2/bedside.py", "view2/outpatient.py", "view2/development.py")


def examples(root: Path, excluded: list[Case]) -> Iterator[raster.Example]:
    # The fitted objective splits APs by position. Validate the source of
    # every row while it is available, before the cache retains labels alone.
    reserved = set()
    for example in cohort.baseline(root, excluded):
        case = example.case
        if case.source == "aachen":
            if case.part is not Part.TEST or case.label is not Label.AP:
                raise PipelineError(Reason.INVALID_COHORT)
            reserved.add(case.subject)
        if (
            case.part is not Part.TEST
            and case.label in (Label.PA, Label.AP)
            and case.source != "nih"
        ):
            raise PipelineError(Reason.INVALID_COHORT)
        yield example
    for example in outpatient.examples(root):
        case = example.case
        if case.source != "shenzhen" or case.label is not Label.PA or case.part is not Part.TRAIN:
            raise PipelineError(Reason.INVALID_COHORT)
        yield example
    for example in bedside.examples(root, reserved):
        case = example.case
        if case.source != "aachen" or case.label is not Label.AP or case.part is Part.TEST:
            raise PipelineError(Reason.INVALID_COHORT)
        yield example


INPUTS = cohort.Inputs(
    (*cohort.BASE.archives, outpatient.ARCHIVE, *bedside.ARCHIVES),
    (*cohort.BASE.code, *CODE),
    examples,
)


def bedside_count(audit: cohort.Audit, part: Part, labels: Tensor) -> int:
    """Recover the AP boundary from the same audit used to verify the fields."""
    if part is not Part.SELECT and part is not Part.CALIBRATE:
        raise PipelineError(Reason.INVALID_PARTITIONS)
    n = audit["counts"].get(f"aachen/{part.name}/AP/included", 0)
    nih = audit["counts"].get(f"nih/{part.name}/AP/included", 0)
    if (
        not 0 < n < len(labels)
        or not (labels[-n:] == Label.AP).all()
        or not 0 < nih == int((labels[:-n] == Label.AP).sum())
    ):
        raise PipelineError(Reason.INVALID_COHORT)
    return n


type Sample = tuple[Tensor, Tensor, int]


def load(root: Path, part: Part, audit: cohort.Audit) -> Sample:
    fields, labels = cohort.development(root, part, audit=audit)
    return fields, labels, bedside_count(audit, part, labels)

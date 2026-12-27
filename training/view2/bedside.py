"""TAIX-Ray bedside AP development cases. Preserve the original external test shard."""

from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from acquire import Resumable
from errors import PipelineError, Reason
from view import raster
from view.sources import TAIX_RELEASE, Case, Label, Part, bucket, taix

_SHARDS = (
    (1009677343, "d8cdc4fe760d0fff808ee7d1a70f1415ef9f42fee12141453f26ba93abc8d35f"),
    (1020211763, "c9f679654f37cb641f4f62146f26ae01f0455da43c4b5f2d76f5f500d92f723f"),
    (1017205295, "e215c3c80c08b9029cfb9c4a28265a7d8ccc4908561bd125ddf4547a7cfa6751"),
    (1000548659, "04b66cdad47b8f3fb0a2b133b7854f4c4989229558310d0f9d56c89d78ea3687"),
    (1005472256, "7ffba7574fcca5985c127a882f6af450a1cfea74d97c012a42017f1c907732a0"),
    (1011545148, "003f4bf0a48063a78aa6baf35b1dacaa09d267677b57123b941358735618025f"),
)
ARCHIVES = tuple(
    Resumable(f"taix-{i}.parquet", f"{TAIX_RELEASE}/train-{i:05d}-of-00037.parquet", size, digest)
    for i, (size, digest) in enumerate(_SHARDS)
)


def records(root: Path) -> Iterator[tuple[Case, bytes]]:
    for source in ARCHIVES:
        with source.open(root) as stream:
            for key, blob in taix(stream, split="train"):
                rank = bucket("aachen", key)
                part = Part.CALIBRATE if rank == 0 else Part.SELECT if rank == 1 else Part.TRAIN
                yield Case("aachen", key, Label.AP, part), blob


def examples(root: Path, reserved: set[str]) -> Iterator[raster.Example]:
    # Scan every shard before capping. Some patients span two files. Choose
    # by hash, independent of chronology, while retaining all validation exams.
    if not reserved:
        raise PipelineError(Reason.INCOMPLETE_AUDIT)
    selected: dict[str, tuple[bytes, int]] = {}
    for i, (case, blob) in enumerate(records(root)):
        if case.subject in reserved:
            raise PipelineError(Reason.TEST_SUBJECT_OVERLAP)
        if case.part == Part.TRAIN:
            key = sha256(blob).digest(), i
            selected[case.subject] = min(key, selected.get(case.subject, key))
    for i, (case, blob) in enumerate(records(root)):
        if case.part != Part.TRAIN or selected[case.subject][1] == i:
            yield raster.decode((case, blob))

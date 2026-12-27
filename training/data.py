"""Read only the pinned public data archives. Never extract paths or print records."""

import csv
from collections import Counter
from collections.abc import Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path, PurePosixPath
from typing import TypedDict, cast, get_args
from zipfile import ZipFile

import numpy as np
import tifffile
from numpy.typing import NDArray

import preprocess
from acquire import Archive
from contract import CONTRACT, Partition, Split, Task
from errors import PipelineError, Reason

PARTITIONS: tuple[Partition, ...] = get_args(Partition)
THUMB_SIDE = 64


class Counts(TypedDict):
    images: int
    subjects: int
    positive: int
    clusters: int


type Summary = dict[Partition, Counts]


def split_name(name: str) -> Split:
    if name not in get_args(Split):
        raise PipelineError(Reason.UNKNOWN_PARTITION)
    return cast(Split, name)


@dataclass(frozen=True)
class Release:
    """The original Zenodo record identity is part of the quality v1 run signature."""

    record: int
    name: str
    size: int
    sha256: str

    def archive(self) -> Archive:
        url = f"https://zenodo.org/api/records/{self.record}/files/{self.name}/content"
        return Archive(self.name, url, self.size, self.sha256)


RELEASES: dict[Task, Release] = {
    "rotation": Release(
        24873182,
        "Dataset.zip",
        74012546,
        "23fcf48291bae50f38ead9a82e3742a7f5939dfd046297ed422dba1e35d0af69",
    ),
    "inspiration": Release(
        24286276,
        "Data.zip",
        790021356,
        "c9878ed7188020a5a8bcd67f085ef752e8bd63222a6864abfb3c25f2b89305ff",
    ),
}


@dataclass(repr=False)
class Sample:
    task: Task
    member: str
    patient: str
    split: Split
    positive: bool | None
    sex: str
    landmarks: tuple[float, ...] = ()
    cluster: int = -1


def records(archive: ZipFile, name: str) -> list[dict[str, str]]:
    with archive.open(name) as stream:
        return list(csv.DictReader(TextIOWrapper(stream, encoding="utf-8-sig")))


def inspiration(archive: ZipFile) -> Iterator[Sample]:
    for row in records(archive, "Data/metadata.csv"):
        positive = {"inadequate": True, "adequate": False}[row["label"]]
        folder = "not full" if positive else "full"
        member = f"Data/{row['set']}/{folder}/image/{row['image']}"
        yield Sample(
            "inspiration", member, row["subject_id"], split_name(row["set"]), positive, row["sex"]
        )


def rotation(archive: ZipFile) -> Iterator[Sample]:
    for row in records(archive, "Dataset/data.csv"):
        member = "Dataset/images/" + row["Image"]
        if row["split"] == "excluded":
            # These are additional images of test participants. Use them for
            # duplicate detection only, never as examples or references.
            yield Sample("rotation", member, row["patient"], "excluded", None, "")
            continue
        coords = tuple(float(row[k]) for k in ("X1", "X2", "X3"))
        right, left, center = coords
        a, b = abs(right - center), abs(left - center)
        if not all(0 <= x < CONTRACT.side for x in coords) or not (a + b > 0):
            raise PipelineError(Reason.INVALID_LANDMARKS)
        positive = abs(a - b) / (a + b) >= CONTRACT.rotation_cutoff
        label = {"Normal": False, "Left rotate": True, "Right rotate": True}[row["GT_label"]]
        if label != positive or not abs(float(row["GT_Alpha"]) - (a - b) / (a + b)) < 1e-6:
            raise PipelineError(Reason.ROTATION_MISMATCH)
        yield Sample(
            "rotation",
            member,
            row["patient"],
            split_name(row["split"]),
            positive,
            row["Sex"],
            coords,
        )


def partition(samples: list[Sample]) -> list[Sample]:
    """The original validation subjects take precedence over training, never test."""
    seen = set()
    test = {s.patient for s in samples if s.split == "test"}
    validation = {s.patient for s in samples if s.split == "validation"}
    groups: dict[str, Split] = {}
    for s in samples:
        if not s.patient.strip() or s.member in seen or s.split not in get_args(Split):
            raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
        seen.add(s.member)
        if s.split == "excluded":
            if s.patient not in test:
                raise PipelineError(Reason.UNEXPECTED_EXCLUSION)
            continue
        if s.split == "train" and s.patient in validation:
            s.split = "validation"
        if groups.setdefault(s.patient, s.split) != s.split:
            raise PipelineError(Reason.TEST_SUBJECT_OVERLAP)
    return samples


def index(archive: ZipFile, task: Task) -> list[Sample]:
    rows = list(rotation(archive) if task == "rotation" else inspiration(archive))
    if len(rows) != {"rotation": 648, "inspiration": 223}[task] or sum(
        s.split == "excluded" for s in rows
    ) != (25 if task == "rotation" else 0):
        raise PipelineError(Reason.COHORT_SIZE)
    return partition(rows)


def masks(archive: ZipFile, sample: Sample) -> NDArray[np.bool_]:
    path = PurePosixPath(sample.member)
    maps = []
    for kind in ("lung", "rib"):
        name = path.parents[1] / "mask" / kind / f"{kind}_{path.stem}.tiff"
        mask = tifffile.imread(BytesIO(archive.read(str(name))))
        if mask.shape != (CONTRACT.side, CONTRACT.side, 3) or not np.all((mask == 0) | (mask == 1)):
            raise PipelineError(Reason.INVALID_MASK)
        # Background is not consistently the complement of the two sides.
        union = mask[:, :, 1:].any(axis=2)
        if not union.any():
            raise PipelineError(Reason.EMPTY_FOREGROUND)
        maps.append(union)
    return np.stack(maps)


def counts(rows: list[Sample]) -> Counts:
    return {
        "images": len(rows),
        "subjects": len({s.patient for s in rows}),
        "positive": sum(s.positive is True for s in rows),
        "clusters": len({s.cluster for s in rows}),
    }


def similar_pairs(
    thumbs: NDArray[np.float32 | np.float64], *, allow_flat: bool = False, prefix: int | None = None
) -> Iterator[tuple[int, int]]:
    """Enumerate the upper triangle, optionally restricting the first index to new rows."""
    if thumbs.ndim != 2 or not thumbs.size or thumbs.dtype not in (np.float32, np.float64):
        raise PipelineError(Reason.INVALID_FINGERPRINT)
    if prefix is None:
        prefix = len(thumbs)
    if type(prefix) is not int or not 0 < prefix <= len(thumbs):
        raise PipelineError(Reason.INVALID_FINGERPRINT)
    vectors = thumbs.astype(np.float64)
    vectors -= vectors.mean(1, keepdims=True)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (not allow_flat and (norm == 0).any()):
        raise PipelineError(Reason.INVALID_FINGERPRINT)
    # A flat image is screened out before inference. It still counts in the
    # test denominator and can link to another image by subject or exact hash.
    vectors /= np.where(norm > 0, norm, 1)
    block = 2048
    for i in range(0, prefix, block):
        left = vectors[i : min(i + block, prefix)]
        for j in range(i, len(vectors), block):
            hits = left @ vectors[j : j + block].T > 0.99
            for x, y in np.argwhere(np.triu(hits, 1) if i == j else hits):
                yield i + int(x), j + int(y)


def connected(
    subjects: Sequence[Hashable],
    identities: Sequence[Hashable],
    matches: Iterable[Sequence[int]] = (),
) -> list[int]:
    """Link rows transitively by either key and by any additional image matches."""
    if len(subjects) != len(identities):
        raise PipelineError(Reason.INCOMPLETE_AUDIT)
    parents = list(range(len(subjects)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for keys in (subjects, identities):
        first: dict[Hashable, int] = {}
        for i, key in enumerate(keys):
            parents[find(i)] = find(first.setdefault(key, i))
    for i, j in matches:
        if not (0 <= i < len(parents) and 0 <= j < len(parents)):
            raise PipelineError(Reason.INCOMPLETE_AUDIT)
        parents[find(i)] = find(j)
    return [find(i) for i in range(len(subjects))]


def isolate(
    samples: list[Sample], hashes: Sequence[Hashable], matches: Sequence[Sequence[int]]
) -> list[Sample]:
    """Union patients within a release and matching images across both releases."""
    groups = connected([(s.task, s.patient) for s in samples], hashes, matches)
    priority = {"train": 0, "validation": 1, "test": 2, "excluded": 2}
    highest: dict[int, int] = {}
    for i, s in enumerate(samples):
        s.cluster = groups[i]
        highest[s.cluster] = max(highest.get(s.cluster, 0), priority[s.split])
    frequency = Counter((s.task, digest) for s, digest in zip(samples, hashes, strict=True))
    # Keep each official test denominator. Discard lower-priority development
    # subjects and repeated rasters within a task, even if labels agree.
    rows = [
        s
        for s, digest in zip(samples, hashes, strict=True)
        if s.split == "test"
        or (
            s.split != "excluded"
            and highest[s.cluster] == priority[s.split]
            and frequency[s.task, digest] == 1
        )
    ]
    partitions: dict[int, Split] = {}
    for s in rows:
        if s.positive is None or partitions.setdefault(s.cluster, s.split) != s.split:
            raise PipelineError(Reason.INVALID_PARTITIONS)
    return rows


@dataclass(frozen=True, slots=True, repr=False)
class Audit:
    cohorts: dict[Task, list[Sample]]
    cross_matches: int
    train_test_pairs: int
    excluded_pairs: int
    profile_exclusions: int = 0


def originals(root: Path) -> Iterator[tuple[Sample, bytes]]:
    for task, release in RELEASES.items():
        with release.archive().open_zip(root) as archive:
            for sample in index(archive, task):
                yield sample, archive.read(sample.member)


def audit(root: Path) -> Audit:
    """Exclude the rejected STRAIGHT training subject from both development pipelines."""
    rejected: str | None = None
    samples: list[Sample] = []
    thumb: list[NDArray[np.float64]] = []
    hashes: list[bytes] = []
    for sample, blob in originals(root):
        try:
            image = preprocess.decode(blob, sample.split)
        except PipelineError as error:
            # Only the one known training profile may be omitted. A different
            # presentation failure or any failed validation/test image stops the audit.
            if (
                error.reason is not Reason.PNG_PROFILE
                or (sample.task, sample.split) != ("rotation", "train")
                or rejected is not None
            ):
                raise
            rejected = sample.patient
            continue
        preprocess.check_contrast(image)
        samples.append(sample)
        hashes.append(sha256(image.tobytes()).digest())
        block = CONTRACT.side // THUMB_SIDE
        thumb.append(image.reshape(THUMB_SIDE, block, THUMB_SIDE, block).mean((1, 3)).ravel())
    if not samples:
        raise PipelineError(Reason.EMPTY_PARTITION)
    matches = list(similar_pairs(np.stack(thumb)))
    cross = [
        (samples[i].split, samples[j].split)
        for i, j in matches
        if samples[i].task != samples[j].task
    ]
    rows = isolate(samples, hashes, matches)
    # Keep the other accepted rasters in the overlap search. Exclude only
    # after computing the full transitive closure. Never shrink a test split.
    excluded = {
        row.cluster for row in samples if row.task == "rotation" and row.patient == rejected
    }
    if any(row.cluster in excluded and row.split != "train" for row in rows):
        raise PipelineError(Reason.INVALID_PARTITIONS)
    kept = [row for row in rows if row.cluster not in excluded]
    return Audit(
        profile_exclusions=int(rejected is not None) + len(rows) - len(kept),
        cohorts={task: [s for s in kept if s.task == task] for task in RELEASES},
        cross_matches=len(cross),
        train_test_pairs=sum(set(pair) == {"train", "test"} for pair in cross),
        excluded_pairs=sum("excluded" in pair for pair in cross),
    )


def summary(rows: list[Sample]) -> Summary:
    return {name: counts([s for s in rows if s.split == name]) for name in PARTITIONS}

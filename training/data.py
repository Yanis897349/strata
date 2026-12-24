"""Read only the pinned public data archives. Never extract paths or print records."""

import csv
from collections import Counter
from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import TypedDict, cast, get_args
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import tifffile
from numpy.typing import NDArray

import preprocess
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
    record: int
    name: str
    size: int
    sha256: str

    def check(self, path: Path) -> None:
        if path.is_symlink() or not path.is_file() or path.stat().st_size != self.size:
            raise PipelineError(Reason.ARCHIVE_LENGTH)
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise PipelineError(Reason.ARCHIVE_DIGEST)

    def fetch(self, root: Path) -> None:
        path = root / self.name
        if path.exists(follow_symlinks=False):
            self.check(path)
            return
        url = f"https://zenodo.org/api/records/{self.record}/files/{self.name}/content"
        with (
            urlopen(url, timeout=120) as response,
            NamedTemporaryFile(dir=root, suffix=".zip.part", delete_on_close=False) as output,
        ):
            while chunk := response.read(1 << 20):
                if output.tell() + len(chunk) > self.size:
                    raise PipelineError(Reason.EXCESS_DOWNLOAD)
                output.write(chunk)
            output.close()
            part = Path(output.name)
            self.check(part)
            path.hardlink_to(part)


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


def index(root: Path, task: Task) -> list[Sample]:
    release = RELEASES[task]
    path = root / release.name
    release.check(path)
    with ZipFile(path) as archive:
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


def similar_pairs(thumb: NDArray[np.float64]) -> list[list[int]]:
    """Group highly correlated 64-square rasters across both acquisition sets."""
    x = thumb.astype(np.float64)
    x -= x.mean(1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(norm > 0):
        raise PipelineError(Reason.INVALID_FINGERPRINT)
    x /= norm
    return [[int(i), int(j)] for i, j in np.argwhere(np.triu(x @ x.T > 0.99, k=1))]


def isolate(
    samples: list[Sample], hashes: Sequence[Hashable], matches: Sequence[Sequence[int]]
) -> list[Sample]:
    """Union patients within a release and matching images across both releases."""
    if len(samples) != len(hashes):
        raise PipelineError(Reason.INCOMPLETE_AUDIT)
    parents = list(range(len(samples)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for keys in ([(s.task, s.patient) for s in samples], hashes):
        first: dict[Hashable, int] = {}
        for i, key in enumerate(keys):
            parents[find(i)] = find(first.setdefault(key, i))
    for i, j in matches:
        parents[find(i)] = find(j)

    priority = {"train": 0, "validation": 1, "test": 2, "excluded": 2}
    highest: dict[int, int] = {}
    for i, s in enumerate(samples):
        s.cluster = find(i)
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


def audit(root: Path) -> Audit:
    samples: list[Sample] = []
    thumb: list[NDArray[np.float64]] = []
    hashes: list[bytes] = []
    for task, release in RELEASES.items():
        cohort = index(root, task)
        samples.extend(cohort)
        with ZipFile(root / release.name) as archive:
            for s in cohort:
                image = preprocess.decode(archive.read(s.member), s.split)
                preprocess.check_contrast(image)
                hashes.append(sha256(image.tobytes()).digest())
                block = CONTRACT.side // THUMB_SIDE
                thumb.append(
                    image.reshape(THUMB_SIDE, block, THUMB_SIDE, block).mean((1, 3)).ravel()
                )
    matches = similar_pairs(np.stack(thumb))
    cross = [
        (samples[i].split, samples[j].split)
        for i, j in matches
        if samples[i].task != samples[j].task
    ]
    rows = isolate(samples, hashes, matches)
    return Audit(
        cohorts={task: [s for s in rows if s.task == task] for task in RELEASES},
        cross_matches=len(cross),
        train_test_pairs=sum(set(pair) == {"train", "test"} for pair in cross),
        excluded_pairs=sum("excluded" in pair for pair in cross),
    )


def summary(rows: list[Sample]) -> Summary:
    return {name: counts([s for s in rows if s.split == name]) for name in PARTITIONS}

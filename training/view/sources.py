"""Read pinned public releases in place. No names or images cross the CLI boundary."""

import importlib
import tarfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum, auto
from hashlib import sha256
from io import BufferedReader
from pathlib import Path, PurePosixPath
from typing import Literal

import data
import preprocess
from acquire import Archive, Resumable, Series
from errors import PipelineError, Reason
from view.contract import Decision

TAIX_RELEASE = (
    "https://huggingface.co/datasets/TLAIM/TAIX-Ray/resolve/"
    "7f43720e2c7ab6400608880c0cb8b950ac0e5afb/data"
)
TAIX_TEST = Archive(
    "aachen.parquet",
    f"{TAIX_RELEASE}/test-00000-of-00012.parquet",
    961586248,
    "7516475a646cd32b55a1297b073f7ace0a35e9ffc91c23d0d8f6b496f54dc912",
)

TOMSK = (
    Series(
        "18241127.zip",
        "https://zenodo.org/api/records/18241127",
        228630422,
        "aa3aba4dc44237d3bba304d5edae8642bf1d9b61b2ee4ee16a353adb80e4fd72",
    ),
    Series(
        "18241472.zip",
        "https://zenodo.org/api/records/18241472",
        210390157,
        "fa27d7424e1444192bb54c3ade3e50ac0a1373461db026c2a4e6e271c2bff597",
    ),
    Series(
        "18241541.zip",
        "https://zenodo.org/api/records/18241541",
        231964170,
        "0609ddbe49688efcb52c8f669941ae4cb978baf6f608d4486f824061daa4b47f",
    ),
    Series(
        "18241637.zip",
        "https://zenodo.org/api/records/18241637",
        223338500,
        "88f84214592cd41d1f662da56223e41ae07144d89392d4bf59a19cca5154c726",
    ),
)

NIH = Resumable(
    "nih.zip",
    "https://api.kaggle.com/v1/datasets/download/nih-chest-xrays/data?datasetVersionNumber=3",
    45096150231,
    "5e9ee832f1c790373df187c6f754f64fed619e489b0b4938262b14d01314383e",
)
OPENI = Resumable(
    "openi.tgz",
    "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz",
    1360814128,
    "baf3abfe19ba5d58efe69002aed1e71aa2e6d5efb3238db9adcac210ad44bdf2",
)
FRONTAL = Archive(
    "frontal.csv",
    "https://data.lhncbc.nlm.nih.gov/public/chest-xray/frontal_final.csv",
    69713,
    "1c28b124fe344f500bc53c9b6e01de035de589f7dce745cdd28897b9c8b30c62",
)
LATERAL = Archive(
    "lateral.csv",
    "https://data.lhncbc.nlm.nih.gov/public/chest-xray/lateral_final.csv",
    66541,
    "8b8a686280fda5a545ce776a697023d539deacb532db56c779e6c4171e1c9659",
)
FRAC = Archive(
    "frac.zip",
    "https://ndownloader.figshare.com/files/65518038",
    338436460,
    "b67ec2d290a022b3dcf47f78e9a37f7edcc80592c0571f439355bf00bd9f0e23",
)
GRAZ = Archive(
    "graz.zip",
    "https://ndownloader.figshare.com/files/34268828",
    4046496654,
    "3fe5565a84f780119b28bd6294e73c6fedb1d9ad952f41975847eda25458a7c8",
)
ANATOMY = Archive(
    "anatomy.zip",
    "https://data.mendeley.com/public-files/datasets/dpzwsncw97/files/"
    "b628800a-ee3e-440b-894f-efeb3a26ab48/file_downloaded",
    241965795,
    "637600817a0f7f5aa410ac0cc378d4ec6e26b370d3af1be447eb6c9bc8fa82c7",
)

ARCHIVES = (NIH, OPENI, FRONTAL, LATERAL, FRAC, GRAZ, ANATOMY, TAIX_TEST, *TOMSK)


class Label(IntEnum):
    # Exact matches compare these four references with the terminal decision.
    PA = Decision.PA.value
    AP = Decision.AP.value
    LATERAL = Decision.LATERAL.value
    OTHER = Decision.OTHER.value
    FRONTAL = auto()  # No PA/AP reference.
    CHEST = auto()  # No projection reference.


class Part(IntEnum):
    TRAIN = 0
    SELECT = auto()
    CALIBRATE = auto()
    TEST = auto()


@dataclass(frozen=True, slots=True, repr=False)
class Case:
    source: str
    subject: str
    label: Label
    part: Part
    sex: str = "unknown"
    age_band: str = "unknown"

    def __post_init__(self) -> None:
        # IntEnums from unrelated domains and booleans can compare equal.
        if (
            not isinstance(self.label, Label)
            or not isinstance(self.part, Part)
            or not isinstance(self.source, str)
            or not self.source.strip()
            or not isinstance(self.subject, str)
            or not self.subject.strip()
            or self.sex not in ("male", "female", "unknown")
            or self.age_band not in ("adult", "under_18", "unknown")
        ):
            raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)

    @property
    def group(self) -> tuple[str, str]:
        # The two PA collections have a shared, pre-audited group namespace.
        return ("quality" if self.source in data.RELEASES else self.source, self.subject)


type Files = Iterator[tuple[Case, bytes]]


def bucket(source: str, subject: str) -> int:
    if not subject.strip():
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    key = f"view-v1/{source}/{subject}".encode()
    return int.from_bytes(sha256(key).digest()[:8]) % 10


def age_band(value: str) -> str:
    """Stratify reported ages for auditing. Never feed demographics to a classifier."""
    if not value.isdecimal() or len(value) > 3 or int(value) > 110:
        return "unknown"
    return "adult" if int(value) >= 18 else "under_18"


def _manifest(text: str) -> set[str]:
    rows = text.splitlines()
    names = set(rows)
    if not names or len(names) != len(rows) or any(not name.strip() for name in names):
        raise PipelineError(Reason.INVALID_COHORT)
    return names


def nih(root: Path, *, testing: bool) -> Files:
    with NIH.open_zip(root) as z:
        train = _manifest(z.read("train_val_list.txt").decode())
        test = _manifest(z.read("test_list.txt").decode())
        images = [k for k in z.namelist() if k.endswith(".png")]
        files = {PurePosixPath(k).name: k for k in images}
        rows = data.records(z, "Data_Entry_2017.csv")
        if (
            len(files) != len(images)
            or train & test
            or train | test != files.keys()
            or {row["Image Index"] for row in rows} != files.keys()
            or len(rows) != len(files)
        ):
            raise PipelineError(Reason.INVALID_COHORT)
        assigned: dict[str, Part] = {}
        selected: dict[tuple[str, Label], str] = {}
        cases: dict[str, Case] = {}
        for row in rows:
            name, subject = row["Image Index"], row["Patient ID"]
            rank = bucket("nih", subject)
            part = (
                Part.TEST
                if name in test
                else (Part.CALIBRATE if rank == 0 else Part.SELECT if rank == 1 else Part.TRAIN)
            )
            if assigned.setdefault(subject, part) != part:
                raise PipelineError(Reason.TEST_SUBJECT_OVERLAP)
            if testing and part != Part.TEST:
                continue
            label = {"PA": Label.PA, "AP": Label.AP}.get(row["View Position"])
            if label is None:
                raise PipelineError(Reason.INVALID_COHORT)
            sex = {"M": "male", "F": "female"}.get(row["Patient Gender"], "unknown")
            # Cap repeated training examinations without selecting by disease or chronology.
            if part == Part.TRAIN:
                previous = selected.get((subject, label))
                if previous is not None:
                    if sha256(previous.encode()).digest() < sha256(name.encode()).digest():
                        continue
                    del cases[previous]
                selected[subject, label] = name
            cases[name] = Case("nih", subject, label, part, sex, age_band(row["Patient Age"]))
        for name, case in cases.items():
            yield case, z.read(files[name])


def linked_studies(keys: set[str]) -> dict[str, str]:
    # Neither field is a verified patient identifier. Keep all images sharing
    # a study or an IM token together, even across ambiguous annotations.
    names = sorted(keys)
    studies, tokens = [], []
    for name in names:
        study, _, image = name.partition("_IM-")
        token = image.partition("-")[0]
        if not study or not token:
            raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
        studies.append(study)
        tokens.append(token)
    groups = data.connected(studies, tokens)
    return {name: studies[g] for name, g in zip(names, groups, strict=True)}


def indiana(root: Path, *, testing: bool) -> Files:
    with FRONTAL.open(root) as front, LATERAL.open(root) as side:
        frontal = _manifest(front.read().decode("utf-8"))
        lateral = _manifest(side.read().decode("utf-8"))
    # Include unannotated archive members and list-only entries as bridges.
    # Reading the manifest before extracting images keeps memory bounded.
    images: dict[str, tarfile.TarInfo] = {}
    with OPENI.open(root) as stream, tarfile.open(fileobj=stream, mode="r:gz") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith(".png"):
                continue
            key = PurePosixPath(entry.name).stem.removeprefix("CXR")
            if key in images or not 0 < entry.size <= preprocess.IMAGE_RULES.max_bytes:
                raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
            images[key] = entry
        groups = linked_studies(frontal | lateral | {k for k in images if "_IM-" in k})
        for key, entry in images.items():
            if (key in frontal) == (key in lateral):
                continue
            subject = groups[key]
            rank = bucket("indiana", subject)
            part = (
                (Part.TEST, Part.TEST, Part.SELECT, Part.CALIBRATE)[rank]
                if rank < 4
                else Part.TRAIN
            )
            if testing and part != Part.TEST:
                continue
            label = Label.FRONTAL if key in frontal else Label.LATERAL
            member = tar.extractfile(entry)
            if member is None:
                raise PipelineError(Reason.INVALID_FILE)
            with member:
                yield Case("indiana", subject, label, part), member.read()


def negatives(root: Path) -> Files:
    # No patient IDs. Use this source for training only, leaving the supplied
    # fracture task's validation/test lists out. Skip ambiguous image names
    # and incomplete streams. The raster audit handles trailing duplicates.
    with FRAC.open_zip(root) as z:
        (manifest,) = (k for k in z.namelist() if k.endswith("/dataset.csv"))
        ids = {row["image_id"] for row in data.records(z, manifest)}
        for split in ("valid", "test"):
            (reserved,) = (k for k in z.namelist() if k.endswith(f"/{split}.csv"))
            ids.difference_update(row["image_id"] for row in data.records(z, reserved))
        frequency = Counter(PurePosixPath(name).name for name in z.namelist())
        for name in z.namelist():
            key = PurePosixPath(name).name
            if key in ids:
                ids.remove(key)
                blob = z.read(name)
                if frequency[key] == 1 and blob.endswith(b"\xff\xd9"):
                    yield Case("frac", key, Label.OTHER, Part.TRAIN), blob
        if ids:
            raise PipelineError(Reason.INVALID_COHORT)
    # One image per wrist patient in a disjoint source for selection/calibration.
    with GRAZ.open_zip(root) as z:
        seen = set()
        for name in sorted(z.namelist()):
            if not name.endswith(".png"):
                continue
            subject = PurePosixPath(name).stem.split("_")[0]
            if subject in seen:
                continue
            seen.add(subject)
            part = Part.SELECT if bucket("graz", subject) < 5 else Part.CALIBRATE
            yield Case("graz", subject, Label.OTHER, part), z.read(name)


def quality_transfer(root: Path) -> Files:
    # Quality development images are transfer tests here. The same audit
    # removes all links to the quality test subjects before we select them.
    for task, samples in data.audit(root).cohorts.items():
        with data.RELEASES[task].archive().open_zip(root) as z:
            for sample in samples:
                if sample.split in ("train", "validation"):
                    yield (
                        Case(task, str(sample.cluster), Label.PA, Part.TEST),
                        z.read(sample.member),
                    )


def taix(stream: BufferedReader, *, split: Literal["train", "test"]) -> Iterator[tuple[str, bytes]]:
    """Read only the patient group, split and image. Check the provider partition on both sides."""
    parquet = importlib.import_module("pyarrow.parquet")
    with parquet.ParquetFile(stream) as table:
        for batch in table.iter_batches(batch_size=32, columns=["PatientID", "Image", "Split"]):
            for row in batch.to_pylist():
                if row.get("Split") != split:
                    raise PipelineError(Reason.INVALID_PARTITIONS)
                key, image = row.get("PatientID"), row.get("Image")
                blob = image.get("bytes") if isinstance(image, dict) else None
                if (
                    not isinstance(key, str)
                    or not key.strip()
                    or not isinstance(blob, bytes)
                    or not blob
                ):
                    raise PipelineError(Reason.INVALID_COHORT)
                yield key, blob


def external(root: Path) -> Files:
    with ANATOMY.open_zip(root) as z:
        for name in z.namelist():
            if not name.lower().endswith(".jpg"):
                continue
            region = PurePosixPath(name).parent.name.lower()
            if region not in {"chest", "teeth", "hand", "leg", "head", "neck", "pelvis"}:
                raise PipelineError(Reason.INVALID_COHORT)
            label = Label.CHEST if region == "chest" else Label.OTHER
            yield Case("anatomy", name, label, Part.TEST), z.read(name)
    with TAIX_TEST.open(root) as stream:
        for key, image in taix(stream, split="test"):
            yield Case("aachen", key, Label.AP, Part.TEST), image
    for series in TOMSK:
        with series.open_zip(root) as z:
            for member in z.namelist():
                pair, projection = PurePosixPath(member).stem.lower().rsplit("_", 1)
                label = {"pa": Label.PA, "lat": Label.LATERAL}[projection]
                subject = f"{series.name}/{pair}"
                yield Case("tomsk", subject, label, Part.TEST), z.read(member)
    yield from quality_transfer(root)


def read(root: Path, *, testing: bool) -> Files:
    yield from nih(root, testing=testing)
    yield from indiana(root, testing=testing)
    if not testing:
        yield from negatives(root)
    yield from external(root)

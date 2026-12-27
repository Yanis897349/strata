"""Seal an independent test stream, including its subject links, without predicting."""

from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

import artifact
import data
import fit
import preprocess
from contract import checked_digest
from errors import PipelineError, Reason
from view import cohort, raster
from view.sources import Case, Part
from view2 import development, dicom, releases, shanghai, study

SOURCES = (
    "view2/external.py",
    "view2/study.py",
    "view2/comparison.py",
    "view2/testing.py",
    "view2/dicom.py",
    "view2/releases.py",
    "view2/shanghai.py",
    "view2/requirements.txt",
)


def fetch(root: Path) -> str:
    directory = artifact.private_directory(root / "external")
    releases.fetch(directory)
    for archive in (shanghai.TABLE, shanghai.IMAGES):
        archive.fetch(directory)
    return "Verified external archives and DICOM bundles."


type Example = raster.Example | shanghai.Oversize


def identity(example: Example) -> bytes:
    if isinstance(example, shanghai.Oversize):
        case = example.case
        header = artifact.json_bytes([case.source, case.subject, case.label, case.part, "oversize"])
        return sha256(header + sha256(example.blob).digest()).digest()
    return cohort.identity(example)


def examples(root: Path) -> Iterator[Example]:
    fit.check_versions(Path(__file__).with_name("requirements.txt"))
    directory = artifact.private_directory(root / "external")
    for source in releases.BUNDLES:
        yield from dicom.examples(directory, source)
    yield from shanghai.examples(directory)


class Fingerprint(NamedTuple):
    digest: bytes
    thumbnail: preprocess.FloatImage | None


def fingerprints(fields: torch.Tensor) -> Iterator[Fingerprint]:
    means = F.avg_pool2d(fields, cohort.SIDE // 16).flatten(1).numpy()
    for field, thumb in zip(fields.numpy(), means, strict=True):
        yield Fingerprint(sha256(field.tobytes()).digest(), thumb)


def fingerprint(example: Example) -> Fingerprint:
    if isinstance(example, shanghai.Oversize):
        # No thumbnail or decoded field exists for an ineligible image.
        return Fingerprint(sha256(example.blob).digest(), None)
    image = np.divide(example.pixels, 255, dtype=np.float32)
    return next(fingerprints(cohort.pool(torch.from_numpy(image)[None, None])))


def prior(root: Path, audit: cohort.Audit) -> Iterator[Fingerprint]:
    """Check against every retained development field and the original v1 test cases."""
    for part in (Part.TRAIN, Part.SELECT, Part.CALIBRATE):
        x, _ = cohort.development(root, part, audit=audit)
        yield from fingerprints(x)
        del x
    groups, expected = cohort.test_index(root, audit=audit)
    stream, count = sha256(), 0
    for example in raster.examples(root, testing=True):
        stream.update(cohort.identity(example))
        count += 1
        yield fingerprint(example)
    if count != len(groups) or stream.hexdigest() != expected:
        raise PipelineError(Reason.INVALID_COHORT)


def isolate(
    rows: list[Case], fresh: list[Fingerprint], previous: list[Fingerprint]
) -> tuple[list[int], int]:
    if (
        not rows
        or not previous
        or len(rows) != len(fresh)
        or any(r.part != Part.TEST for r in rows)
    ):
        raise PipelineError(Reason.INVALID_PARTITIONS)
    hashes = [f.digest for f in fresh]
    if not set(hashes).isdisjoint(f.digest for f in previous):
        raise PipelineError(Reason.TEST_SUBJECT_OVERLAP)
    visible = [i for i, item in enumerate(fresh) if item.thumbnail is not None]
    if not visible or any(f.thumbnail is None for f in previous):
        raise PipelineError(Reason.INVALID_FINGERPRINT)
    matrix = np.stack([f.thumbnail for f in fresh + previous if f.thumbnail is not None])
    links = []
    # Prior/prior pairs were already checked in the development audit.
    for i, j in data.similar_pairs(matrix, allow_flat=True, prefix=len(visible)):
        if j >= len(visible):
            raise PipelineError(Reason.TEST_SUBJECT_OVERLAP)
        links.append((visible[i], visible[j]))
    return data.connected([r.group for r in rows], hashes, links), len(links)


def settings(development_audit: bytes) -> dict[str, object]:
    return {
        "development": sha256(development_audit).hexdigest(),
        "code": fit.provenance(SOURCES),
        "environment": fit.environment(),
    }


def audit(root: Path) -> dict[str, object]:
    destination = root / study.AUDIT
    if destination.exists(follow_symlinks=False):
        raise FileExistsError
    raw = cohort.audit_bytes(root)
    evidence = cohort.checked_audit(raw, inputs=development.INPUTS)
    config = settings(raw)
    torch.set_num_threads(1)
    counts: Counter[str] = Counter()
    stream = sha256()
    rows, fresh = [], []
    for example in examples(root):
        case = example.case
        if isinstance(example, raster.Example) and example.grouping_only:
            raise PipelineError(Reason.INVALID_COHORT)
        rows.append(case)
        stream.update(identity(example))
        fresh.append(fingerprint(example))
        if isinstance(example, shanghai.Oversize):
            counts[f"{case.source}/{case.label.name}/oversize"] += 1
            continue
        kind = "native" if example.original is not None else "conversion"
        counts[f"{case.source}/{case.label.name}/{kind}"] += 1
        if not example.usable:
            counts["low_contrast"] += 1
    previous = list(prior(root, evidence))
    groups, links = isolate(rows, fresh, previous)
    buffer = BytesIO()
    np.save(buffer, np.array(groups, dtype=np.int64), allow_pickle=False)
    index = buffer.getvalue()
    summary = {
        "counts": dict(sorted(counts.items())),
        "images": len(groups),
        "groups": len(set(groups)),
        "correlated_pairs": links,
        "prior_images_checked": len(previous),
    }
    if settings(cohort.audit_bytes(root)) != config:
        raise PipelineError(Reason.SOURCES_CHANGED)
    record = artifact.json_bytes(
        summary
        | {
            "settings": config,
            "test_digest": stream.hexdigest(),
            "index": sha256(index).hexdigest(),
        }
    )
    artifact.publish_pair(root / study.INDEX, index, destination, record)
    return summary | {"audit_sha256": sha256(record).hexdigest()}


def checked(root: Path, protocol: study.Study) -> tuple[NDArray[np.int64], str]:
    """Only a reviewed, still-open comparison can authorize inference."""
    if protocol.report_sha256 is not None:
        raise PipelineError(Reason.ARCHIVED_EVALUATION)
    record, index = protocol.inputs(root)
    if record.get("settings") != settings(cohort.audit_bytes(root)):
        raise PipelineError(Reason.SOURCES_CHANGED)
    if type(record.get("images")) is not int or type(record.get("groups")) is not int:
        raise PipelineError(Reason.INVALID_GROUPS)
    groups = np.load(BytesIO(index), allow_pickle=False)
    if (
        not isinstance(groups, np.ndarray)
        or groups.dtype != np.int64
        or groups.shape != (record.get("images"),)
        or not len(groups)
        or (groups < 0).any()
        or (groups >= len(groups)).any()
        or len(np.unique(groups)) != record.get("groups")
    ):
        raise PipelineError(Reason.INVALID_GROUPS)
    return groups, checked_digest(record.get("test_digest"), Reason.INVALID_COHORT)

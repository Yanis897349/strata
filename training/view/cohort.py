"""Isolate subjects and look-alike images before augmentation or model selection."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BufferedReader
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

import artifact
import data
import fit
import preprocess
from acquire import Archive
from contract import checked_digest, json_object
from errors import PipelineError, Reason
from view import raster, sources
from view.sources import Case, Label, Part

POOL = 4
SIDE = preprocess.SIDE // POOL
CACHE = "view-cohort"
SOURCES = (
    *fit.SOURCES,
    "view/__init__.py",
    "view/contract.py",
    "view/sources.py",
    "view/raster.py",
    "view/cohort.py",
    "view/requirements.txt",
)


def pool(image: Tensor) -> Tensor:
    return F.avg_pool2d(image, POOL)


def group(
    rows: list[Case], digests: list[bytes], pairs: Iterable[tuple[int, int]]
) -> tuple[list[int], list[bool]]:
    """Keep test denominators. Remove lower-priority linked development cases."""
    if not rows:
        raise PipelineError(Reason.INCOMPLETE_AUDIT)
    groups = data.connected([r.group for r in rows], digests, pairs)
    priority: dict[int, Part] = {}
    for group_id, case in zip(groups, rows, strict=True):
        priority[group_id] = max(priority.get(group_id, Part.TRAIN), case.part)
    repeats = Counter(digests)
    keep = [
        case.part == Part.TEST or (priority[g] == case.part and repeats[digest] == 1)
        for g, case, digest in zip(groups, rows, digests, strict=True)
    ]
    return groups, keep


def checksum(path: Path) -> str:
    with artifact.open_file(path) as f:
        return file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True, slots=True)
class Inputs:
    """The exact releases, reader and code that define an audit and its cache."""

    archives: tuple[Archive, ...]
    code: tuple[str, ...]
    examples: Callable[[Path, list[Case]], Iterator[raster.Example]]


def baseline(root: Path, excluded: list[Case]) -> Iterator[raster.Example]:
    return raster.examples(root, testing=False, excluded=excluded)


BASE = Inputs(sources.ARCHIVES, SOURCES, baseline)


def settings(inputs: Inputs) -> dict[str, object]:
    fit.check_versions(Path(__file__).with_name("requirements.txt"))
    return {
        "code": fit.provenance(inputs.code),
        "environment": fit.environment(),
        "archives": {a.name: a.sha256 for a in inputs.archives},
        "quality_archives": fit.releases(),
    }


def identity(example: raster.Example) -> bytes:
    c = example.case
    header = artifact.json_bytes(
        [c.source, c.subject, c.label, c.part, c.sex, c.age_band, example.original is None]
    )
    return sha256(header + example.pixels.tobytes()).digest()


class Audit(TypedDict):
    settings: dict[str, object]
    counts: dict[str, int]
    removed: int
    test_digest: str
    files: dict[str, str]


def prepare(
    root: Path,
    *,
    progress: Callable[[int], None] | None = None,
    inputs: Inputs = BASE,
) -> Audit:
    """Cache only development fields. Re-read test images after freezing."""
    destination = root / CACHE
    if destination.exists(follow_symlinks=False):
        raise FileExistsError
    config = settings(inputs)
    torch.set_num_threads(1)
    rows: list[Case] = []
    hashes: list[bytes] = []
    thumbnails: list[preprocess.FloatImage] = []
    indices: list[int] = []
    usable = []
    grouping_only: set[int] = set()
    counts: Counter[str] = Counter()
    excluded: list[Case] = []
    test_digest = sha256()
    with TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder)
        out = tmp / CACHE
        out.mkdir(mode=0o700)
        with (tmp / "fields").open("wb") as stream:
            for example in inputs.examples(root, excluded):
                case = example.case
                if case.part == Part.TEST:
                    test_digest.update(identity(example))
                key = f"{case.source}/{case.part.name}/{case.label.name}"
                counts[key + ("/native" if example.original is not None else "/proxy")] += 1
                if not example.usable:
                    counts[key + "/low_contrast"] += 1
                if example.grouping_only:
                    grouping_only.add(len(rows))
                usable.append(example.usable)
                rows.append(case)
                hashes.append(sha256(example.pixels.tobytes()).digest())
                image = torch.from_numpy(np.divide(example.pixels, 255, dtype=np.float32))[
                    None, None
                ]
                field = pool(image)
                thumbnails.append(F.avg_pool2d(field, SIDE // 16).flatten().numpy())
                indices.append(stream.tell() // (SIDE * SIDE * 4))
                if case.part != Part.TEST:
                    stream.write(field.numpy().tobytes())
                if progress is not None and len(rows) % 10000 == 0:
                    progress(len(rows))

        def matches() -> Iterator[tuple[int, int]]:
            for i, j in data.similar_pairs(np.stack(thumbnails), allow_flat=True):
                counts["links/correlated"] += 1
                if rows[i].part != rows[j].part:
                    counts["links/across_partitions"] += 1
                if rows[i].source != rows[j].source:
                    counts["links/across_sources"] += 1
                yield i, j

        excluded_subjects = {case.group for case in excluded}
        for case in excluded:
            counts[f"{case.source}/TRAIN/{case.label.name}/rejected_profile"] += 1
        counts["links/exact_repeats"] = len(hashes) - len(set(hashes))
        groups, keep = group(rows, hashes, matches())
        # Each trailing FracAtlas copy must have been excluded with its clean
        # duplicate. Refuse to publish if the pinned collection ever differs.
        clean = {
            hashes[i]
            for i, row in enumerate(rows)
            if row.source == "frac" and i not in grouping_only
        }
        if any(keep[i] or hashes[i] not in clean for i in grouping_only):
            raise PipelineError(Reason.INVALID_COHORT)
        counts["removed/links_or_repeats"] = len(rows) - sum(keep)
        for i, row in enumerate(rows):
            if row.part == Part.TRAIN and row.group in excluded_subjects and keep[i]:
                keep[i] = False
                counts["removed/related_profile"] += 1
            elif row.part != Part.TEST and not usable[i] and keep[i]:
                keep[i] = False
                counts["removed/low_contrast"] += 1
        fields = np.memmap(tmp / "fields", mode="r", dtype=np.float32).reshape(-1, 1, SIDE, SIDE)
        digests = {}
        for part in Part:
            ids = [i for i, r in enumerate(rows) if r.part == part and keep[i]]
            if not ids:
                raise PipelineError(Reason.EMPTY_PARTITION)
            path = out / f"{part.name}.npz"
            if part == Part.TEST:
                np.savez(path, groups=np.array([groups[i] for i in ids], np.int64))
            else:
                np.savez(
                    path,
                    fields=fields[[indices[i] for i in ids]],
                    labels=np.array([rows[i].label for i in ids], np.int64),
                )
            digests[path.name] = checksum(path)
            for i in ids:
                r = rows[i]
                counts[f"{r.source}/{part.name}/{r.label.name}/included"] += 1
            counts[f"{part.name}/groups"] = len({groups[i] for i in ids})
        report: Audit = {
            "settings": config,
            "counts": dict(sorted(counts.items())),
            "removed": len(rows) + len(excluded) - sum(keep),
            "test_digest": test_digest.hexdigest(),
            "files": digests,
        }
        if config != settings(inputs):
            raise PipelineError(Reason.SOURCES_CHANGED)
        artifact.publish(out / "audit.json", artifact.json_bytes(report))
        out.rename(destination)
    return report


def audit_bytes(root: Path) -> bytes:
    cache = root / CACHE
    if cache.is_symlink():
        raise PipelineError(Reason.INVALID_FILE)
    return artifact.read_file(cache / "audit.json")


def checked_audit(blob: bytes, *, published: bool = False, inputs: Inputs = BASE) -> Audit:
    record = json_object(blob, Reason.INVALID_COHORT)
    config = record.get("settings")
    expected = settings(inputs)
    if not isinstance(config, dict):
        raise PipelineError(Reason.INVALID_COHORT)
    if published:
        # Only an exact archived record set can supply historical source hashes.
        expected["code"] = config.get("code")
    if artifact.digest(config) != artifact.digest(expected):
        raise PipelineError(Reason.SOURCES_CHANGED)
    counts, removed, files = record.get("counts"), record.get("removed"), record.get("files")
    if (
        record.keys() != Audit.__required_keys__
        or not isinstance(counts, dict)
        or any(type(n) is not int or n < 0 for n in counts.values())
        or type(removed) is not int
        or removed < 0
        or not isinstance(files, dict)
        or files.keys() != {f"{part.name}.npz" for part in Part}
    ):
        raise PipelineError(Reason.INVALID_COHORT)
    return Audit(
        settings=config,
        counts=counts,
        removed=removed,
        test_digest=checked_digest(record.get("test_digest"), Reason.INVALID_COHORT),
        files={k: checked_digest(v, Reason.INVALID_COHORT) for k, v in files.items()},
    )


def checked_split(root: Path, part: Part, audit: Audit) -> AbstractContextManager[BufferedReader]:
    if not isinstance(part, Part):
        raise PipelineError(Reason.INVALID_PARTITIONS)
    path = root / CACHE / f"{part.name}.npz"
    return artifact.verified_file(path, audit["files"][path.name], mismatch=Reason.INVALID_COHORT)


def size(audit: Audit, part: Part) -> int:
    total = sum(
        n
        for key, n in audit["counts"].items()
        if f"/{part.name}/" in key and key.endswith("/included")
    )
    if not 0 < audit["counts"].get(f"{part.name}/groups", 0) <= total:
        raise PipelineError(Reason.INVALID_COHORT)
    return total


def test_index(root: Path, *, audit: Audit | None = None) -> tuple[NDArray[np.int64], str]:
    if audit is None:
        audit = checked_audit(audit_bytes(root))
    with (
        checked_split(root, Part.TEST, audit) as stream,
        np.load(stream, allow_pickle=False) as fields,
    ):
        if fields.files != ["groups"]:
            raise PipelineError(Reason.INVALID_COHORT)
        groups = fields["groups"]
    if (
        groups.shape != (size(audit, Part.TEST),)
        or groups.dtype != np.int64
        or (groups < 0).any()
        or len(np.unique(groups)) != audit["counts"]["TEST/groups"]
    ):
        raise PipelineError(Reason.INVALID_GROUPS)
    return groups, audit["test_digest"]


def check_fields(fields: Tensor) -> None:
    if (
        fields.ndim != 4
        or fields.shape[1:] != (1, SIDE, SIDE)
        or not len(fields)
        or fields.dtype != torch.float32
        or fields.device.type != "cpu"
    ):
        raise PipelineError(Reason.INVALID_MODEL_INPUT)
    lo, hi = torch.aminmax(fields)
    if not (lo >= 0 and hi <= 1):
        raise PipelineError(Reason.INVALID_MODEL_INPUT)


def check_labels(labels: Tensor) -> None:
    if (
        labels.ndim != 1
        or labels.dtype != torch.int64
        or labels.device.type != "cpu"
        or not len(labels)
        or not (labels.min() >= 0 and labels.max() < len(Label))
    ):
        raise PipelineError(Reason.INVALID_COHORT)


def development(root: Path, part: Part, *, audit: Audit | None = None) -> fit.Tensors:
    if not isinstance(part, Part) or part is Part.TEST:
        raise PipelineError(Reason.NON_DEVELOPMENT_DATA)
    if audit is None:
        audit = checked_audit(audit_bytes(root))
    with checked_split(root, part, audit) as stream, np.load(stream, allow_pickle=False) as fields:
        if fields.files != ["fields", "labels"]:
            raise PipelineError(Reason.INVALID_COHORT)
        x = torch.from_numpy(fields["fields"])
        y = torch.from_numpy(fields["labels"])
    check_fields(x)
    check_labels(y)
    if len(x) != len(y) or len(y) != size(audit, part):
        raise PipelineError(Reason.INVALID_COHORT)
    return x, y

"""Measure each estimator and its controls on validation or frozen test cases."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, NotRequired, TypedDict
from zipfile import ZipFile

import numpy as np
import torch
from numpy.typing import NDArray

import data
import measurements
import metrics
import preprocess
import probe
from contract import CONTRACT, Split, Task
from errors import PipelineError, Reason
from network import OFFSET, Quality, field, mask_target, positions

REPEATS = 10_000
type Control = Literal["spatial", "border"]
type Controls = dict[Control, NDArray[np.float64]]


class Thresholds(TypedDict):
    spatial: float
    border: float
    model: float


@dataclass(frozen=True, slots=True)
class HeldOut:
    pipe: probe.Pipe
    thresholds: Thresholds


class Report(TypedDict):
    split: data.Counts
    failures: int
    spatial: metrics.Estimate
    border: metrics.Estimate
    model: metrics.Estimate
    pytorch_anatomy: NotRequired[metrics.Estimate]
    pytorch: NotRequired[metrics.Estimate]
    max_abs_error: NotRequired[float]
    readers: NotRequired[dict[str, int]]
    by_sex: NotRequired[dict[str, metrics.Estimate]]


def baselines(
    root: Path, task: Task, train: list[data.Sample], images: preprocess.Pixels
) -> Controls:
    with ZipFile(root / data.RELEASES[task].name) as archive:
        inputs = np.stack([preprocess.decode(archive.read(s.member), s.split) for s in train])
    labels = np.array([s.positive for s in train])
    return {
        "spatial": metrics.ridge(inputs, labels, images, border=False),
        "border": metrics.ridge(inputs, labels, images, border=True),
    }


def reader_agreement(
    archive: ZipFile,
    task: Task,
    selected: list[data.Sample],
    labels: metrics.Labels,
    decisions: metrics.Decisions,
) -> dict[str, int]:
    """Secondary agreement only. Keep ties and model abstentions separate."""
    if any(s.split != "test" or s.task != task for s in selected):
        raise PipelineError(Reason.READERS_OUTSIDE_TEST)
    if len(selected) != len(labels):
        raise PipelineError(Reason.UNMATCHED_READERS)
    metrics.check_decisions(labels, decisions)
    if task == "rotation":
        path, key, count = "Dataset/human/visual_raters.csv", "Image", 20
        flag = {"Normal": 0, "Left rotate": 1, "Right rotate": 1}
    else:
        path, key, count = "Data/reader_results.csv", "image", 9
        flag = {"0": 0, "1": 1}
    votes = {}
    for row in data.records(archive, path):
        name = row.pop(key)
        if len(row) != count or name in votes:
            raise PipelineError(Reason.INCOMPLETE_READERS)
        votes[name] = sum(flag[value] for value in row.values())
    keys = [PurePosixPath(s.member).name for s in selected]
    if set(keys) != votes.keys() or len(keys) != len(votes):
        raise PipelineError(Reason.UNMATCHED_READERS)
    yes = np.array([votes[name] for name in keys])
    majority = 2 * yes > count
    resolved = 2 * yes != count
    comparable = resolved & (decisions >= 0)
    return {
        "readers": count,
        "unanimous": int(((yes == 0) | (yes == count)).sum()),
        "tied": int((~resolved).sum()),
        "majority_positive": int(majority.sum()),
        "reference_agrees": int((resolved & (majority == labels)).sum()),
        "decided_with_majority": int(comparable.sum()),
        "model_agrees": int((comparable & (majority == decisions)).sum()),
    }


def localization(
    net: Quality, image: torch.Tensor, archive: ZipFile, sample: data.Sample
) -> dict[str, float]:
    """Audit the reference model's anatomical intermediates against manual annotations."""
    if sample.task == "rotation":
        points = positions(net.rotation(field(image, "rotation")))[0] + OFFSET
        target = torch.tensor(sample.landmarks, device=image.device)
        return {"horizontal_mae_px": float((points - target).abs().mean())}
    predicted = net.inspiration(field(image, "inspiration"))[0].sigmoid()
    target = mask_target(data.masks(archive, sample), device=image.device)
    dice = 2 * (predicted * target).sum((1, 2)) / (predicted + target).sum((1, 2))
    return {"lung_soft_dice": float(dice[0]), "rib_soft_dice": float(dice[1])}


def sex_group(value: str) -> str:
    return {"f": "f", "female": "f", "m": "m", "male": "m"}.get(value.strip().casefold(), "unknown")


def report(
    root: Path,
    task: Task,
    rows: list[data.Sample],
    net: Quality,
    test: HeldOut | None = None,
) -> tuple[Report, Thresholds]:
    split: Split = "test" if test else "validation"
    selected = [s for s in rows if s.split == split]
    train = [s for s in rows if s.split == "train"]
    if any(s.task != task or s.positive is None for s in (*selected, *train)):
        raise PipelineError(Reason.INVALID_COHORT)
    if not selected or not train:
        raise PipelineError(Reason.EMPTY_PARTITION)
    labels = np.array([s.positive for s in selected])
    clusters = np.array([s.cluster for s in selected])
    images, results, reference, errors, anatomy = [], [], [], [], []
    with ZipFile(root / data.RELEASES[task].name) as archive:
        for sample in selected:
            blob = archive.read(sample.member)
            pixels = preprocess.decode(blob, split)
            images.append(pixels)
            image = preprocess.normalize(pixels)
            tensor = torch.from_numpy(image)[None, None]
            output = net.measure_one(tensor)
            if test:
                anatomy.append(localization(net, tensor, archive, sample))
                reference.append(output)
                output, error = probe.compare(test.pipe, blob, image, output)
                errors.append(error)
            results.append(output)
    prediction = measurements.interpret(np.stack(results))[task]
    controls = baselines(root, task, train, np.stack(images))
    if test:
        thresholds = test.thresholds
    else:
        model_cutoff = CONTRACT.rotation_cutoff
        if task == "inspiration":
            valid = prediction.eligible
            model_cutoff = metrics.cutoff(labels[valid], prediction.scores[valid])
            if not 0 < model_cutoff < 1:
                raise PipelineError(Reason.NO_THRESHOLD)
            prediction = prediction._replace(cutoff=model_cutoff)
        thresholds = Thresholds(
            spatial=metrics.cutoff(labels, controls["spatial"]),
            border=metrics.cutoff(labels, controls["border"]),
            model=model_cutoff,
        )
    repeats = REPEATS if test else 0
    decisions = prediction.decisions()
    spatial = (controls["spatial"] >= thresholds["spatial"]).astype(np.int8)
    border = (controls["border"] >= thresholds["border"]).astype(np.int8)
    # A decode, graph or parity failure aborts the run before publication.
    summary = Report(
        split=data.counts(selected),
        failures=len(selected) - len(results),
        spatial=metrics.estimates(labels, controls["spatial"], spatial, clusters, repeats),
        border=metrics.estimates(labels, controls["border"], border, clusters, repeats),
        model=metrics.estimates(labels, prediction.scores, decisions, clusters, repeats, spatial),
    )
    if test:
        reference_prediction = measurements.interpret(np.stack(reference))[task]
        summary["pytorch_anatomy"] = metrics.means(anatomy, clusters, repeats)
        summary["pytorch"] = metrics.estimates(
            labels, reference_prediction.scores, reference_prediction.decisions(), clusters
        )
        summary["max_abs_error"] = max(errors)
        with ZipFile(root / data.RELEASES[task].name) as archive:
            summary["readers"] = reader_agreement(archive, task, selected, labels, decisions)
        summary["by_sex"] = {}
        sex = np.array([sex_group(s.sex) for s in selected])
        for group in sorted(set(sex.tolist())):
            mask = sex == group
            summary["by_sex"][group] = metrics.confusion(labels[mask], decisions[mask])
    return summary, thresholds

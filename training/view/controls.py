"""Force a PA/AP choice on the same labeled frontals to measure shortcut baselines."""

import math
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

import metrics
from errors import PipelineError, Reason
from view import cohort, scoring
from view.contract import HEADS, Decision
from view.sources import Label, Part

type Grids = NDArray[np.float64]


def checked_cutoffs(value: object) -> dict[str, float]:
    if (
        not isinstance(value, dict)
        or value.keys() != {"field", "border", "classifier"}
        or any(type(c) is not float or not math.isfinite(c) for c in value.values())
        or not 0 <= value["classifier"] <= 1
    ):
        raise PipelineError(Reason.INVALID_CONTROL)
    return value


def grid(fields: torch.Tensor) -> Grids:
    cohort.check_fields(fields)
    result: Grids = (
        torch.nn.functional.avg_pool2d(fields, cohort.SIDE // 16).squeeze(1).double().numpy() * 255
    )
    return result


def predictions(
    root: Path, images: Grids, probabilities: scoring.Scores, *, audit: cohort.Audit | None = None
) -> dict[str, metrics.Scores]:
    scoring.check_probabilities(probabilities)
    if images.shape[:1] != probabilities.shape[:1]:
        raise PipelineError(Reason.INVALID_CONTROL)
    x, y = cohort.development(root, Part.TRAIN, audit=audit)
    paired = (y == Label.PA) | (y == Label.AP)
    training = grid(x)[paired.numpy()]
    labels = (y[paired] == Label.PA).numpy()
    if not labels.any() or labels.all():
        raise PipelineError(Reason.INVALID_CONTROL)
    return {
        "field": metrics.ridge_grid(training, labels, images, border=False),
        "border": metrics.ridge_grid(training, labels, images, border=True),
        "classifier": probabilities[:, HEADS.index("pa")],
    }


def calibrate(
    root: Path,
    x: torch.Tensor,
    labels: scoring.Labels,
    probabilities: scoring.Scores,
    *,
    audit: cohort.Audit | None = None,
) -> dict[str, float]:
    scoring.check_labels(labels)
    scoring.check_probabilities(probabilities)
    if x.shape[:1] != labels.shape or probabilities.shape[:1] != labels.shape:
        raise PipelineError(Reason.INVALID_CONTROL)
    paired = (labels == Label.PA) | (labels == Label.AP)
    scores = predictions(root, grid(x)[paired], probabilities[paired], audit=audit)
    target = labels[paired] == Label.PA
    return checked_cutoffs(
        {name: metrics.cutoff(target, values) for name, values in scores.items()}
    )


def auc(positive: metrics.Labels, scores: metrics.Scores) -> float:
    """Concordant pairs and half credit for ties, without an images-squared matrix."""
    metrics.check_scores(positive, scores)
    if not positive.any() or positive.all():
        raise PipelineError(Reason.INVALID_CONTROL)
    _, order = np.unique(scores, return_inverse=True)
    negatives = np.bincount(order, weights=~positive)
    wins = (negatives.cumsum() - negatives / 2)[order[positive]]
    return float(wins.mean() / negatives.sum())


def evaluate(
    root: Path,
    images: Grids,
    labels: scoring.Labels,
    probabilities: scoring.Scores,
    cutoffs: dict[str, float],
) -> dict[str, object]:
    scoring.check_labels(labels)
    checked_cutoffs(cutoffs)
    positive = labels == Label.PA
    if (
        not np.isin(labels, [Label.PA, Label.AP]).all()
        or not positive.any()
        or positive.all()
        or labels.shape != images.shape[:1]
    ):
        raise PipelineError(Reason.INVALID_CONTROL)
    results: dict[str, object] = {}
    for name, scores in predictions(root, images, probabilities).items():
        pa = scores >= cutoffs[name]
        chosen = np.where(pa, Decision.PA, Decision.AP).astype(np.int8)
        results[name] = {
            "threshold": cutoffs[name],
            "counts": scoring.counts(labels, chosen),
            "balanced_accuracy": float((pa[positive].mean() + (~pa[~positive]).mean()) / 2),
            "auc": auc(positive, scores),
        }
    return results

"""Image-level estimates with paired resampling of whole participant clusters."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from contract import CONTRACT, INPUT_SHAPE
from errors import PipelineError, Reason
from preprocess import Pixels

type Labels = NDArray[np.bool_]
type Scores = NDArray[np.float32 | np.float64]
type Decisions = NDArray[np.int8 | np.int64]
type Clusters = NDArray[np.int64] | Sequence[int]
type Estimate = dict[str, int | float | list[float] | None]
DECISION_DTYPES = (np.dtype(np.int8), np.dtype(np.int64))


def _valid_labels(labels: Labels) -> bool:
    return labels.dtype == np.bool_ and labels.ndim == 1 and labels.size > 0


def check_scores(labels: Labels, scores: Scores) -> None:
    if (
        not _valid_labels(labels)
        or scores.shape != labels.shape
        or scores.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
        or not np.isfinite(scores).all()
    ):
        raise PipelineError(Reason.INVALID_SCORES)


def cutoff(labels: Labels, scores: Scores) -> float:
    """Maximize validation balanced accuracy. Prefer the most balanced error rates."""
    check_scores(labels, scores)
    values, rank = np.unique(scores, return_inverse=True)
    if len(values) < 2 or not labels.any() or labels.all():
        raise PipelineError(Reason.NO_THRESHOLD)
    # A midpoint can round down to the lower score, which is positive under >=.
    low, high = values[:-1], values[1:]
    mid = low / 2 + high / 2
    candidates = np.where((low < mid) & (mid <= high), mid, high)
    # Sweep distinct scores once. Tied examples cross the boundary together.
    p, n = labels.sum(), (~labels).sum()
    tp = p - np.bincount(rank[labels], minlength=len(values)).cumsum()[:-1]
    tn = np.bincount(rank[~labels], minlength=len(values)).cumsum()[:-1]
    # Cross multiply to avoid spurious tie breaks due to floating point.
    best = np.lexsort((abs(tp * n - tn * p), -(tp * n + tn * p)))[0]
    return float(candidates[best])


def ridge(train: Pixels, labels: Labels, images: Pixels, *, border: bool) -> NDArray[np.float64]:
    """Compare whole-field and border-only 16x16 ridge classifiers on the same split."""

    def grid(x: Pixels) -> NDArray[np.float64]:
        if x.dtype != np.uint8 or x.ndim != 3 or x.shape[1:] != INPUT_SHAPE[2:] or not x.size:
            raise PipelineError(Reason.EXPECTED_GRAYSCALE)
        block = CONTRACT.side // 16
        return x.reshape(len(x), 16, block, 16, block).mean((2, 4))

    return ridge_grid(grid(train), labels, grid(images), border=border)


def ridge_grid(
    train: NDArray[np.float64], labels: Labels, images: NDArray[np.float64], *, border: bool
) -> NDArray[np.float64]:
    """Fit on training grid means in gray levels, without using evaluation statistics."""

    def features(grid: NDArray[np.float64]) -> NDArray[np.float64]:
        if (
            grid.ndim != 3
            or grid.shape[1:] != (16, 16)
            or grid.dtype != np.float64
            or not grid.size
            or not np.isfinite(grid).all()
        ):
            raise PipelineError(Reason.INVALID_CONTROL)
        if border:
            edge = np.ones((16, 16), bool)
            edge[1:-1, 1:-1] = False
            return grid[:, edge]
        return grid.reshape(len(grid), -1)

    if not _valid_labels(labels) or labels.shape != train.shape[:1]:
        raise PipelineError(Reason.INVALID_CONTROL)
    x = features(train)
    evaluation = features(images)
    mean = x.mean(0)
    scale = x.std(0).clip(min=1)
    x = (x - mean) / scale
    beta = np.linalg.solve(x.T @ x + len(x) * np.eye(x.shape[1]), x.T @ (labels - labels.mean()))
    result: NDArray[np.float64] = ((evaluation - mean) / scale) @ beta + labels.mean()
    return result


def check_decisions(labels: Labels, decisions: Decisions) -> None:
    if (
        not _valid_labels(labels)
        or decisions.shape != labels.shape
        or decisions.dtype not in DECISION_DTYPES
        or not np.isin(decisions, (-1, 0, 1)).all()
    ):
        raise PipelineError(Reason.INVALID_DECISIONS)


def confusion(labels: Labels, decisions: Decisions) -> Estimate:
    check_decisions(labels, decisions)
    return {
        "images": len(labels),
        "positive": int(labels.sum()),
        "tp": int(((decisions == 1) & labels).sum()),
        "fp": int(((decisions == 1) & ~labels).sum()),
        "tn": int(((decisions == 0) & ~labels).sum()),
        "fn": int(((decisions == 0) & labels).sum()),
        "abstained": int((decisions < 0).sum()),
    }


def bootstrap(clusters: Clusters, repeats: int) -> tuple[NDArray[np.float64], int]:
    """All images in a sampled cluster share its multiplicity, including duplicates."""
    ids = np.asarray(clusters)
    if (
        not ids.size
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or (ids < 0).any()
        or type(repeats) is not int
        or repeats < 0
    ):
        raise PipelineError(Reason.INVALID_GROUPS)
    _, inv = np.unique(ids, return_inverse=True)
    n = int(inv.max()) + 1
    weights = np.ones((1 + repeats, len(ids)))
    if repeats:
        counts = np.random.default_rng(2401).multinomial(n, np.full(n, 1 / n), size=repeats)
        weights[1:] = counts[:, inv]
    return weights, n


def means(observations: list[dict[str, float]], clusters: Clusters, repeats: int) -> Estimate:
    if len(observations) != len(clusters):
        raise PipelineError(Reason.MISSING_GROUPS)
    weights, _ = bootstrap(clusters, repeats)
    result: Estimate = {}
    for key in observations[0]:
        values = weights @ np.array([row[key] for row in observations]) / weights.sum(1)
        if not np.isfinite(values).all():
            raise PipelineError(Reason.NONFINITE_LOCALIZATION)
        result[key] = float(values[0])
        if repeats:
            result[key + "_ci95"] = np.quantile(values[1:], [0.025, 0.975]).tolist()
    return result


def estimates(
    labels: Labels,
    scores: Scores,
    decisions: Decisions,
    clusters: Clusters,
    repeats: int = 0,
    baseline: Decisions | None = None,
) -> Estimate:
    check_scores(labels, scores)
    result = confusion(labels, decisions)
    if len(clusters) != len(labels):
        raise PipelineError(Reason.MISSING_GROUPS)
    weights, groups = bootstrap(clusters, repeats)
    result["clusters"] = groups
    # Conditional accuracy is on decided images. Keep the full denominators above.
    valid = decisions >= 0
    pos, neg = valid & labels, valid & ~labels
    wp, wn = weights[:, pos], weights[:, neg]
    p, n = wp.sum(1), wn.sum(1)
    keep = (p > 0) & (n > 0)
    if repeats:
        result["valid_resamples"] = int(keep[1:].sum())

    def store(name: str, values: NDArray[np.float64] | None) -> None:
        result[name] = float(values[0]) if values is not None else None
        if repeats:
            result[name + "_ci95"] = (
                np.quantile(values[1:], [0.025, 0.975]).tolist()
                if values is not None and values.size > 1
                else None
            )

    if baseline is not None and (
        baseline.shape != labels.shape
        or baseline.dtype not in DECISION_DTYPES
        or not np.isin(baseline[valid], (0, 1)).all()
    ):
        raise PipelineError(Reason.INVALID_CONTROL)
    # Always retain the original observation. Intervals use only paired draws
    # containing both classes, even if only one class has a point estimate.
    keep[0] = True
    wp, wn, p, n = wp[keep], wn[keep], p[keep], n[keep]
    sensitivity = wp @ decisions[pos] / p if p[0] else None
    specificity = wn @ (1 - decisions[neg]) / n if n[0] else None
    store("sensitivity", sensitivity)
    store("specificity", specificity)
    balanced = auc = gain = None
    if sensitivity is not None and specificity is not None:
        balanced = (sensitivity + specificity) / 2
        pairs = scores[pos, None] - scores[None, neg]
        auc = ((wp @ ((pairs > 0) + 0.5 * (pairs == 0))) * wn).sum(1) / (p * n)
        if baseline is not None:
            control = (wp @ baseline[pos] / p + wn @ (1 - baseline[neg]) / n) / 2
            gain = balanced - control
    store("balanced_accuracy", balanced)
    store("auroc", auc)
    if baseline is not None:
        store("paired_gain", gain)
    return result

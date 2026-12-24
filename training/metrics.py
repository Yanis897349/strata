"""Image-level estimates with paired resampling of whole participant clusters."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from contract import CONTRACT, Task
from data import Pixels
from errors import PipelineError

type Labels = NDArray[np.bool_]
type Scores = NDArray[np.float32 | np.float64]
type Decisions = NDArray[np.int8 | np.int64]
type Clusters = NDArray[np.int64] | Sequence[int]
type Estimate = dict[str, int | float | list[float] | None]


def check_scores(labels: Labels, scores: Scores) -> None:
    if (
        labels.dtype != np.bool_
        or labels.ndim != 1
        or not labels.size
        or scores.shape != labels.shape
        or not np.isfinite(scores).all()
    ):
        raise PipelineError("Invalid labels or scores")


def cutoff(labels: Labels, scores: Scores) -> float:
    """Maximize validation balanced accuracy. Prefer the most balanced error rates."""
    check_scores(labels, scores)
    values = np.unique(scores)
    if len(values) < 2 or not labels.any() or labels.all():
        raise PipelineError("Cannot select a threshold")
    # A midpoint can round down to the lower score, which is positive under >=.
    low, high = values[:-1], values[1:]
    mid = low / 2 + high / 2
    candidates = np.where(mid > low, mid, high)
    predicted = scores >= candidates[:, None]
    tp = predicted[:, labels].sum(1)
    tn = (~predicted[:, ~labels]).sum(1)
    # Cross multiply to avoid spurious tie breaks due to floating point.
    p, n = labels.sum(), (~labels).sum()
    best = np.lexsort((abs(tp * n - tn * p), -(tp * n + tn * p)))[0]
    return float(candidates[best])


def signals(outputs: Scores) -> Decisions:
    """-1 means inconclusive. The two checks can abstain independently."""
    if outputs.ndim != 2 or outputs.shape[1] != 6:
        raise PipelineError("Invalid measurement shape")
    outside, lung, rib, alpha, span, threshold = outputs.T

    def within(x: Scores, limits: tuple[float, float]) -> Labels:
        lo, hi = limits
        return (lo <= x) & (x <= hi)

    if not (
        within(outputs[:, :4], (0, 1)).all()
        and within(span, (-1, 1)).all()
        and np.all((threshold > 0) & (threshold < 1))
    ):
        raise PipelineError("Invalid model output")
    valid_masks = within(lung, CONTRACT.lung_mean) & within(rib, CONTRACT.rib_energy)
    valid_landmarks = within(span, CONTRACT.clavicle_span)
    return np.stack(
        (
            np.where(valid_masks, outside >= threshold, -1),
            np.where(valid_landmarks, alpha >= CONTRACT.rotation_cutoff, -1),
        ),
        axis=1,
    ).astype(np.int8)


def predictions(task: Task, outputs: Scores) -> tuple[Scores, Decisions]:
    decisions = signals(outputs)
    if task == "inspiration":
        return outputs[:, 0], decisions[:, 0]
    return outputs[:, 3], decisions[:, 1]


def ridge(train: Pixels, labels: Labels, images: Pixels, border: bool) -> NDArray[np.float64]:
    """Compare whole-field and border-only 16x16 ridge classifiers on the same split."""

    def features(x: Pixels) -> NDArray[np.float64]:
        block = CONTRACT.side // 16
        grid = x.reshape(len(x), 16, block, 16, block).mean((2, 4))
        if border:
            edge = np.ones((16, 16), bool)
            edge[1:-1, 1:-1] = False
            return grid[:, edge]
        return grid.reshape(len(x), -1)

    x = features(train)
    mean = x.mean(0)
    scale = x.std(0).clip(min=1)
    x = (x - mean) / scale
    beta = np.linalg.solve(x.T @ x + len(x) * np.eye(x.shape[1]), x.T @ (labels - labels.mean()))
    result: NDArray[np.float64] = ((features(images) - mean) / scale) @ beta + labels.mean()
    return result


def confusion(labels: Labels, decisions: Decisions) -> Estimate:
    if (
        labels.ndim != 1
        or labels.dtype != np.bool_
        or decisions.shape != labels.shape
        or not np.isin(decisions, (-1, 0, 1)).all()
    ):
        raise PipelineError("Invalid decisions")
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
    if not ids.size or ids.ndim != 1 or (ids < 0).any() or repeats < 0:
        raise PipelineError("Invalid bootstrap groups")
    _, inv = np.unique(ids, return_inverse=True)
    n = int(inv.max()) + 1
    weights = np.ones((1 + repeats, len(ids)))
    if repeats:
        counts = np.random.default_rng(2401).multinomial(n, np.full(n, 1 / n), size=repeats)
        weights[1:] = counts[:, inv]
    return weights, n


def means(observations: list[dict[str, float]], clusters: Clusters, repeats: int) -> Estimate:
    weights, _ = bootstrap(clusters, repeats)
    result: Estimate = {}
    for key in observations[0]:
        values = weights @ np.array([row[key] for row in observations]) / weights.sum(1)
        if not np.isfinite(values).all():
            raise PipelineError("Nonfinite localization metric")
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
        raise PipelineError("Missing bootstrap groups")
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
        baseline.shape != labels.shape or not np.isin(baseline[valid], (0, 1)).all()
    ):
        raise PipelineError("Invalid paired control")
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

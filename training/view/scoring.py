"""Temperature scaling, abstention and image-level counts with explicit denominators."""

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

import metrics
from errors import PipelineError, Reason
from view.contract import HEADS, Decision, Thresholds
from view.model import targets
from view.sources import Label

type Scores = NDArray[np.float32]
type Labels = NDArray[np.int64]
type Choices = NDArray[np.int8]
BOOTSTRAP_DRAWS = 10_000


def check_labels(labels: Labels) -> None:
    if (
        labels.ndim != 1
        or not labels.size
        or labels.dtype != np.int64
        or not np.isin(labels, list(Label)).all()
    ):
        raise PipelineError(Reason.INVALID_COHORT)


def check_probabilities(probabilities: Scores) -> None:
    if (
        probabilities.dtype != np.float32
        or probabilities.ndim != 2
        or probabilities.shape[1] != len(HEADS)
        or not len(probabilities)
        or not ((probabilities >= 0) & (probabilities <= 1)).all()
    ):
        raise PipelineError(Reason.INVALID_MODEL_OUTPUT)


def levels(probabilities: Scores, rules: Thresholds) -> Choices:
    """Order and inclusive FP32 cutoffs match the Rust view screen."""
    check_probabilities(probabilities)
    chest, frontal, pa = probabilities.T
    out = np.full(probabilities.shape, -1, dtype=np.int8)
    out[chest <= np.float32(rules.other), 0] = 0
    cxr = chest >= np.float32(rules.chest)
    out[cxr, 0] = 1
    out[cxr & (frontal <= np.float32(rules.lateral)), 1] = 0
    front = cxr & (frontal >= np.float32(rules.frontal))
    out[front, 1] = 1
    out[front & (pa <= np.float32(rules.ap)), 2] = 0
    out[front & (pa >= np.float32(rules.pa)), 2] = 1
    return out


def decisions(probabilities: Scores, rules: Thresholds) -> Choices:
    return terminal(levels(probabilities, rules))


def terminal(choices: Choices) -> Choices:
    if (
        choices.dtype != np.int8
        or choices.ndim != 2
        or choices.shape[1] != len(HEADS)
        or not choices.size
        or not np.isin(choices, (-1, 0, 1)).all()
        or ((choices[:, :-1] != 1) & (choices[:, 1:] != -1)).any()
    ):
        raise PipelineError(Reason.INVALID_DECISIONS)
    chest, front, pa = choices.T
    out = np.full(len(pa), Decision.UNCERTAIN, dtype=np.int8)
    out[chest == 0] = Decision.OTHER
    out[front == 0] = Decision.LATERAL
    out[pa == 0] = Decision.AP
    out[pa == 1] = Decision.PA
    return out


def summarize(labels: Labels, choices: Choices) -> tuple[Choices, dict[str, metrics.Estimate]]:
    """Count abstentions and upstream rejections against every applicable reference."""
    truth = targets(torch.from_numpy(labels)).numpy()
    if choices.shape != truth.shape:
        raise PipelineError(Reason.INVALID_DECISIONS)
    decisions = terminal(choices)
    result = {}
    for name, y, decision in zip(HEADS, truth.T, choices.T, strict=True):
        known = y >= 0
        if known.any():
            pos = y[known] == 1
            pred = decision[known]
            counts = metrics.confusion(pos, pred)
            counts["abstained_positive"] = int((pos & (pred < 0)).sum())
            result[name] = counts
    return decisions, result


def temperatures(logits: Tensor, labels: Tensor) -> list[float]:
    """Minimize unweighted conditional log loss on the separate calibration population."""
    target = targets(labels)
    if (
        logits.shape != target.shape
        or logits.device != target.device
        or logits.dtype != torch.float32
        or not logits.isfinite().all()
    ):
        raise PipelineError(Reason.INVALID_SCORES)
    grid = torch.linspace(0.5, 4, 141, dtype=torch.float64, device=logits.device)
    chosen = []
    for y, z in zip(target.T, logits.T, strict=True):
        if not torch.any(y == 0) or not torch.any(y == 1):
            raise PipelineError(Reason.INVALID_COHORT)
        keep = y >= 0
        signed = (1 - 2 * y[keep]) * z[keep]
        nll = torch.nn.functional.softplus(signed.double()[:, None] / grid).mean(0)
        chosen.append(float(grid[int(nll.argmin())]))
    return chosen


def pooled_rule(scores: Scores, labels: Labels) -> Thresholds | None:
    """Pick the least restrictive PA threshold within the development AP error budget."""
    check_labels(labels)
    check_probabilities(scores)
    if labels.shape != scores.shape[:1] or not (labels == Label.AP).any():
        raise PipelineError(Reason.INVALID_COHORT)
    ap = labels == Label.AP
    # Require the model to identify the chest and frontal projection first.
    # The AP decision is conservative too. Ambiguous frontals stay unclassified.
    for cutoff in (0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999):
        rules = Thresholds(pa=cutoff)
        predicted = decisions(scores, rules)
        if np.sum((predicted == Decision.PA) & ap) * 100 <= ap.sum():
            return rules
    return None


def calibrate(scores: Scores, labels: Labels) -> Thresholds:
    chosen = pooled_rule(scores, labels)
    if chosen is None:
        raise PipelineError(Reason.NO_THRESHOLD)
    return chosen


def counts(labels: Labels, chosen: Choices) -> dict[str, dict[str, int]]:
    check_labels(labels)
    if (
        chosen.shape != labels.shape
        or chosen.dtype != np.int8
        or not np.isin(chosen, list(Decision)).all()
    ):
        raise PipelineError(Reason.INVALID_DECISIONS)
    result = {}
    for label in Label:
        subset = chosen[labels == label]
        if len(subset):
            result[label.name] = {d.name: int((subset == d).sum()) for d in Decision}
    return result


def calibration(labels: Labels, scores: Scores) -> dict[str, dict[str, float]]:
    """Brier score and ten-bin expected calibration error on defined references only."""
    truth = targets(torch.from_numpy(labels)).numpy()
    check_probabilities(scores)
    if scores.shape != truth.shape:
        raise PipelineError(Reason.INVALID_SCORES)
    result = {}
    for name, y, p in zip(HEADS, truth.T, scores.T, strict=True):
        known = y >= 0
        if not known.any():
            continue
        diff = p[known].astype(np.float64) - y[known]
        bins = np.minimum((p[known].astype(np.float64) * 10).astype(np.int64), 9)
        ece = np.abs(np.bincount(bins, weights=diff)).sum() / len(diff)
        result[name] = {"count": len(diff), "brier": float((diff**2).mean()), "ece": float(ece)}
    return result


def interval(
    events: NDArray[np.bool_], clusters: Labels, repeats: int = BOOTSTRAP_DRAWS
) -> dict[str, object]:
    """Resample whole groups. Aggregate first so memory scales with groups, not images."""
    if (
        not events.size
        or events.ndim != 1
        or events.dtype != np.bool_
        or clusters.shape != events.shape
        or clusters.dtype != np.int64
        or (clusters < 0).any()
    ):
        raise PipelineError(Reason.INVALID_GROUPS)
    ids, inv = np.unique(clusters, return_inverse=True)
    hits = np.bincount(inv, weights=events)
    total = np.bincount(inv)
    return {
        "images": len(events),
        "events": int(events.sum()),
        "groups": len(ids),
        "groups_with_events": int(np.count_nonzero(hits)),
        "rate": float(events.mean()),
        "ci95": cluster_interval(hits, total, repeats),
    }


def cluster_interval(
    hits: NDArray[np.float64], total: Labels, repeats: int = BOOTSTRAP_DRAWS
) -> list[float] | None:
    """Draw the same whole groups for marginal and paired estimates."""
    if (
        hits.ndim != 1
        or hits.shape != total.shape
        or not len(total)
        or total.dtype != np.int64
        or hits.dtype != np.float64
        or not (total > 0).all()
        or not (np.abs(hits) <= total).all()
        or type(repeats) is not int
        or repeats < 1
    ):
        raise PipelineError(Reason.INVALID_GROUPS)
    # This also catches mixed image-level outcomes with identical group rates.
    if np.ptp(hits / total) == 0:
        return None
    rng = np.random.default_rng(2401)
    draws = []
    for start in range(0, repeats, 128):
        sample = rng.integers(len(total), size=(min(128, repeats - start), len(total)))
        draws.append(hits[sample].sum(1) / total[sample].sum(1))
    low, high = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return [float(low), float(high)]

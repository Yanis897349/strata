"""Select on two development presentations, then calibrate on different patients."""

from bisect import bisect_left
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import TypedDict

import numpy as np
from torch import Tensor

from errors import PipelineError, Reason
from view import fitting as reference
from view import model, scoring
from view.contract import Decision, Thresholds
from view.publish import stress_tests
from view.sources import Label
from view2 import PA_FLOOR_PERCENT, Arm, development, fitting, presentation
from view2.presentation import Mode, mean_logits


class Trial(TypedDict):
    loss: float
    shifted_loss: float
    score: float
    pa_retained: float
    shifted_pa_retained: float


def retention(trial: Trial) -> float:
    return min(trial["pa_retained"], trial["shifted_pa_retained"])


@dataclass(frozen=True, slots=True)
class Selected:
    members: tuple[Arm, ...]
    mode: Mode
    trials: dict[str, Trial | None]
    presentations: dict[Mode, Trial | None]


def measure(
    z: Tensor, altered: Tensor, target: Tensor, labels: scoring.Labels, n: int
) -> Trial | None:
    clean = float(fitting.objective(z, target, n))
    changed = float(fitting.objective(altered, target, n))
    first, second = z.sigmoid().numpy(), altered.sigmoid().numpy()
    point = operating_point(labels, first, second, n)
    if point is None:
        return None
    pa = labels == Label.PA
    return {
        "loss": clean,
        "shifted_loss": changed,
        "score": (2 * clean + changed) / 3,
        "pa_retained": float((scoring.decisions(first[pa], point) == Decision.PA).mean()),
        "shifted_pa_retained": float((scoring.decisions(second[pa], point) == Decision.PA).mean()),
    }


def select(sample: development.Sample, nets: dict[Arm, model.Classifier]) -> Selected:
    """Select weights and presentation on the same fields, before touching calibration."""
    # The summation order is observable in FP32 and must match checkpoint loading.
    sides = fitting.CANDIDATES.sides
    available = tuple(key for key in sides if key in nets)
    if (
        not available
        or len(available) != len(nets)
        or any(nets[key].side != sides[key] for key in available)
    ):
        raise PipelineError(Reason.TRAINING_CONFIG)
    x, y, n = sample
    target, labels = model.targets(y), y.numpy()
    original = {key: reference.logits(net, x) for key, net in nets.items()}
    stress = fitting.shifted(x)
    shifted = {key: reference.logits(net, stress) for key, net in nets.items()}
    trials: dict[str, Trial | None] = {}
    ranks = []
    for size in range(1, min(presentation.MAX_MEMBERS, len(available)) + 1):
        for members in combinations(available, size):
            z = mean_logits([original[key] for key in members])
            altered = mean_logits([shifted[key] for key in members])
            entry = measure(z, altered, target, labels, n)
            trials["+".join(members)] = entry
            if entry is None:
                continue
            cost = sum(sides[key] ** 2 for key in members)
            rank = (-retention(entry), entry["score"], size, cost, members)
            ranks.append((rank, members, entry))
    if not ranks:
        raise PipelineError(Reason.NO_THRESHOLD)
    _, winner, single = min(ranks, key=lambda row: row[0])

    # An extra pass must help both presentations at the same AP limits.
    presentations: dict[Mode, Trial | None] = {Mode.SINGLE: single}
    best, coverage = Mode.SINGLE, retention(single)
    if len(winner) == 1:
        for mode in Mode:
            if mode is Mode.SINGLE:
                continue
            net = presentation.classifier([nets[winner[0]]], mode)
            z, altered = reference.logits(net, x), reference.logits(net, stress)
            entry = measure(z, altered, target, labels, n)
            presentations[mode] = entry
            if (
                entry is not None
                and entry["pa_retained"] > single["pa_retained"]
                and entry["shifted_pa_retained"] > single["shifted_pa_retained"]
                and entry["score"] <= single["score"]
                and retention(entry) > coverage
            ):
                best, coverage = mode, retention(entry)
    return Selected(winner, best, trials, presentations)


def operating_point(
    labels: scoring.Labels,
    scores: scoring.Scores,
    shifted: scoring.Scores,
    n: int,
) -> Thresholds | None:
    """Reserve headroom for unseen sites. Neither AP domain may hide the other."""
    scoring.check_labels(labels)
    scoring.check_probabilities(scores)
    scoring.check_probabilities(shifted)
    if (
        scores.shape != shifted.shape
        or scores.shape[:1] != labels.shape
        or type(n) is not int
        or not 0 < n < len(labels)
        or not (labels[-n:] == Label.AP).all()
        or not (labels[:-n] == Label.AP).any()
        or not (labels == Label.PA).any()
    ):
        raise PipelineError(Reason.INVALID_COHORT)
    bedside = np.arange(len(labels)) >= len(labels) - n
    ap = (labels == Label.AP) & ~bedside

    # Failures are monotone in the PA cutoff. Search the same 0.80 to
    # 0.9999 range on a 1e-4 grid. The v1 grid can skip a feasible interval.
    def rules(index: int) -> Thresholds:
        return Thresholds(pa=index / 10000)

    def margin(index: int) -> int:
        threshold = rules(index)
        clean = scoring.decisions(scores, threshold) == Decision.PA
        stress = scoring.decisions(shifted, threshold) == Decision.PA
        # At most 0.2% of APs per domain and 0.5% during the exposure shift.
        return min(
            int(site.sum()) // denominator - int(admitted[site].sum())
            for site in (ap, bedside)
            for admitted, denominator in ((clean, 500), (stress, 200))
        )

    grid = range(8000, 10000)
    first = bisect_left(grid, 0, key=margin)
    return rules(grid[first]) if first < len(grid) else None


def cutoff(
    labels: scoring.Labels,
    scores: scoring.Scores,
    shifted: scoring.Scores,
    n: int,
) -> Thresholds:
    chosen = operating_point(labels, scores, shifted, n)
    pa = labels == Label.PA
    if (
        chosen is None
        or 100 * (scoring.decisions(scores[pa], chosen) == Decision.PA).sum()
        < PA_FLOOR_PERCENT * pa.sum()
    ):
        raise PipelineError(Reason.NO_THRESHOLD)
    return chosen


def calibrate(
    sample: development.Sample,
    members: tuple[Arm, ...],
    nets: dict[Arm, model.Classifier],
    *,
    mode: Mode,
) -> tuple[model.Screen, dict[str, object]]:
    x, y, n = sample
    net = presentation.classifier([nets[name] for name in members], mode)
    logits = reference.logits(net, x)
    temperatures = scoring.temperatures(logits, y)
    screen = model.Screen(net, temperatures).eval()
    scores = (logits / screen.temperatures).sigmoid().numpy()
    changed = reference.logits(net, fitting.shifted(x))
    shifted = (changed / screen.temperatures).sigmoid().numpy()
    labels = y.numpy()
    rules = cutoff(labels, scores, shifted, n)
    choices = scoring.decisions(scores, rules)
    stress = scoring.decisions(shifted, rules)
    # An operating-point control leaves the network and temperatures unchanged.
    # The pooled control can be infeasible even when the finer v2 grid succeeds.
    control = scoring.pooled_rule(scores, labels)
    initial = None if control is None else scoring.decisions(scores, control)
    reports: dict[str, object] = {}
    for name, decisions in (("pooled_rule", initial), ("selected", choices), ("shifted", stress)):
        if decisions is None:
            reports[name] = None
            continue
        reports[name] = {
            "all": scoring.counts(labels, decisions),
            "aachen": scoring.counts(labels[-n:], decisions[-n:]),
            "nih_ap": int(((labels[:-n] == Label.AP) & (decisions[:-n] == Decision.PA)).sum()),
        }
    return screen, {
        "members": list(members),
        "presentation": mode.value,
        "temperatures": temperatures,
        "thresholds": asdict(rules),
        "decisions": reports,
        "before": scoring.calibration(labels, logits.sigmoid().numpy()),
        "after": scoring.calibration(labels, scores),
        **stress_tests(screen, x, labels, choices, rules),
    }

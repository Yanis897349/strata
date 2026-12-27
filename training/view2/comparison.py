"""Paired image-level estimates. A source-specific miss always survives pooling."""

from dataclasses import dataclass

import numpy as np

import metrics
from errors import PipelineError, Reason
from view import contract, controls, scoring, testing
from view.contract import Decision
from view.sources import Case, Label
from view2 import PA_FLOOR_PERCENT

TARGETS = {Label.PA: PA_FLOOR_PERCENT, Label.AP: 2, Label.LATERAL: 1, Label.OTHER: 1}


def meets_target(label: Label, admitted: int, total: int) -> bool:
    if (
        not isinstance(label, Label)
        or label not in TARGETS
        or type(admitted) is not int
        or type(total) is not int
        or not 0 <= admitted <= total
        or total == 0
    ):
        raise PipelineError(Reason.INVALID_COHORT)
    bound = total * TARGETS[label]
    return 100 * admitted >= bound if label is Label.PA else 100 * admitted <= bound


def paired(
    first: metrics.Labels, second: metrics.Labels, groups: scoring.Labels
) -> dict[str, object]:
    """Difference v2 minus v1 with repeats, ties and changes in either direction."""
    if (
        not first.size
        or first.ndim != 1
        or first.dtype != np.bool_
        or second.dtype != np.bool_
        or second.shape != first.shape
        or groups.shape != first.shape
        or groups.dtype != np.int64
        or (groups < 0).any()
    ):
        raise PipelineError(Reason.INVALID_GROUPS)
    _, mapping = np.unique(groups, return_inverse=True)
    delta = second.astype(np.int8) - first
    total = np.bincount(mapping)
    changes = np.bincount(mapping, weights=delta)
    return {
        "only_v1": int((first & ~second).sum()),
        "only_v2": int((second & ~first).sum()),
        "difference": float(delta.mean()),
        "ci95": scoring.cluster_interval(changes, total),
    }


@dataclass(frozen=True, repr=False)
class Cohort:
    labels: scoring.Labels
    groups: scoring.Labels
    valid: metrics.Labels
    native: metrics.Labels
    oversize: metrics.Labels

    def summary(self, subset: metrics.Labels, output: testing.Predictions) -> dict[str, object]:
        labels = self.labels[subset]
        report = testing.report(labels, self.groups[subset], output.stages[subset])
        values = output.decisions[subset]
        known = np.isin(labels, list(TARGETS))
        # The first four references have the same values as their matching
        # terminal decisions. A partial reference can never be an exact match.
        if known.any():
            report.update(
                fully_labeled=int(known.sum()),
                exact=int((values[known] == labels[known]).sum()),
                uncertain=int((values[known] == Decision.UNCERTAIN).sum()),
            )
        # The PA event counts all attempts. Distinguish a reader rejection
        # from a model abstention in every source and reference stratum.
        report["model_abstentions"] = int(
            ((values == Decision.UNCERTAIN) & self.valid[subset]).sum()
        )
        for name, mask in (
            ("native", self.native),
            ("converted", ~(self.native | self.oversize)),
            ("oversize", self.oversize),
        ):
            take = subset & mask
            if take.any():
                report[name] = scoring.counts(self.labels[take], output.decisions[take])
        eligible = subset & self.valid
        if eligible.any():
            report["calibration"] = scoring.calibration(
                self.labels[eligible], output.probabilities[eligible]
            )
        front = eligible & np.isin(self.labels, [Label.PA, Label.AP])
        if len(np.unique(self.labels[front])) == 2:
            report["pa_auroc"] = controls.auc(
                self.labels[front] == Label.PA,
                output.probabilities[front, contract.HEADS.index("pa")],
            )
        return report

    def compare(
        self, subset: metrics.Labels, outputs: dict[contract.Version, testing.Predictions]
    ) -> dict[str, object]:
        result: dict[str, object] = {
            name: self.summary(subset, output) for name, output in outputs.items()
        }
        if "v1" in outputs:
            pair = {}
            for label in TARGETS:
                chosen = subset & (self.labels == label)
                if chosen.any():
                    pair[label.name] = paired(
                        outputs["v1"].decisions[chosen] == Decision.PA,
                        outputs["v2"].decisions[chosen] == Decision.PA,
                        self.groups[chosen],
                    )
            result["paired_pa"] = pair
        return result


def report(
    cases: list[Case],
    groups: scoring.Labels,
    native: list[bool | None],
    usable: list[bool],
    runs: dict[contract.Version, testing.Record],
) -> dict[str, object]:
    labels = np.array([case.label for case in cases], dtype=np.int64)
    if (
        not cases
        or len(native) != len(cases)
        or len(usable) != len(cases)
        or groups.shape != labels.shape
        or any(type(value) is not bool for value in usable)
        or any(value is not None and type(value) is not bool for value in native)
    ):
        raise PipelineError(Reason.INVALID_COHORT)
    valid = np.array(usable, bool)
    oversize = np.array([flag is None for flag in native], bool)
    if (valid & oversize).any():
        raise PipelineError(Reason.INVALID_COHORT)
    cohort = Cohort(labels, groups, valid, np.array(native, bool), oversize)
    outputs = {key: rec.finish(valid) for key, rec in runs.items()}
    overall = cohort.compare(np.ones(len(cases), bool), outputs)
    sources = np.array([case.source for case in cases])
    sites = {}
    misses: dict[str, list[str]] = {name: [] for name in outputs}
    for name in sorted(set(sources.tolist())):
        selected = sources == name
        sites[name] = cohort.compare(selected, outputs)
        for label in TARGETS:
            take = selected & (labels == label)
            if not take.any():
                continue
            for key, model in outputs.items():
                hits = int((model.decisions[take] == Decision.PA).sum())
                if not meets_target(label, hits, int(take.sum())):
                    misses[key].append(f"{name}/{label.name}")
    if not set(TARGETS).issubset(set(labels.tolist())):
        raise PipelineError(Reason.INCOMPLETE_AUDIT)
    result: dict[str, object] = {
        "overall": overall,
        "sources": sites,
        "low_contrast": int((~valid & ~oversize).sum()),
        "oversize": int(oversize.sum()),
        "missed_targets": misses,
        "max_abs_error": {name: record.worst for name, record in runs.items()},
        "pytorch_calibration": {
            name: scoring.calibration(labels[valid], np.stack(record.expected))
            for name, record in runs.items()
        },
    }
    if (sources == "nih").any():
        for attribute in ("sex", "age_band"):
            keys = np.array([getattr(case, attribute) for case in cases])
            result[attribute] = {
                value: scoring.counts(labels[take], outputs["v2"].decisions[take])
                for value in sorted(set(keys[sources == "nih"].tolist()))
                if (take := (keys == value) & (sources == "nih")).any()
            }
    return result

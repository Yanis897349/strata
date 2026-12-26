"""One frozen comparison through the same PNG reader and RTen graph as the viewer."""

from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import Struct
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from PIL import Image

import artifact
import fit
import preprocess
import probe
from contract import CONTRACT
from errors import PipelineError, Reason
from view import cohort, contract, controls, fitting, model, publish, raster, scoring
from view.contract import Decision, ViewContract
from view.sources import Case, Label, Part

RESPONSE = Struct(f"<32s{len(contract.HEADS)}fb")


def compare(
    pipe: probe.Pipe, pin: ViewContract, net: model.Screen, example: raster.Example
) -> tuple[scoring.Scores, scoring.Scores, float] | None:
    blob = example.png()
    pipe.stdin.write(len(blob).to_bytes(4, "little") + blob)
    pipe.stdin.flush()
    status = pipe.stdout.read(1)
    if not example.usable and status == b"\x00":
        return None
    if not example.usable or status != b"\x01":
        raise PipelineError(Reason.PREPROCESSING_MISMATCH)
    image = preprocess.normalize(example.pixels)
    expected = net.predict(torch.from_numpy(image)[None, None]).numpy()
    if expected.shape != contract.OUTPUT_SHAPE or expected.dtype != np.float32:
        raise PipelineError(Reason.COMPARISON_SHAPE)
    response = pipe.stdout.read(RESPONSE.size)
    if len(response) != RESPONSE.size:
        raise PipelineError(Reason.SHORT_RESPONSE)
    digest, chest, front, pa, decision = RESPONSE.unpack(response)
    if digest != sha256(image.astype("<f4", copy=False).tobytes()).digest():
        raise PipelineError(Reason.PREPROCESSING_MISMATCH)
    actual = np.array([[chest, front, pa]], np.float32)
    error = float(np.abs(actual - expected).max())
    if (
        not error <= CONTRACT.verification.absolute_tolerance
        or scoring.decisions(expected, pin.thresholds)[0] != decision
        or scoring.decisions(actual, pin.thresholds)[0] != decision
    ):
        raise PipelineError(Reason.PARITY_MISMATCH)
    return expected[0], actual[0], error


def generated(
    pipe: probe.Pipe, pin: ViewContract, net: model.Screen, *, stress: bool
) -> dict[str, object]:
    worst = 0.0
    decisions = []
    case = Case("generated", "pattern", Label.OTHER, Part.TEST)
    for pixels in probe.generated(stress=stress):
        output = BytesIO()
        Image.fromarray(pixels).save(output, format="PNG", compress_level=1)
        result = compare(pipe, pin, net, raster.decode((case, output.getvalue())))
        if result is None:
            raise PipelineError(Reason.PREPROCESSING_MISMATCH)
        _, actual, error = result
        worst = max(worst, error)
        decisions.append(scoring.decisions(actual[None], pin.thresholds)[0])
    return {
        "images": len(decisions),
        "max_abs_error": worst,
        "decisions": {d.name: decisions.count(d) for d in Decision},
    }


def report(
    labels: scoring.Labels,
    groups: scoring.Labels,
    stages: scoring.Choices,
) -> dict[str, object]:
    if groups.dtype != np.int64 or groups.shape != labels.shape or (groups < 0).any():
        raise PipelineError(Reason.INVALID_GROUPS)
    decisions, heads = scoring.summarize(labels, stages)
    result: dict[str, object] = {
        "images": len(labels),
        "groups": len(np.unique(groups)),
        "classified": int((decisions != Decision.UNCERTAIN).sum()),
        "counts": scoring.counts(labels, decisions),
        "heads": heads,
    }
    admission = {}
    for reference in Label:
        selected = labels == reference
        if selected.any() and reference not in (Label.FRONTAL, Label.CHEST):
            admission[reference.name] = scoring.interval(
                decisions[selected] == Decision.PA, groups[selected]
            )
    result["called_pa"] = admission
    return result


def evaluate(
    root: Path,
    pipe: probe.Pipe,
    pin: ViewContract,
    net: model.Screen,
    control_cutoffs: dict[str, float],
    progress: Callable[[int], None] | None = None,
) -> dict[str, object]:
    groups, test_digest = cohort.test_index(root)
    stream = sha256()
    cases: list[Case] = []
    native = []
    expected = []
    actual = []
    grids = []
    usable = []
    worst = 0.0
    for ex in raster.examples(root, testing=True):
        case = ex.case
        if case.part is not Part.TEST or ex.grouping_only or len(cases) >= len(groups):
            raise PipelineError(Reason.INVALID_PARTITIONS)
        stream.update(cohort.identity(ex))
        cases.append(case)
        native.append(ex.original is not None)
        result = compare(pipe, pin, net, ex)
        if progress is not None and len(cases) % 5000 == 0:
            progress(len(cases))
        usable.append(result is not None)
        if result is None:
            continue
        reference, scores, error = result
        worst = max(worst, error)
        expected.append(reference)
        actual.append(scores)
        if case.source == "nih":
            field = cohort.pool(
                torch.from_numpy(np.divide(ex.pixels, 255, dtype=np.float32))[None, None]
            )
            grids.append(controls.grid(field)[0])
    if stream.hexdigest() != test_digest or len(groups) != len(cases) or not actual or not grids:
        raise PipelineError(Reason.INVALID_COHORT)
    truth = np.array([c.label for c in cases], np.int64)
    source = np.array([c.source for c in cases])
    valid = np.array(usable, bool)
    probabilities = np.stack(actual)
    stages = np.full((len(cases), len(contract.HEADS)), -1, np.int8)
    stages[valid] = scoring.levels(probabilities, pin.thresholds)
    overall = report(truth, groups, stages)
    overall.update(
        max_abs_error=worst,
        low_contrast=int((~valid).sum()),
        pytorch_calibration=scoring.calibration(truth[valid], np.stack(expected)),
        rust_calibration=scoring.calibration(truth[valid], probabilities),
        controls=controls.evaluate(
            root,
            np.stack(grids),
            truth[valid & (source == "nih")],
            probabilities[source[valid] == "nih"],
            control_cutoffs,
        ),
    )
    sites = {}
    chosen = scoring.terminal(stages)
    native_mask = np.array(native, bool)
    for name in sorted(set(source.tolist())):
        subset = source == name
        summary = report(truth[subset], groups[subset], stages[subset])
        for tag, mask in (("native", native_mask), ("proxy", ~native_mask)):
            selected = subset & mask
            if selected.any():
                summary[tag] = scoring.counts(truth[selected], chosen[selected])
        if name == "nih":
            for key, groups_of_interest in (
                ("sex", np.array([c.sex for c in cases])),
                ("age_band", np.array([c.age_band for c in cases])),
            ):
                subgroups = {}
                for value in sorted(set(groups_of_interest[subset].tolist())):
                    selected = subset & (groups_of_interest == value)
                    subgroups[value] = scoring.counts(truth[selected], chosen[selected])
                summary[key] = subgroups
        sites[name] = summary
    return {"overall": overall, "sources": sites}


def bench(root: Path, pin: ViewContract) -> dict[str, float]:
    pixels = probe.pattern(2788, 2446)
    record = publish.reviewed(root, pin)
    start = perf_counter()
    net = record.load(root)

    def predict() -> None:
        image = preprocess.normalize(preprocess.reduce_pixels(pixels))
        scoring.decisions(net.predict(torch.from_numpy(image)[None, None]).numpy(), pin.thresholds)

    predict()
    cold = (perf_counter() - start) * 1000
    warm = []
    for _ in range(101):
        start = perf_counter()
        predict()
        warm.append((perf_counter() - start) * 1000)
    warm.sort()
    return {"cold_ms": cold, "warm_median_ms": warm[50], "warm_p95_ms": warm[95]}


def run(
    root: Path,
    mode: Literal["verify", "evaluate", "bench"],
    *,
    progress: Callable[[int], None] | None = None,
) -> dict[str, object]:
    destination = root / "view-evaluation.json"
    if mode == "evaluate" and destination.exists(follow_symlinks=False):
        raise FileExistsError
    pin = contract.load()
    fit.configure(fitting.CONFIG)
    if mode == "bench":
        return dict(bench(root, pin))
    record = publish.reviewed(root, pin, require_current=mode == "evaluate")
    net = record.load(root)
    with probe.connect(root, pin) as pipe:
        result: dict[str, object] = {
            "sha256": pin.export.sha256,
            "fixtures": generated(pipe, pin, net, stress=False),
            "stress": generated(pipe, pin, net, stress=True),
        }
        if mode == "evaluate":
            result.update(evaluate(root, pipe, pin, net, record.control_cutoffs, progress))
    if mode == "evaluate":
        artifact.publish(destination, artifact.json_bytes(result))
    return result

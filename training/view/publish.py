"""Freeze once after selection. A separately reviewed pin authorizes inference."""

import platform
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from torch import Tensor

import artifact
import execution
import fit
import release
from contract import json_object
from errors import PipelineError, Reason
from view import cohort, contract, controls, fitting, model, scoring
from view.sources import Label, Part

PUBLICATION_SOURCES = (
    *release.PUBLICATION_SOURCES,
    "view/controls.py",
    "view/scoring.py",
    "view/publish.py",
    "view/testing.py",
)


SOURCES = (*fitting.BASELINE.sources, *PUBLICATION_SOURCES)


@dataclass(frozen=True, slots=True)
class Selection:
    side: int
    series: fitting.Verified[int]

    @property
    def results(self) -> dict[str, tuple[float, str]]:
        return {str(side): result for side, result in self.series.results.items()}

    @property
    def checkpoint(self) -> str:
        return self.series.results[self.side][1]

    def reproduction(self, graph: str, validation: dict[str, object]) -> str:
        # The v1 proof predates accelerator support. Its implicit runtime was
        # host CPU FP32, with the host platform already bound by the audit.
        # A modern run must pass full execution checks before this projection.
        cpu = execution.Record(device="cpu", hardware=platform.machine(), precision="float32")
        histories = []
        for run in self.series.histories.values():
            history = run.copy()
            if history.get("execution") == cpu:
                del history["execution"]
            histories.append(history)
        return artifact.digest(
            {
                "sha256": graph,
                "audit": self.series.splits,
                "training": histories,
                "validation": {k: v for k, v in validation.items() if k != "audit_sha256"},
            }
        )


def select(
    root: Path, audit_bytes: bytes, training: dict[int, bytes], *, published: bool = False
) -> Selection:
    """Reconstruct the first minimum for each fit, then select by loss and resolution."""
    series = fitting.BASELINE.verify(root, audit_bytes, training, published=published)
    best = min(series.results, key=lambda s: (series.results[s][0], s))
    return Selection(best, series)


@dataclass(frozen=True)
class Reviewed:
    side: int
    checkpoint: str
    temperatures: list[float]
    control_cutoffs: dict[str, float]

    def load(self, root: Path) -> model.Screen:
        net = fitting.BASELINE.load(root, self.side, self.checkpoint)
        return model.Screen(net, self.temperatures).eval()


def stress_tests(
    screen: model.Screen,
    fields: Tensor,
    labels: scoring.Labels,
    original: scoring.Choices,
    rules: contract.Thresholds,
) -> dict[str, dict[str, object]]:
    """Repeat decisions on modified calibration fields without changing the operating point."""

    def predict(batch: Tensor) -> scoring.Choices:
        logits = fitting.logits(screen.classifier, batch)
        scores = (logits / screen.temperatures).sigmoid().numpy()
        return scoring.decisions(scores, rules)

    masked = fields.clone()
    model.clear_corners_(masked)
    choices = predict(masked)
    # Projection is unchanged by rotating an image. The quality model still
    # needs the original presentation, which this screen cannot guarantee.
    pa = contract.Decision.PA
    accepted = fields[(labels == Label.PA) & (original == pa)]

    def retained(batch: Tensor) -> int:
        return int((predict(batch) == pa).sum()) if len(batch) else 0

    return {
        "masked_corners": {
            "changed": int((choices != original).sum()),
            "decisions": scoring.counts(labels, choices),
        },
        "orientation": {
            "accepted_pa": len(accepted),
            "clockwise": retained(accepted.rot90(-1, (-2, -1))),
            "upside_down": retained(accepted.flip((-2, -1))),
            "mirrored": retained(accepted.flip((-1,))),
        },
    }


def freeze(root: Path) -> dict[str, object]:
    destination = root / "view-frozen.json"
    if destination.exists(follow_symlinks=False):
        raise FileExistsError
    fitting.CONFIG.configure_cpu()
    audit, training = cohort.audit_bytes(root), fitting.BASELINE.read(root)
    selected = select(root, audit, training)
    net = fitting.BASELINE.load(root, selected.side, selected.checkpoint)
    x, y = cohort.development(root, Part.CALIBRATE, audit=selected.series.audit)
    logits = fitting.logits(net, x)
    temp = scoring.temperatures(logits, y)
    screen = model.Screen(net, temp).eval()
    scores = (logits / screen.temperatures).sigmoid().numpy()
    labels = y.numpy()
    rules = scoring.calibrate(scores, labels)
    decisions = scoring.decisions(scores, rules)
    validation: dict[str, object] = {
        "audit_sha256": selected.series.audit_sha256,
        "selection": selected.results,
        "side": selected.side,
        "temperatures": temp,
        "thresholds": asdict(rules),
        "control_cutoffs": controls.calibrate(root, x, labels, scores, audit=selected.series.audit),
        "before": scoring.calibration(labels, logits.sigmoid().numpy()),
        "after": scoring.calibration(labels, scores),
        "decisions": scoring.counts(labels, decisions),
        **stress_tests(screen, x, labels, decisions, rules),
    }
    graph = release.export(screen, output_name="probabilities", shape=contract.OUTPUT_SHAPE)
    export = contract.load().export
    if not 0 < len(graph) <= export.max_model_bytes:
        raise PipelineError(Reason.GRAPH_SIZE)
    graph_sha256 = sha256(graph).hexdigest()
    record = {
        "sha256": graph_sha256,
        "validation_sha256": artifact.digest(validation),
        "validation": validation,
        "training": selected.series.training_sha256,
        "code": fit.provenance(SOURCES),
        "environment": fit.environment(),
    }
    frozen = artifact.json_bytes(record)
    artifact.publish_pair(root / export.filename, graph, destination, frozen)
    return {
        "sha256": record["sha256"],
        "bytes": len(graph),
        "validation_sha256": record["validation_sha256"],
        "published_records_sha256": artifact.records_digest(frozen, *training.values(), audit),
        "reproduction_sha256": selected.reproduction(graph_sha256, validation),
        "validation": validation,
    }


def reviewed(root: Path, pin: contract.ViewContract, *, require_current: bool = False) -> Reviewed:
    if pin.profile.version != "v1":
        raise PipelineError(Reason.INVALID_CONTRACT)
    blob = artifact.read_file(root / "view-frozen.json")
    record = json_object(blob, Reason.FROZEN_RUN_CHANGED)
    training = fitting.BASELINE.read(root)
    audit = cohort.audit_bytes(root)
    identity = artifact.records_digest(blob, *training.values(), audit)
    published = identity == pin.published_records_sha256
    if not published and record.get("code") != fit.provenance(SOURCES):
        raise PipelineError(Reason.SOURCES_CHANGED)
    selected = select(root, audit, training, published=published)
    # Substituting a historical audit digest is valid only for generated checks.
    if require_current and (
        published or selected.series.audit_sha256 != pin.published_audit_sha256
    ):
        raise PipelineError(Reason.ARCHIVED_EVALUATION)
    validation = record.get("validation")
    if (
        record.keys()
        != {"sha256", "validation_sha256", "validation", "training", "code", "environment"}
        or record["training"] != selected.series.training_sha256
        or record["environment"] != fit.environment()
        or record["sha256"] != pin.export.sha256
        or not isinstance(validation, dict)
        or validation.get("audit_sha256") != selected.series.audit_sha256
        or record["validation_sha256"] != artifact.digest(validation)
        or validation.get("thresholds") != asdict(pin.thresholds)
        or type(validation.get("side")) is not int
        or validation["side"] != selected.side
        or artifact.digest(validation.get("selection")) != artifact.digest(selected.results)
    ):
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    # Retain the original validation pin even in a replay. Its only source-
    # dependent field references the original audit bytes. The independent
    # reproduction digest binds every split, history and decision in both runs.
    original = validation | {"audit_sha256": pin.published_audit_sha256}
    if (
        (published and selected.series.audit_sha256 != pin.published_audit_sha256)
        or artifact.digest(original) != pin.validation_sha256
        or selected.reproduction(pin.export.sha256, validation) != pin.reproduction_sha256
    ):
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    temperatures = model.checked_temperatures(validation.get("temperatures"))
    cutoffs = controls.checked_cutoffs(validation.get("control_cutoffs"))
    artifact.reviewed_graph(root / pin.export.filename, pin.export)
    return Reviewed(selected.side, selected.checkpoint, temperatures, cutoffs)

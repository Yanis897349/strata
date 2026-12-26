"""Freeze once after selection. A separately reviewed pin authorizes inference."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from torch import Tensor

import artifact
import checkpoint
import fit
import release
from contract import json_object
from errors import PipelineError, Reason
from view import cohort, contract, controls, fitting, model, scoring
from view.sources import Label, Part

SOURCES = (
    *fitting.SOURCES,
    *release.PUBLICATION_SOURCES,
    "view/controls.py",
    "view/scoring.py",
    "view/publish.py",
    "view/testing.py",
)


def records(root: Path) -> dict[int, bytes]:
    return {side: artifact.read_file(root / f"{name}.json") for side, name in fitting.NAMES.items()}


@dataclass(frozen=True, slots=True)
class Selection:
    side: int
    results: dict[str, tuple[float, str]]
    audit_sha256: str
    training_sha256: dict[str, str]
    audit: cohort.Audit
    runs: list[dict[str, object]]

    @property
    def checkpoint(self) -> str:
        return self.results[str(self.side)][1]

    def reproduction(self, graph: str, validation: dict[str, object]) -> str:
        # Only source provenance and the hashes that transitively include it
        # vary across revisions. Check those separately against actual files.
        config = {k: v for k, v in self.audit["settings"].items() if k != "code"}
        return artifact.digest(
            {
                "sha256": graph,
                "audit": self.audit | {"settings": config},
                "training": [
                    {k: v for k, v in run.items() if k not in ("audit", "code", "revision")}
                    for run in self.runs
                ],
                "validation": {k: v for k, v in validation.items() if k != "audit_sha256"},
            }
        )


def select(
    root: Path, audit_bytes: bytes, training: dict[int, bytes], *, published: bool = False
) -> Selection:
    """Reconstruct the first minimum for each fit, then select by loss and resolution."""
    audit = cohort.checked_audit(audit_bytes, published=published)
    audit_sha256 = sha256(audit_bytes).hexdigest()
    runs = {side: json_object(training[side], Reason.TRAINING_RECORD) for side in contract.SIDES}
    checked = fitting.plan(audit_sha256).results(runs, published=published)
    for side, (_, digest) in checked.items():
        checkpoint.verified_bytes(root / f"{fitting.NAMES[side]}.pt", digest)
    results = {str(side): result for side, result in checked.items()}
    hashes = {str(side): sha256(blob).hexdigest() for side, blob in training.items()}
    best = min(checked, key=lambda s: (checked[s][0], s))
    return Selection(best, results, audit_sha256, hashes, audit, list(runs.values()))


@dataclass(frozen=True)
class Reviewed:
    side: int
    checkpoint: str
    temperatures: list[float]
    control_cutoffs: dict[str, float]

    def load(self, root: Path) -> model.Screen:
        net = fitting.load(root, self.side, self.checkpoint)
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
    for r in model.CORNERS:
        for c in model.CORNERS:
            masked[:, :, r, c] = 0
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
    audit, training = cohort.audit_bytes(root), records(root)
    selected = select(root, audit, training)
    net = fitting.load(root, selected.side, selected.checkpoint)
    x, y = cohort.development(root, Part.CALIBRATE)
    logits = fitting.logits(net, x)
    temp = scoring.temperatures(logits, y)
    screen = model.Screen(net, temp).eval()
    scores = (logits / screen.temperatures).sigmoid().numpy()
    labels = y.numpy()
    rules = scoring.calibrate(scores, labels)
    decisions = scoring.decisions(scores, rules)
    validation: dict[str, object] = {
        "audit_sha256": selected.audit_sha256,
        "selection": selected.results,
        "side": selected.side,
        "temperatures": temp,
        "thresholds": asdict(rules),
        "control_cutoffs": controls.calibrate(root, x, labels, scores),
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
        "training": selected.training_sha256,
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
    blob = artifact.read_file(root / "view-frozen.json")
    record = json_object(blob, Reason.FROZEN_RUN_CHANGED)
    training = records(root)
    audit = cohort.audit_bytes(root)
    identity = artifact.records_digest(blob, *training.values(), audit)
    published = identity == pin.published_records_sha256
    if not published and record.get("code") != fit.provenance(SOURCES):
        raise PipelineError(Reason.SOURCES_CHANGED)
    selected = select(root, audit, training, published=published)
    # Substituting a historical audit digest is valid only for generated checks.
    if require_current and (published or selected.audit_sha256 != pin.published_audit_sha256):
        raise PipelineError(Reason.ARCHIVED_EVALUATION)
    validation = record.get("validation")
    if (
        record.keys()
        != {"sha256", "validation_sha256", "validation", "training", "code", "environment"}
        or record["training"] != selected.training_sha256
        or record["environment"] != fit.environment()
        or record["sha256"] != pin.export.sha256
        or not isinstance(validation, dict)
        or validation.get("audit_sha256") != selected.audit_sha256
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
        (published and selected.audit_sha256 != pin.published_audit_sha256)
        or artifact.digest(original) != pin.validation_sha256
        or selected.reproduction(pin.export.sha256, validation) != pin.reproduction_sha256
    ):
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    temperatures = model.checked_temperatures(validation.get("temperatures"))
    cutoffs = controls.checked_cutoffs(validation.get("control_cutoffs"))
    artifact.reviewed_graph(root / pin.export.filename, pin.export)
    return Reviewed(selected.side, selected.checkpoint, temperatures, cutoffs)

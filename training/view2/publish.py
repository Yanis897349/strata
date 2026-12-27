"""Freeze on development data. A checked-in pin is required before running any probe."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import artifact
import fit
import release
from contract import json_object
from errors import PipelineError, Reason
from view import cohort, contract, fitting, model
from view import publish as baseline
from view.sources import Part
from view2 import Arm, development, presentation, selection
from view2.fitting import CANDIDATES

GRAPH = contract.RESEARCH_SPEC.with_suffix(".onnx").name
FROZEN = "view2-frozen.json"
SOURCES = (
    *CANDIDATES.sources,
    *baseline.PUBLICATION_SOURCES,
    "view2/presentation.py",
    "view2/selection.py",
    "view2/publish.py",
)


def reproduction(series: fitting.Verified[Arm], graph: str, validation: dict[str, object]) -> str:
    return artifact.digest(
        {
            "graph": graph,
            "validation": validation,
            "audit": series.splits,
            "fits": series.histories,
        }
    )


def freeze(root: Path) -> dict[str, object]:
    destination = root / FROZEN
    if destination.exists(follow_symlinks=False):
        raise FileExistsError
    fitting.CONFIG.configure_cpu()
    audit, records = cohort.audit_bytes(root), CANDIDATES.read(root)
    series = CANDIDATES.verify(root, audit, records, published=False)
    nets = {key: CANDIDATES.load(root, key, digest) for key, (_, digest) in series.results.items()}
    chosen = selection.select(development.load(root, Part.SELECT, series.audit), nets)
    screen, validation = selection.calibrate(
        development.load(root, Part.CALIBRATE, series.audit), chosen.members, nets, mode=chosen.mode
    )
    validation["presentation_trials"] = chosen.presentations
    validation["selection"] = chosen.trials
    graph = release.export(screen, output_name="probabilities", shape=contract.OUTPUT_SHAPE)
    limit = contract.MAX_MODEL_BYTES
    if not 0 < len(graph) < limit:
        raise PipelineError(Reason.GRAPH_SIZE)
    digest = sha256(graph).hexdigest()
    frozen = artifact.json_bytes(
        {
            "sha256": digest,
            "validation": validation,
            "training": series.training_sha256,
            "audit": series.audit_sha256,
            "environment": fit.environment(),
            "code": fit.provenance(SOURCES),
        }
    )
    candidate = {
        "filename": GRAPH,
        "sha256": digest,
        "max_model_bytes": limit,
        "thresholds": validation["thresholds"],
        "validation_sha256": artifact.digest(validation),
        "published_audit_sha256": series.audit_sha256,
        "published_records_sha256": artifact.records_digest(frozen, *records.values(), audit),
        "reproduction_sha256": reproduction(series, digest, validation),
    }
    artifact.publish_pair(root / GRAPH, graph, destination, frozen)
    return {"candidate": candidate, "bytes": len(graph), "validation": validation}


@dataclass(frozen=True)
class Reviewed:
    audit: cohort.Audit
    checkpoints: dict[Arm, str]
    temperatures: list[float]
    mode: presentation.Mode

    def load(self, root: Path) -> model.Screen:
        nets = [CANDIDATES.load(root, key, digest) for key, digest in self.checkpoints.items()]
        return model.Screen(presentation.classifier(nets, self.mode), self.temperatures).eval()


def reviewed(root: Path, spec: contract.ViewContract, *, evaluation: bool = False) -> Reviewed:
    if spec.profile.version != "v2":
        raise PipelineError(Reason.INVALID_CONTRACT)
    audit, records = cohort.audit_bytes(root), CANDIDATES.read(root)
    frozen = artifact.read_file(root / FROZEN)
    record = json_object(frozen, Reason.FROZEN_RUN_CHANGED)
    exact = (
        artifact.records_digest(frozen, *records.values(), audit) == spec.published_records_sha256
    )
    # Even an exact archived run can only authorize generated checks after
    # source changes. A new external test requires current code and exact records.
    if evaluation and not exact:
        raise PipelineError(Reason.ARCHIVED_EVALUATION)
    historical = exact and not evaluation
    if not historical and record.get("code") != fit.provenance(SOURCES):
        raise PipelineError(Reason.SOURCES_CHANGED)
    series = CANDIDATES.verify(root, audit, records, published=historical)
    validation = record.get("validation")
    if (
        record.keys() != {"sha256", "validation", "training", "audit", "environment", "code"}
        or record["sha256"] != spec.export.sha256
        or record["training"] != series.training_sha256
        or record["environment"] != fit.environment()
        or record["audit"] != series.audit_sha256
        or (exact and series.audit_sha256 != spec.published_audit_sha256)
        or not isinstance(validation, dict)
        or validation.get("thresholds") != asdict(spec.thresholds)
        or artifact.digest(validation) != spec.validation_sha256
        or reproduction(series, spec.export.sha256, validation) != spec.reproduction_sha256
    ):
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    members = validation.get("members")
    if (
        not isinstance(members, list)
        or not members
        or members != [k for k in series.results if k in members]
    ):
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    mode = presentation.checked_mode(validation.get("presentation"), len(members))
    artifact.reviewed_graph(root / GRAPH, spec.export)
    return Reviewed(
        series.audit,
        {key: digest for key, (_, digest) in series.results.items() if key in members},
        model.checked_temperatures(validation.get("temperatures")),
        mode,
    )

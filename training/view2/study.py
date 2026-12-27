"""Authenticate an external comparison without importing training code or opening images."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import artifact
from contract import checked_digest, json_object
from errors import PipelineError, Reason
from view import contract

PIN = Path(__file__).with_name("evaluation.json")
AUDIT = "external-audit.json"
INDEX = "external-groups.npy"
REPORT = "view2-evaluation.json"


@dataclass(frozen=True, slots=True)
class Study:
    baseline: contract.ViewContract
    candidate: contract.ViewContract
    audit_sha256: str
    report_sha256: str | None

    def inputs(self, root: Path) -> tuple[dict[str, object], bytes]:
        raw = artifact.read_file(root / AUDIT)
        if sha256(raw).hexdigest() != self.audit_sha256:
            raise PipelineError(Reason.INVALID_COHORT)
        audit = json_object(raw, Reason.INVALID_COHORT)
        settings = audit.get("settings")
        if (
            not isinstance(settings, dict)
            or settings.get("development") != self.candidate.published_audit_sha256
        ):
            raise PipelineError(Reason.INVALID_COHORT)
        index = artifact.read_file(root / INDEX)
        if sha256(index).hexdigest() != audit.get("index"):
            raise PipelineError(Reason.INVALID_GROUPS)
        return audit, index


def reviewed() -> Study:
    """Bind each graph and its decision rules to the bytes used for this study."""
    baseline = contract.load()
    candidate = contract.load(contract.RESEARCH_SPEC)
    fields = json_object(PIN.read_bytes(), Reason.INVALID_CONTRACT)
    if (
        baseline.profile.version != "v1"
        or candidate.profile.version != "v2"
        or baseline.export.sha256 == candidate.export.sha256
        or fields.keys()
        != {
            "audit_sha256",
            "baseline_contract_sha256",
            "candidate_contract_sha256",
            "report_sha256",
        }
        or fields["baseline_contract_sha256"] != baseline.export.source_sha256.hex()
        or fields["candidate_contract_sha256"] != candidate.export.source_sha256.hex()
    ):
        raise PipelineError(Reason.INVALID_CONTRACT)
    report = fields["report_sha256"]
    return Study(
        baseline,
        candidate,
        checked_digest(fields["audit_sha256"]),
        None if report is None else checked_digest(report),
    )


def verify_report(root: Path) -> str:
    """Read only the pinned report, external audit and group index, never make predictions."""
    study = reviewed()
    if study.report_sha256 is None:
        raise PipelineError(Reason.INVALID_CONTRACT)
    raw = artifact.read_file(root / REPORT)
    if sha256(raw).hexdigest() != study.report_sha256:
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    report = json_object(raw, Reason.FROZEN_RUN_CHANGED)
    generated = report.get("generated")
    if report.get("audit_sha256") != study.audit_sha256 or not isinstance(generated, dict):
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    for key, pin in (("v1", study.baseline), ("v2", study.candidate)):
        entry = generated.get(key)
        if not isinstance(entry, dict) or entry.get("sha256") != pin.export.sha256:
            raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    study.inputs(root)
    return "Verified the sealed v1/v2 report, model contracts, input audit and group index."

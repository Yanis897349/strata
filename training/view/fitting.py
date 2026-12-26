"""Compare two spatial resolutions with identical initialization and data order."""

from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch
from torch import Tensor

import artifact
import fit
from contract import checked_digest
from errors import PipelineError, Reason
from view import cohort, model
from view.contract import HEADS
from view.sources import Part

CONFIG = fit.Config(seed=3097, epochs=30, batch=96, learning_rate=0.002, weight_decay=0.005)
SOURCES = (*cohort.SOURCES, "view/contract.py", "view/model.py", "view/fitting.py")


def signature(side: int, audit_sha256: str) -> dict[str, object]:
    return {
        "side": side,
        "config": asdict(CONFIG),
        "audit": audit_sha256,
        "code": fit.provenance(SOURCES),
        "environment": fit.environment(),
    }


def train(
    root: Path, side: int, *, report: Callable[[fit.CheckpointProgress], None] | None = None
) -> dict[str, object]:
    fit.configure(CONFIG)
    classifier = model.Classifier(side).to(memory_format=torch.channels_last)
    record = signature(side, sha256(cohort.audit_bytes(root)).hexdigest())
    record["revision"] = fit.revision()
    checkpoint = root / f"view-{side}.pt"
    if checkpoint.exists(follow_symlinks=False):
        raise PipelineError(Reason.CHECKPOINT_EXISTS)
    training = model.training_examples(cohort.development(root, Part.TRAIN))
    x, y = cohort.development(root, Part.SELECT)
    resume = checkpoint.with_suffix(".resume.pt")
    weights, selected, history = fit.optimize(
        classifier,
        CONFIG,
        training,
        (x, model.targets(y)),
        resume,
        sha256(artifact.json_bytes(record)).hexdigest(),
        transform=model.augment,
        criterion=model.loss,
        metric=model.loss,
        on_checkpoint=report,
    )
    buf = BytesIO()
    torch.save(weights, buf)
    payload = buf.getvalue()
    record.update(
        history=history, selected_epoch=selected, checkpoint_sha256=sha256(payload).hexdigest()
    )
    artifact.publish_pair(
        checkpoint.with_suffix(".json"), artifact.json_bytes(record), checkpoint, payload
    )
    resume.unlink(missing_ok=True)
    return {"side": side, "epoch": selected, "selection_loss": history[selected - 1][1]}


def candidate(
    root: Path, side: int, record: dict[str, object], audit_sha256: str, *, published: bool
) -> tuple[float, str]:
    expected = signature(side, audit_sha256)
    if published:
        expected["code"] = record.get("code")
    if artifact.digest({key: record.get(key) for key in expected}) != artifact.digest(expected):
        raise PipelineError(Reason.CHANGED_CONFIG)
    revision = record.get("revision")
    if record.keys() != expected.keys() | {
        "revision",
        "history",
        "selected_epoch",
        "checkpoint_sha256",
    } or (revision is not None and not isinstance(revision, str)):
        raise PipelineError(Reason.TRAINING_RECORD)
    history, selected = fit.checked_history(
        record.get("history"), record.get("selected_epoch"), CONFIG.epochs, Reason.TRAINING_RECORD
    )
    if len(history) != CONFIG.epochs:
        raise PipelineError(Reason.TRAINING_RECORD)
    digest = checked_digest(record.get("checkpoint_sha256"), Reason.TRAINING_RECORD)
    if sha256(artifact.read_file(root / f"view-{side}.pt")).hexdigest() != digest:
        raise PipelineError(Reason.CHECKPOINT_CHANGED)
    return history[selected - 1][1], digest


def load(root: Path, side: int, digest: str) -> model.Classifier:
    classifier = model.Classifier(side)
    payload = artifact.read_file(root / f"view-{side}.pt")
    if sha256(payload).hexdigest() != digest:
        raise PipelineError(Reason.CHECKPOINT_CHANGED)
    raw = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    classifier.load_state_dict(fit.checked_weights(classifier, raw, Reason.CHECKPOINT_CHANGED))
    return classifier.eval()


@torch.no_grad()
def logits(net: model.Classifier, fields: Tensor) -> Tensor:
    if net.training:
        raise PipelineError(Reason.TRAINING_MODE)
    cohort.check_fields(fields)
    result = torch.cat([net(x) for x in torch.split(fields, CONFIG.batch)])
    if (
        result.shape != (len(fields), len(HEADS))
        or result.dtype != torch.float32
        or not result.isfinite().all()
    ):
        raise PipelineError(Reason.INVALID_MODEL_OUTPUT)
    return result

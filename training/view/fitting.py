"""Compare two spatial resolutions with identical initialization and data order."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor

import checkpoint
import execution
import fit
from errors import PipelineError, Reason
from view import cohort, model
from view.contract import HEADS, SIDES
from view.sources import Part

CONFIG = execution.Config(seed=3097, epochs=30, batch=96, weight_decay=0.005)
SOURCES = (*cohort.SOURCES, "view/contract.py", "view/model.py", "view/fitting.py")
NAMES = {side: f"view-{side}" for side in SIDES}


def plan(audit_sha256: str) -> checkpoint.Plan[int]:
    return checkpoint.Plan(
        names=NAMES,
        selector="side",
        config=CONFIG,
        provenance={
            "audit": audit_sha256,
            "code": fit.provenance(SOURCES),
            "environment": fit.environment(),
        },
    )


def train(
    root: Path,
    side: int,
    *,
    device: torch.device,
    report: Callable[[fit.CheckpointProgress], None] | None = None,
) -> dict[str, object]:
    audit = sha256(cohort.audit_bytes(root)).hexdigest()
    with plan(audit).begin(root, side, device) as trial:
        with device:
            classifier = model.Classifier(side)
        training = model.training_examples(cohort.development(root, Part.TRAIN), device=device)
        x, y = cohort.development(root, Part.SELECT)
        x, y = x.to(device), model.targets(y, device=device)
        result = fit.optimize(
            classifier,
            training,
            (x, y),
            trial,
            transform=model.augment,
            criterion=model.loss,
            metric=model.loss,
            on_checkpoint=report,
        )
        trial.publish(result)
        return {
            "side": side,
            "epoch": result.selected,
            "selection_loss": result.history[result.selected - 1][1],
        }


def load(root: Path, side: int, digest: str) -> model.Classifier:
    with execution.CPU:
        classifier = model.Classifier(side)
        checkpoint.load(classifier, root / f"{NAMES[side]}.pt", digest)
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

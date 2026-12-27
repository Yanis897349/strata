"""Matched MPS fits. Vary simulated acquisition and resolution, holding RNG draws fixed."""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

import fit
from errors import PipelineError, Reason
from view import cohort, fitting, model
from view.contract import HEADS
from view.sources import Part
from view2 import ARMS, Arm, development

CANDIDATES = fitting.Series[Arm](
    selector="candidate",
    prefix="view2",
    sides={arm: 64 if arm == "compact" else 128 for arm in ARMS},
    inputs=development.INPUTS,
    modules=("view2/fitting.py",),
)


def augment(x: Tensor, y: Tensor, *, simulate: bool, paired: bool = False) -> fit.Tensors:
    if paired and not simulate:
        raise PipelineError(Reason.TRAINING_CONFIG)
    x, y = model.augment(x, y)
    # Draw in the control arm too, so even next epoch's permutation is paired.
    draws = torch.rand(10, len(x), 1, 1, 1, device=x.device)
    if not simulate:
        return x, y
    first = x
    # Blur or sharpen, vary exposure and add a mild illumination gradient.
    # Keep the original polarity. Only the acquisition changes, never the label.
    blur = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    x = x + (1.6 * draws[0] - 0.8) * (x - blur)
    axis = torch.linspace(-1, 1, cohort.SIDE, device=x.device)
    shade = (draws[1] - 0.5) * axis + (draws[2] - 0.5) * axis[:, None]
    x = (x - 0.5) * (0.75 + 0.75 * draws[3]) + 0.36 + 0.28 * draws[4] + 0.12 * shade
    # Independent collimation on each edge, from none through about 9%.
    left, right, top, bottom = (1.18 - 0.36 * draws[5:9]).unbind()
    mask = (axis < -left) | (axis > right) | (axis[:, None] < -top) | (axis[:, None] > bottom)
    second = torch.where(mask, 0.2 * draws[9], x.clamp(0, 1))
    if paired:
        return torch.cat((first, second)), torch.cat((y, y))
    return second, y


def consistent_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Supervise both presentations and penalize disagreement only for known heads."""
    base = model.loss(logits, target)
    if len(logits) % 2 or not (target[: len(target) // 2] == target[len(target) // 2 :]).all():
        raise PipelineError(Reason.INVALID_COHORT)
    # A soft probability keeps a gradient even for relatively confident examples.
    first, second = (logits / 2).sigmoid().chunk(2)
    known = target[: len(first)] >= 0
    consistency = ((first - second).square() * known).sum() / known.sum().clamp_min(1)
    return base + 2 * consistency


def shifted(fields: Tensor) -> Tensor:
    """One fixed contrast and framing change on selection and calibration images only."""
    changed = ((fields - 0.42) * 1.3 + 0.5).clamp(0, 1).pow(1.35)
    changed[:, :, :6, :] = 0
    changed[:, :, :, -8:] = 0
    model.clear_corners_(changed)
    return changed


def objective(logits: Tensor, target: Tensor, bedside_count: int) -> Tensor:
    """Retain the conditional loss but penalize failure on either AP domain separately."""
    base = model.loss(logits, target)
    pa = HEADS.index("pa")
    if type(bedside_count) is not int or not 0 < bedside_count < len(target):
        raise PipelineError(Reason.INVALID_COHORT)
    negative = target[:-bedside_count, pa] == 0
    if not (negative.any() & (target[-bedside_count:, pa] == 0).all()):
        raise PipelineError(Reason.INVALID_COHORT)
    ap_loss = F.softplus(logits[:, pa])
    nih = (ap_loss[:-bedside_count] * negative).sum() / negative.sum()
    aachen = ap_loss[-bedside_count:].mean()
    return 0.85 * base + 0.15 * torch.maximum(nih, aachen)


def train(
    root: Path,
    key: Arm,
    *,
    device: torch.device,
    report: Callable[[fit.CheckpointProgress], None] | None = None,
) -> dict[str, object]:
    def select_metric(audit: cohort.Audit, labels: Tensor) -> fitting.Loss:
        n = development.bedside_count(audit, Part.SELECT, labels)
        return lambda z, target: objective(z, target, n)

    return CANDIDATES.train(
        root,
        key,
        device=device,
        transform=lambda x, y: augment(
            x, y, simulate=key != "standard", paired=key == "consistent"
        ),
        criterion=consistent_loss if key == "consistent" else model.loss,
        select_metric=select_metric,
        report=report,
    )

"""Conditional chest, frontal and PA logits. A missing reference contributes no loss."""

from functools import cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F

import fit
from contract import fp32
from errors import PipelineError, Reason
from network import block, check_input, standardize
from view import cohort
from view.contract import HEADS, OUTPUT_SHAPE, SIDES
from view.sources import Label

# Each label defines only the conditional heads for which it has a reference.
_REFERENCES = {
    Label.PA: (1, 1, 1),
    Label.AP: (1, 1, 0),
    Label.LATERAL: (1, 0, -1),
    Label.OTHER: (0, -1, -1),
    Label.FRONTAL: (1, 1, -1),
    Label.CHEST: (1, -1, -1),
}
EDGE = cohort.SIDE // 6
CORNERS = (slice(None, EDGE), slice(-EDGE, None))


def clear_corners_(fields: Tensor) -> None:
    """Remove the same four regions in development probes and inference masks."""
    for row in CORNERS:
        for col in CORNERS:
            fields[:, :, row, col] = 0


@cache
def _targets(device: torch.device) -> Tensor:
    return torch.tensor([_REFERENCES[label] for label in Label], dtype=torch.float32, device=device)


def targets(labels: Tensor, *, device: torch.device | None = None) -> Tensor:
    cohort.check_labels(labels)
    if device is not None:
        labels = labels.to(device)
    return _targets(labels.device)[labels]


def loss(logits: Tensor, target: Tensor) -> Tensor:
    if (
        logits.ndim != 2
        or logits.shape[1] != len(HEADS)
        or not len(logits)
        or logits.shape != target.shape
        or logits.dtype != torch.float32
        or target.dtype != torch.float32
        or logits.device != target.device
        or not (
            logits.isfinite().all()
            & (target[:, None] == _targets(target.device)).all(2).any(1).all()
        )
    ):
        raise PipelineError(Reason.INVALID_SCORES)
    # A projection lookup is the hard task. Give it half the weight. Per-class
    # means prevent a majority of frontals hiding errors on lateral and other.
    positive, negative = target == 1, target == 0
    rates = (F.softplus(-logits) * positive).sum(0) / positive.sum(0).clamp_min(1)
    rates += (F.softplus(logits) * negative).sum(0) / negative.sum(0).clamp_min(1)
    return (rates[0] + rates[1] + 2 * rates[2]) / 8


def augment(x: Tensor, y: Tensor) -> fit.Tensors:
    """Small pose and exposure changes preserve the reference projection."""
    n = len(x)
    device = x.device
    angle = (torch.rand(n, device=device) - 0.5) * 0.20
    scale = 0.9 + 0.2 * torch.rand(n, device=device)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    theta = x.new_empty((n, 2, 3))
    a, b = scale * angle.cos(), scale * angle.sin()
    theta[:, 0, 0], theta[:, 0, 1] = a * flip, -b
    theta[:, 1, 0], theta[:, 1, 1] = b * flip, a
    theta[:, :, 2] = (torch.rand(n, 2, device=device) - 0.5) * 0.2
    grid = F.affine_grid(theta, list(x.size()), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    # Randomly occlude corners to reduce dependence on printed markers.
    for r in CORNERS:
        for c in CORNERS:
            patch = x[:, :, r, c]
            patch.masked_fill_(torch.rand(n, 1, 1, 1, device=device) < 0.25, 0)
    x = x.clamp_min(0).pow(0.7 + torch.rand(n, 1, 1, 1, device=device) * 0.6)
    return x + torch.randn_like(x) * 0.012, y


def distractors(count: int, device: torch.device) -> Tensor:
    """Multiscale random textures for outlier exposure, separate from the probe fixtures."""
    fields = []
    for width in (2, 6, 16, cohort.SIDE):
        x = torch.rand(count, 1, width, width, device=device)
        x = F.interpolate(x, size=cohort.SIDE, mode="bilinear", align_corners=False)
        x[::2] = (x[::2] > 0.5).float()
        fields.append(x)
    return torch.cat(fields)


def training_examples(dataset: fit.Tensors, *, device: torch.device) -> fit.Tensors:
    x, y = dataset
    cohort.check_fields(x)
    if y.shape != x.shape[:1]:
        raise PipelineError(Reason.INVALID_COHORT)
    references = targets(y, device=device)
    noise = distractors(max(1, len(y) // 64), device)
    other = _targets(device)[Label.OTHER].expand(len(noise), -1)
    # Copy the host cache straight into its final allocation. Concatenating a
    # device copy with the negatives would briefly duplicate over 2 GiB.
    fields = noise.new_empty((len(x) + len(noise), *x.shape[1:]))
    fields[: len(x)].copy_(x)
    fields[len(x) :].copy_(noise)
    return fields, torch.cat((references, other))


class Classifier(nn.Module):
    def __init__(self, side: int) -> None:
        super().__init__()
        if type(side) is not int or side not in SIDES:
            raise PipelineError(Reason.TRAINING_CONFIG)
        self.side = side
        self.features = nn.Sequential(
            block(1, 12, 2),
            block(12, 20, 2),
            block(20, 32, 2),
            block(32, 48, 2),
            block(48, 80, 2),
            nn.AvgPool2d(2) if side == 128 else nn.Identity(),
            nn.Flatten(),
            nn.Linear(80 * 2 * 2, len(HEADS)),
        )

    def forward(self, field: Tensor) -> Tensor:
        if self.side == 64:
            field = F.avg_pool2d(field, 2)
        logits: Tensor = self.features(standardize(field))
        return logits


def checked_temperatures(value: object) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != len(HEADS)
        or any(
            type(t) is not float or not 0 < t <= torch.finfo(torch.float32).max or fp32(t) == 0
            for t in value
        )
    ):
        raise PipelineError(Reason.INVALID_SCORES)
    return value


class Screen(nn.Module):
    temperatures: Tensor

    def __init__(self, classifier: nn.Module, temperatures: list[float]) -> None:
        super().__init__()
        self.classifier = classifier
        t = torch.tensor(checked_temperatures(temperatures), dtype=torch.float32, device="cpu")
        self.register_buffer("temperatures", t)

    def forward(self, image: Tensor) -> Tensor:
        logits: Tensor = self.classifier(cohort.pool(image))
        return (logits / self.temperatures).sigmoid()

    @torch.no_grad()
    def predict(self, image: Tensor) -> Tensor:
        if self.training:
            raise PipelineError(Reason.TRAINING_MODE)
        check_input(image)
        out: Tensor = self(image)
        if out.shape != OUTPUT_SHAPE or out.dtype != torch.float32 or out.device.type != "cpu":
            raise PipelineError(Reason.INVALID_MODEL_OUTPUT)
        lo, hi = torch.aminmax(out)
        if not (lo >= 0 and hi <= 1):
            raise PipelineError(Reason.INVALID_MODEL_OUTPUT)
        return out

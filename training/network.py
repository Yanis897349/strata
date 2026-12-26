"""Two independently fitted anatomical estimators, one fixed-size inference graph."""

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

import measurements
from contract import CONTRACT, INPUT_SHAPE, OUTPUT_SHAPE, Task
from errors import PipelineError, Reason

FIELD = CONTRACT.side // 2
OFFSET = (CONTRACT.side - FIELD) // 2
BINS = FIELD // 2


def mask_target(masks: NDArray[np.bool_], *, device: torch.device) -> Tensor:
    """Area-average the full-resolution foreground at the output resolution."""
    return F.avg_pool2d(torch.from_numpy(masks).to(device=device, dtype=torch.float32), 4)


def block(size: int, channels: int, stride: int | tuple[int, int] = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(size, channels, 3, stride, 1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(),
        nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(),
    )


class Masks(nn.Module):
    """Full-field lung and ninth posterior rib logits."""

    task: Task = "inspiration"

    def __init__(self) -> None:
        super().__init__()
        self.entry = block(1, 12, 2)
        self.down = nn.ModuleList(
            [block(12, 24, 2), block(24, 40, 2), block(40, 64, 2), block(64, 96, 2)]
        )
        self.up = nn.ModuleList(
            [block(96 + 64, 64), block(64 + 40, 40), block(40 + 24, 24), block(24 + 12, 12)]
        )
        self.out = nn.Conv2d(12, 2, 1)

    def forward(self, image: Tensor) -> Tensor:
        features = [self.entry(image)]
        for layer in self.down:
            features.append(layer(features[-1]))
        x = features.pop()
        for layer in self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = layer(torch.cat((x, features.pop()), 1))
        result: Tensor = self.out(x)
        return result


class Landmarks(nn.Module):
    """Predict three horizontal coordinate distributions without requiring vertical labels."""

    task: Task = "rotation"

    def __init__(self) -> None:
        super().__init__()
        # Preserve horizontal resolution and learn how to combine the eight
        # vertical regions, instead of choosing one maximally active row.
        self.extract = nn.Sequential(
            block(1, 12, 2),
            block(12, 24, 2),
            block(24, 40, 2),
            block(40, 64, (2, 1)),
            block(64, 96, (2, 1)),
        )
        self.classify = nn.Sequential(
            nn.Conv2d(96, 96, (FIELD // 32, 1), bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.Conv2d(96, 64, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 12, 1),
        )

    def forward(self, image: Tensor) -> Tensor:
        # Four two-pixel bins per feature column for each landmark.
        x: Tensor = self.classify(self.extract(image))
        return (
            x.reshape(image.size(0), 3, 4, BINS // 4)
            .transpose(2, 3)
            .reshape(image.size(0), 3, BINS)
        )


def estimator(task: Task) -> Masks | Landmarks:
    match task:
        case "inspiration":
            return Masks()
        case "rotation":
            return Landmarks()


def field(image: Tensor, task: Task) -> Tensor:
    # Both tasks see the same 512-square raster. Only the upper central
    # quarter is needed for the clavicles and spine.
    match task:
        case "inspiration":
            x = F.avg_pool2d(image, 2)
        case "rotation":
            x = image[:, :, :FIELD, OFFSET : OFFSET + FIELD]
    return standardize(x)


def standardize(x: Tensor) -> Tensor:
    # Two spatial reductions keep FP32 roundoff small across backends.
    # A flat 65,536-element reduction produced different landmark positions.
    def mean(plane: Tensor) -> Tensor:
        return plane.mean(3, keepdim=True).mean(2, keepdim=True)

    centered = x - mean(x)
    return centered / (mean(centered.square()) + 1e-4).sqrt()


def check_input(image: Tensor) -> None:
    if image.shape != INPUT_SHAPE or image.dtype != torch.float32 or image.device.type != "cpu":
        raise PipelineError(Reason.INVALID_MODEL_INPUT)
    low, high = torch.aminmax(image)
    if not (low >= 0 and high <= 1):
        raise PipelineError(Reason.INVALID_MODEL_INPUT)


def augment(image: Tensor, target: Tensor, task: Task) -> tuple[Tensor, Tensor]:
    """Joint affine transform. Flip both landmarks and their semantic order."""
    batch = len(image)
    device = image.device
    flip = torch.rand(batch, device=device) < 0.5
    scale = 0.93 + torch.rand(batch, device=device) * 0.14
    shift = (torch.rand(batch, 2, device=device) - 0.5) * 0.2
    theta = image.new_zeros((batch, 2, 3))
    theta[:, 0, 0] = torch.where(flip, -scale, scale)
    theta[:, 1, 1] = scale
    theta[:, :, 2] = shift

    def warp(x: Tensor) -> Tensor:
        grid = F.affine_grid(theta, list(x.size()), align_corners=False)
        return F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    image = warp(image)
    gain = 0.8 + torch.rand(batch, 1, 1, 1, device=device) * 0.4
    image = gain * image + torch.randn_like(image) * 0.03
    if task == "rotation":
        # X values in the original crop are pixel indices, not edge positions.
        half = FIELD // 2
        x = (target + 0.5 - half - shift[:, :1] * half) / theta[:, :1, 0] + (half - 0.5)
        right, left, center = x.unbind(1)
        target = torch.where(flip[:, None], torch.stack((left, right, center), 1), x)
    else:
        target = warp(target)
    return image, target


def bin_centers(logits: Tensor) -> Tensor:
    return torch.arange(BINS, dtype=logits.dtype, device=logits.device) * 2 + 0.5


def positions(logits: Tensor) -> Tensor:
    axis = bin_centers(logits)
    return (logits.softmax(-1) * axis).sum(-1)


def displacement(coords: Tensor) -> Tensor:
    right, left, center = coords.unbind(-1)
    return ((right - center).abs() - (left - center).abs()) * 0.5


def loss(logits: Tensor, target: Tensor, task: Task) -> Tensor:
    if task == "rotation":
        axis = bin_centers(logits)
        distribution = (-0.5 * ((axis - target.unsqueeze(-1)) / 3).square()).softmax(-1)
        heat = -(distribution * logits.log_softmax(-1)).sum(-1).mean()
        predicted = positions(logits)
        location = F.smooth_l1_loss(predicted, target)
        geometry = F.smooth_l1_loss(displacement(predicted), displacement(target), beta=2.0)
        return heat + 0.025 * location + 0.05 * geometry
    p = logits.sigmoid()
    intersection = (p * target).sum((2, 3))
    dice = (2 * intersection + 1) / ((p + target).sum((2, 3)) + 1)
    return 1 - dice.mean() + F.binary_cross_entropy_with_logits(logits, target)


def inspiration_values(logits: Tensor) -> Tensor:
    lung, rib = logits.sigmoid().unbind(1)
    # Emphasize the center of the thin rib contours, reducing the contribution
    # of diffuse background activation. This ratio is not a probability.
    weight = rib.square()
    outside = (weight * (1 - lung)).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-6)
    return torch.stack((outside, lung.mean((1, 2)), weight.mean((1, 2))), 1)


def rotation_values(logits: Tensor) -> Tensor:
    right, left, center = positions(logits).unbind(1)
    first, second = (right - center).abs(), (left - center).abs()
    # For any accepted span, the triangle inequality already ensures this
    # lower bound. Avoid amplifying roundoff on near-coincident landmarks.
    alpha = (first - second).abs() / (first + second).clamp_min(
        CONTRACT.clavicle_span[0] * CONTRACT.side
    )
    return torch.stack((alpha, (left - right) / CONTRACT.side), 1)


class Quality(nn.Module):
    cutoff: Tensor

    def __init__(self, inspiration: Masks, rotation: Landmarks, cutoff: float) -> None:
        super().__init__()
        self.inspiration = inspiration
        self.rotation = rotation
        self.register_buffer("cutoff", torch.tensor([[cutoff]], dtype=torch.float32))

    @torch.no_grad()
    def measure_one(self, image: Tensor) -> measurements.Values:
        """Run CPU inference and validate the full batch before selecting its only row."""
        if self.training:
            raise PipelineError(Reason.TRAINING_MODE)
        check_input(image)
        output: Tensor = self(image)
        if (
            output.shape != OUTPUT_SHAPE
            or output.dtype != torch.float32
            or output.device.type != "cpu"
        ):
            raise PipelineError(Reason.INVALID_MEASUREMENTS)
        batch: measurements.Values = output.numpy()
        measurements.interpret(batch)
        row: measurements.Values = batch[0]
        return row

    def forward(self, image: Tensor) -> Tensor:
        masks = self.inspiration(field(image, "inspiration"))
        landmarks = self.rotation(field(image, "rotation"))
        return torch.cat(
            (
                inspiration_values(masks),
                rotation_values(landmarks),
                self.cutoff.expand(image.size(0), 1),
            ),
            1,
        )

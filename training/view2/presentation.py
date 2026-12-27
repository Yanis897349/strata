"""Inference presentations and the logit reductions shared by selection and export."""

from enum import StrEnum

import torch
from torch import Tensor, nn

from errors import PipelineError, Reason
from view import cohort, model

# Four independent sets of weights exceed the 2 MiB graph budget.
MAX_MEMBERS = 3


class Mode(StrEnum):
    SINGLE = "single"
    MIRROR = "mirror"
    CORNERS = "corners"
    FOUR = "four"


def checked_mode(value: object, members: int) -> Mode:
    if (
        not isinstance(value, str)
        or value not in Mode
        or not 1 <= members <= MAX_MEMBERS
        or (members != 1 and value != Mode.SINGLE)
    ):
        raise PipelineError(Reason.INVALID_CONTRACT)
    return Mode(value)


def mean_logits(outputs: list[Tensor]) -> Tensor:
    result = outputs[0]
    for output in outputs[1:]:
        result = result + output
    return result / len(outputs)


class MeanLogits(nn.Module):
    """Fuse selected networks before fitting a single temperature per head."""

    def __init__(self, members: list[model.Classifier]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, field: Tensor) -> Tensor:
        return mean_logits([net(field) for net in self.members])


class Averaged(nn.Module):
    """Run the same weights on the pooled field and average logits before scaling."""

    visible: Tensor

    def __init__(self, net: model.Classifier, mode: Mode) -> None:
        super().__init__()
        self.net = net
        self.mode = mode.value
        mask = torch.ones(1, 1, cohort.SIDE, cohort.SIDE, dtype=torch.float32, device="cpu")
        model.clear_corners_(mask)
        self.register_buffer("visible", mask)

    def forward(self, field: Tensor) -> Tensor:
        first: Tensor = self.net(field)
        if self.mode == Mode.CORNERS.value:
            cleared: Tensor = self.net(field * self.visible)
            return (first + cleared) / 2
        second: Tensor = self.net(field.flip(-1))
        if self.mode == Mode.MIRROR.value:
            return (first + second) / 2
        # Pair each field with its mirror before adding the two sums. Mirroring
        # the input then exchanges operands without changing FP32 grouping.
        masked = field * self.visible
        third: Tensor = self.net(masked)
        fourth: Tensor = self.net(masked.flip(-1))
        return ((first + second) + (third + fourth)) / 4


def classifier(nets: list[model.Classifier], mode: Mode) -> nn.Module:
    choice = checked_mode(mode, len(nets))
    if choice is Mode.SINGLE:
        return MeanLogits(nets).eval()
    return Averaged(nets[0], choice).eval()

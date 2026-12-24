"""Interpret the six FP32 graph outputs in their declared order."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from contract import CONTRACT, OUTPUT_SHAPE, TASKS, Task
from errors import PipelineError, Reason

type Values = NDArray[np.float32]


def within(x: Values, limits: tuple[float, float]) -> NDArray[np.bool_]:
    lo, hi = limits
    return (lo <= x) & (x <= hi)


class Prediction(NamedTuple):
    scores: Values
    eligible: NDArray[np.bool_]
    cutoff: Values | float

    def decisions(self) -> NDArray[np.int8]:
        """Each check can abstain independently. -1 means inconclusive."""
        return np.where(self.eligible, self.scores >= self.cutoff, -1).astype(np.int8)


def interpret(outputs: Values) -> dict[Task, Prediction]:
    # Widening an FP32 value to FP64 changes comparisons at inclusive cutoffs.
    if outputs.ndim != 2 or outputs.shape[1] != OUTPUT_SHAPE[1] or not outputs.size:
        raise PipelineError(Reason.MEASUREMENT_SHAPE)
    if outputs.dtype != np.float32:
        raise PipelineError(Reason.INVALID_MEASUREMENTS)
    outside, lung, rib, alpha, span, cutoff = outputs.T
    if not (
        all(within(column, (0, 1)).all() for column in (outside, lung, rib, alpha))
        and within(span, (-1, 1)).all()
        and np.all((cutoff > 0) & (cutoff < 1))
    ):
        raise PipelineError(Reason.INVALID_MODEL_OUTPUT)
    masks = within(lung, CONTRACT.lung_mean) & within(rib, CONTRACT.rib_energy)
    landmarks = within(span, CONTRACT.clavicle_span)
    return {
        "inspiration": Prediction(outside, masks, cutoff),
        "rotation": Prediction(alpha, landmarks, CONTRACT.rotation_cutoff),
    }


def signals(outputs: Values) -> NDArray[np.int8]:
    predictions = interpret(outputs)
    return np.stack([predictions[task].decisions() for task in TASKS], axis=1)

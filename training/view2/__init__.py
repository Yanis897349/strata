"""Development and institution-level evaluation of Strata View v2."""

from typing import Literal, get_args

# This order is part of the records digest.
Arm = Literal["standard", "augmented", "compact", "consistent"]
ARMS: tuple[Arm, ...] = get_args(Arm)

PA_FLOOR_PERCENT = 80

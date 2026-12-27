"""Choose a training device and enforce the recorded numerical policy."""

import math
import os
import platform
import re
import warnings
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Literal, TypedDict

import torch
from torch import Tensor

from contract import DeviceChoice
from errors import PipelineError, Reason

CPU = torch.device("cpu")
MPS = torch.device("mps:0")
CUDA = torch.device("cuda:0")
DEVICES = (CPU, MPS, CUDA)
# cuBLAS expresses workspace allocations as :size_in_KiB:count.
WORKSPACE_KIB, WORKSPACES = 4096, 8
WORKSPACE = f":{WORKSPACE_KIB}:{WORKSPACES}"


class Record(TypedDict):
    device: str
    hardware: str
    precision: Literal["float32"]


def select(choice: DeviceChoice) -> torch.device:
    if choice == "cpu":
        return CPU
    if choice in ("auto", "mps"):
        if (
            platform.system() == "Darwin"
            and platform.machine() == "arm64"
            and torch.backends.mps.is_available()
        ):
            return MPS
        if choice == "mps":
            raise PipelineError(Reason.MPS_UNAVAILABLE)
    if choice in ("auto", "cuda"):
        # ROCm uses the same torch.cuda namespace.
        if torch.version.cuda is not None and torch.cuda.is_available():
            return CUDA
        raise PipelineError(Reason.NO_GPU if choice == "auto" else Reason.CUDA_UNAVAILABLE)
    raise PipelineError(Reason.TRAINING_CONFIG)


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    seed: int
    epochs: int
    batch: int
    learning_rate: float = 0.002
    weight_decay: float
    threads: int = 4

    def __post_init__(self) -> None:
        if (
            type(self.seed) is not int
            or not -(2**63) <= self.seed < 2**64
            or any(type(n) is not int or n < 1 for n in (self.epochs, self.batch, self.threads))
            or any(
                type(rate) not in (int, float) or not math.isfinite(rate)
                for rate in (self.learning_rate, self.weight_decay)
            )
            or self.learning_rate <= 0
            or self.weight_decay < 0
        ):
            raise PipelineError(Reason.TRAINING_CONFIG)

    def configure_cpu(self) -> None:
        """Set the CPU policy shared by training and the export reference."""
        if torch.get_default_dtype() != torch.float32 or torch.is_autocast_enabled("cpu"):
            raise PipelineError(Reason.TRAINING_PRECISION)
        torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(mode=True, warn_only=False)
        # torch.manual_seed touches every accelerator, even in a CPU reference run.
        torch.default_generator.manual_seed(self.seed)


@contextmanager
def _mps_policy() -> Iterator[None]:
    # In the pinned macOS wheel even PREFER_METAL=0 changes the fit. Never
    # clear a switch in-process because the backend may have read it already.
    if (
        "PYTORCH_MPS_PREFER_METAL" in os.environ
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
        or os.environ.get("PYTORCH_MPS_FAST_MATH", "0") != "0"
    ):
        raise PipelineError(Reason.MPS_OPTIONS)
    # PyTorch normally warns just once per process. A prior fallback outside
    # this fit must not silence later dispatches to the CPU.
    fallback = r".*MPS.*fall back.*CPU"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=fallback, category=UserWarning)
        previous = torch.is_warn_always_enabled()
        try:
            torch.set_warn_always(True)
            yield
        except UserWarning as error:
            if not re.match(fallback, str(error), re.IGNORECASE):
                raise
            raise PipelineError(Reason.MPS_FALLBACK) from error
        finally:
            torch.set_warn_always(previous)


@contextmanager
def _cuda_policy() -> Iterator[None]:
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if (
        workspace not in (None, WORKSPACE)
        or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0"
    ):
        raise PipelineError(Reason.CUDA_OPTIONS)
    cudnn = torch.backends.cudnn
    matmul = torch.backends.cuda.matmul
    benchmark, deterministic = cudnn.benchmark, cudnn.deterministic
    conv_precision, matmul_precision = cudnn.fp32_precision, matmul.fp32_precision
    try:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = WORKSPACE
        cudnn.benchmark = False
        cudnn.deterministic = True
        matmul.fp32_precision = "ieee"
        cudnn.fp32_precision = "ieee"
        # Per-operator overrides and a previously initialized cuBLAS pool can
        # take precedence over these settings. Check the effective values.
        # PyTorch exposes conv on its runtime module proxy.
        conv = getattr(cudnn, "conv", None)
        if conv is None or conv.fp32_precision != "ieee" or matmul.fp32_precision != "ieee":
            raise PipelineError(Reason.TRAINING_PRECISION)
        if torch.backends.cuda.cublas_workspace_size() != WORKSPACE_KIB * 1024 * WORKSPACES:
            raise PipelineError(Reason.CUDA_OPTIONS)
        yield
    finally:
        if workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        # torch.export reads the original cuDNN flags even for CPU graphs.
        cudnn.fp32_precision = conv_precision
        matmul.fp32_precision = matmul_precision
        cudnn.benchmark = benchmark
        cudnn.deterministic = deterministic


@contextmanager
def training(device: torch.device, config: Config) -> Iterator[Record]:
    """Apply the policy before model initialization or drawing any samples."""
    if device not in DEVICES:
        raise PipelineError(Reason.TRAINING_CONFIG)
    if device != CPU and torch.is_autocast_enabled(device.type):
        raise PipelineError(Reason.TRAINING_PRECISION)
    with ExitStack() as policy:
        if device == MPS:
            policy.enter_context(_mps_policy())
            torch.mps.manual_seed(config.seed)
            hardware = (
                f"{torch.backends.mps.get_name()} ({torch.backends.mps.get_core_count()} cores)"
            )
        elif device == CUDA:
            policy.enter_context(_cuda_policy())
            # Only this card participates in the fit and has an RNG checkpoint.
            policy.enter_context(torch.cuda.device(device))
            torch.cuda.manual_seed(config.seed)
            major, minor = torch.cuda.get_device_capability(device)
            cudnn_version: Callable[[], int | None] = torch.backends.cudnn.version
            hardware = (
                f"{torch.cuda.get_device_name(device)} (SM {major}.{minor}, "
                f"CUDA {torch.version.cuda}, cuDNN {cudnn_version()})"
            )
        else:
            hardware = platform.machine()
        config.configure_cpu()
        yield Record(device=str(device), hardware=hardware, precision="float32")


def checked_record(value: object) -> Record:
    """Validate provenance on a CPU-only host without querying accelerators."""
    if not isinstance(value, dict) or value.keys() != Record.__required_keys__:
        raise PipelineError(Reason.TRAINING_RECORD)
    device, hardware = value["device"], value["hardware"]
    if (
        device not in tuple(map(str, DEVICES))
        or not isinstance(hardware, str)
        or not hardware.strip()
        or value["precision"] != "float32"
    ):
        raise PipelineError(Reason.TRAINING_RECORD)
    return Record(device=device, hardware=hardware, precision="float32")


def rng_state(device: torch.device) -> dict[str, Tensor]:
    states = {"cpu": torch.get_rng_state()}
    if device == MPS:
        states["mps"] = torch.mps.get_rng_state()
    elif device == CUDA:
        states["cuda"] = torch.cuda.get_rng_state(device)
    elif device != CPU:
        raise PipelineError(Reason.TRAINING_CONFIG)
    return states


def restore_rng(device: torch.device, saved: object) -> None:
    expected = rng_state(device)
    if not isinstance(saved, dict) or saved.keys() != expected.keys():
        raise PipelineError(Reason.INVALID_RESUME)
    for key, template in expected.items():
        state = saved[key]
        if (
            not isinstance(state, Tensor)
            or state.device != CPU
            or state.dtype != torch.uint8
            or state.shape != template.shape
            or not state.is_contiguous()
        ):
            raise PipelineError(Reason.INVALID_RESUME)
    try:
        # Validate both streams on independent generators before changing either
        # live stream. The initialized CPU generator holds the normalized run seed.
        for key, state in saved.items():
            generator = torch.Generator(device=CPU if key == "cpu" else device)
            generator.set_state(state)
            if generator.initial_seed() != torch.initial_seed():
                raise PipelineError(Reason.INVALID_RESUME)
        torch.set_rng_state(saved["cpu"])
        if device == MPS:
            torch.mps.set_rng_state(saved["mps"])
        elif device == CUDA:
            torch.cuda.set_rng_state(saved["cuda"], device)
    except RuntimeError as error:
        raise PipelineError(Reason.INVALID_RESUME) from error

"""Fit using development cases only. All artifacts are private to the run."""

import math
import platform
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

import artifact
import data
import preprocess
from contract import IMAGE_RULES_FILE, SPEC, Task
from errors import PipelineError, Reason
from network import (
    OFFSET,
    Landmarks,
    Masks,
    augment,
    estimator,
    field,
    loss,
    mask_target,
    positions,
)

SOURCES = (
    "errors.py",
    "artifact.py",
    "acquire.py",
    "contract.py",
    SPEC.name,
    IMAGE_RULES_FILE,
    "data.py",
    "preprocess.py",
    "measurements.py",
    "network.py",
    "fit.py",
    "run.py",
    "requirements.txt",
)
type Tensors = tuple[Tensor, Tensor]
type Weights = dict[str, Tensor]
type History = list[list[float]]


@dataclass(frozen=True)
class Config:
    seed: int = 2401
    epochs: int = 80
    batch: int = 8
    learning_rate: float = 0.002
    weight_decay: float = 0.001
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


def configure(config: Config) -> None:
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(mode=True)
    torch.manual_seed(config.seed)


def development(root: Path, task: Task, rows: list[data.Sample]) -> Tensors:
    if not rows:
        raise PipelineError(Reason.EMPTY_PARTITION)
    with ZipFile(root / data.RELEASES[task].name) as archive:
        images, targets = [], []
        for sample in rows:
            if sample.task != task or sample.split not in ("train", "validation"):
                raise PipelineError(Reason.NON_DEVELOPMENT_DATA)
            pixels = preprocess.decode(archive.read(sample.member), sample.split)
            image = torch.from_numpy(preprocess.normalize(pixels))[None, None]
            images.append(field(image, task)[0])
            if task == "rotation":
                targets.append(torch.tensor(sample.landmarks, dtype=torch.float32) - OFFSET)
            else:
                targets.append(mask_target(data.masks(archive, sample)))
    return torch.stack(images), torch.stack(targets)


def revision() -> str | None:
    # Source archives and fresh repositories may have no commit. Always bind
    # the actual file hashes, including any local edits, independently of Git.
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except FileNotFoundError, subprocess.CalledProcessError:
        return None


def provenance(files: tuple[str, ...]) -> dict[str, str]:
    here = Path(__file__).parent
    return {name: sha256((here / name).read_bytes()).hexdigest() for name in files}


def releases() -> dict[Task, dict[str, object]]:
    return {k: asdict(v) for k, v in data.RELEASES.items()}


def check_versions(requirements: Path) -> None:
    for pin in requirements.read_text().splitlines():
        name, required = pin.split("==")
        installed = version(name)
        # The official Linux CPU wheel adds this local tag. Retain the full
        # build in the run record so it cannot be mixed with another build.
        if name == "torch":
            installed = installed.removesuffix("+cpu")
        if installed != required:
            raise PipelineError(Reason.DEPENDENCY_VERSION)


def environment() -> dict[str, str]:
    if sys.version_info[:2] != (3, 14):
        raise PipelineError(Reason.PYTHON_VERSION)
    check_versions(Path(__file__).with_name("requirements.txt"))
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
    }


@dataclass(frozen=True, slots=True)
class CheckpointProgress:
    epoch: int
    epochs: int
    loss: float
    validation: float
    best: float
    seconds: float


def checked_history(
    history: object, selected: object, epochs: int, reason: Reason
) -> tuple[History, int]:
    """Both resume and publication select the first minimum validation loss."""
    if (
        type(selected) is not int
        or not isinstance(history, list)
        or not 1 <= selected <= len(history) <= epochs
        or any(
            not isinstance(row, list)
            or len(row) != 2
            or any(type(value) is not float or not math.isfinite(value) for value in row)
            for row in history
        )
        or selected != 1 + min(range(len(history)), key=lambda i: history[i][1])
    ):
        raise PipelineError(reason)
    return history, selected


def checked_weights(model: torch.nn.Module, weights: object, reason: Reason) -> Weights:
    """PyTorch accepts implicit dtype conversion when loading a state dictionary."""
    expected = model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        raise PipelineError(reason)
    for key, template in expected.items():
        value = weights[key]
        if (
            not isinstance(value, Tensor)
            or value.shape != template.shape
            or value.dtype != template.dtype
            or value.device != template.device
            or value.layout != template.layout
            or not torch.isfinite(value).all()
        ):
            raise PipelineError(reason)
    return weights


def train(
    model: Masks | Landmarks,
    config: Config,
    training: Tensors,
    validation: Tensors,
    resume: Path,
    signature: str,
    *,
    on_checkpoint: Callable[[CheckpointProgress], None] | None = None,
) -> tuple[Weights, int, History]:
    for images, targets in (training, validation):
        if images.ndim != 4 or images.shape[1] != 1:
            raise PipelineError(Reason.INVALID_COHORT)
        expected = (
            (3,) if model.task == "rotation" else (2, images.size(2) // 2, images.size(3) // 2)
        )
        if targets.shape[1:] != expected:
            raise PipelineError(Reason.INVALID_COHORT)

    def criterion(output: Tensor, target: Tensor) -> Tensor:
        return loss(output, target, model.task)

    def metric(output: Tensor, target: Tensor) -> Tensor:
        if model.task == "rotation":
            return (positions(output) - target).abs().mean()
        return criterion(output, target)

    return optimize(
        model,
        config,
        training,
        validation,
        resume,
        signature,
        transform=lambda x, y: augment(x, y, model.task),
        criterion=criterion,
        metric=metric,
        on_checkpoint=on_checkpoint,
    )


def _restore_optimizer(
    optimizer: torch.optim.AdamW,
    schedule: torch.optim.lr_scheduler.CosineAnnealingLR,
    saved: object,
    saved_schedule: object,
    epochs: int,
    batches: int,
) -> None:
    # Replay only the LR schedule. With no gradients AdamW leaves parameters
    # untouched. Check the saved settings before PyTorch can overwrite them.
    optimizer.zero_grad(set_to_none=True)
    for _ in range(epochs):
        optimizer.step()
        schedule.step()
    if not isinstance(saved, dict) or not isinstance(saved_schedule, dict):
        raise PipelineError(Reason.INVALID_RESUME)
    expected = optimizer.state_dict()["param_groups"]
    try:
        same_schedule = artifact.digest(saved_schedule) == artifact.digest(schedule.state_dict())
        same_groups = artifact.digest(saved.get("param_groups")) == artifact.digest(expected)
    except (ValueError, TypeError) as error:
        raise PipelineError(Reason.INVALID_RESUME) from error
    if not same_schedule or not same_groups:
        raise PipelineError(Reason.INVALID_RESUME)
    buffers = saved.get("state")
    params = optimizer.param_groups[0]["params"]
    if not isinstance(buffers, dict) or buffers.keys() != set(range(len(params))):
        raise PipelineError(Reason.INVALID_RESUME)
    for index, param in enumerate(params):
        moments = buffers[index]
        if not isinstance(moments, dict) or moments.keys() != {"step", "exp_avg", "exp_avg_sq"}:
            raise PipelineError(Reason.INVALID_RESUME)
        step = moments["step"]
        if (
            not isinstance(step, Tensor)
            or step.ndim != 0
            or step.dtype != torch.float32
            or step.item() != epochs * batches
        ):
            raise PipelineError(Reason.INVALID_RESUME)
        for name in ("exp_avg", "exp_avg_sq"):
            t = moments[name]
            if (
                not isinstance(t, Tensor)
                or t.shape != param.shape
                or t.dtype != param.dtype
                or not torch.isfinite(t).all()
                or (name == "exp_avg_sq" and (t < 0).any())
            ):
                raise PipelineError(Reason.INVALID_RESUME)
    optimizer.load_state_dict(saved)


def optimize(
    model: torch.nn.Module,
    config: Config,
    training: Tensors,
    validation: Tensors,
    resume: Path,
    signature: str,
    *,
    transform: Callable[[Tensor, Tensor], Tensors],
    criterion: Callable[[Tensor, Tensor], Tensor],
    metric: Callable[[Tensor, Tensor], Tensor],
    on_checkpoint: Callable[[CheckpointProgress], None] | None = None,
) -> tuple[Weights, int, History]:
    """One replayable CPU optimizer and checkpoint policy for both graphs."""
    for inputs, labels in (training, validation):
        if (
            inputs.ndim == 0
            or labels.ndim == 0
            or not len(inputs)
            or len(inputs) != len(labels)
            or inputs.dtype != torch.float32
            or labels.dtype != torch.float32
            or inputs.device.type != "cpu"
            or labels.device.type != "cpu"
        ):
            raise PipelineError(Reason.INVALID_COHORT)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    train_x, train_y = training
    valid_x, valid_y = validation
    best = float("inf")
    history: History = []
    checkpoint: Weights = {}
    selected = 0
    if resume.exists(follow_symlinks=False):
        state = torch.load(
            BytesIO(artifact.read_file(resume)), map_location="cpu", weights_only=True
        )
        if not isinstance(state, dict):
            raise PipelineError(Reason.INVALID_RESUME)
        if state.get("signature") != signature:
            raise PipelineError(Reason.CHANGED_CONFIG)
        history, selected = checked_history(
            state.get("history"), state.get("epoch"), config.epochs, Reason.INVALID_RESUME
        )
        rng = state.get("rng")
        if (
            not isinstance(rng, Tensor)
            or rng.dtype != torch.uint8
            or rng.shape != torch.get_rng_state().shape
        ):
            raise PipelineError(Reason.INVALID_RESUME)
        checkpoint = checked_weights(model, state.get("best"), Reason.INVALID_RESUME)
        current = checked_weights(model, state.get("model"), Reason.INVALID_RESUME)
        _restore_optimizer(
            optimizer,
            schedule,
            state.get("optimizer"),
            state.get("schedule"),
            len(history),
            math.ceil(len(train_x) / config.batch),
        )
        try:
            torch.set_rng_state(rng)
        except RuntimeError as error:
            raise PipelineError(Reason.INVALID_RESUME) from error
        model.load_state_dict(current)
        best = history[selected - 1][1]
    start = monotonic()
    for epoch in range(len(history), config.epochs):
        model.train()
        total = 0.0
        for idx in torch.split(torch.randperm(len(train_x)), config.batch):
            x, y = transform(train_x[idx], train_y[idx])
            optimizer.zero_grad(set_to_none=True)
            objective = criterion(model(x), y)
            torch.autograd.backward(objective)
            optimizer.step()
            total += objective.item() * len(idx)
        schedule.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x) for x in torch.split(valid_x, config.batch)])
            value = metric(pred, valid_y).item()
        if not np.isfinite([total, value]).all():
            raise PipelineError(Reason.NONFINITE_TRAINING)
        if value < best:
            checkpoint = deepcopy(model.state_dict())
            best = value
            selected = epoch + 1
        history.append([total / len(train_x), value])
        if epoch == 0 or (epoch + 1) % 5 == 0:
            with TemporaryDirectory(dir=resume.parent) as folder:
                pending = Path(folder) / resume.name
                torch.save(
                    {
                        "signature": signature,
                        "history": history,
                        "best": checkpoint,
                        "epoch": selected,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(),
                        "rng": torch.get_rng_state(),
                    },
                    pending,
                )
                pending.replace(resume)
            if on_checkpoint is not None:
                on_checkpoint(
                    CheckpointProgress(
                        epoch=epoch + 1,
                        epochs=config.epochs,
                        loss=history[-1][0],
                        validation=value,
                        best=best,
                        seconds=monotonic() - start,
                    )
                )
    return checkpoint, selected, history


def fit(
    root: Path,
    task: Task,
    config: Config = Config(),
    *,
    report: Callable[[data.Summary | CheckpointProgress], None] | None = None,
) -> int:
    """Publish the fit and return the selected epoch. Report only aggregate progress."""
    configure(config)
    destination = root / (task + ".pt")
    if destination.exists(follow_symlinks=False):
        raise PipelineError(Reason.CHECKPOINT_EXISTS)
    run_environment = environment()
    rows = data.audit(root).cohorts[task]
    split = data.summary(rows)
    if report is not None:
        report(split)
    train_rows = [s for s in rows if s.split == "train"]
    valid_rows = [s for s in rows if s.split == "validation"]
    training = development(root, task, train_rows)
    validation = development(root, task, valid_rows)
    model = estimator(task).to(memory_format=torch.channels_last)
    record: dict[str, object] = {
        "task": task,
        "split": split,
        "releases": releases(),
        "config": asdict(config),
        **run_environment,
        "revision": revision(),
        "code": provenance(SOURCES),
    }
    resume = destination.with_suffix(".resume.pt")
    signature = sha256(artifact.json_bytes(record)).hexdigest()
    weights, epoch, history = train(
        model, config, training, validation, resume, signature, on_checkpoint=report
    )
    with TemporaryDirectory(dir=root) as folder:
        # The basename is part of the serialized PyTorch archive.
        pending = Path(folder) / destination.with_suffix(".pending.pt").name
        torch.save(weights, pending)
        payload = artifact.read_file(pending)
    record.update(
        selected_epoch=epoch,
        history=history,
        checkpoint_sha256=sha256(payload).hexdigest(),
    )
    artifact.publish_pair(
        destination.with_suffix(".json"), artifact.json_bytes(record), destination, payload
    )
    resume.unlink(missing_ok=True)
    return epoch

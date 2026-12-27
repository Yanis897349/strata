"""Fit using development cases only. All artifacts are private to the run."""

import math
import platform
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import torch
from torch import Tensor

import checkpoint
import data
import execution
import preprocess
from contract import IMAGE_RULES_FILE, SPEC, TASKS, Task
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
    "execution.py",
    "checkpoint.py",
    "fit.py",
    "run.py",
    "requirements.txt",
)
CONFIG = execution.Config(seed=2401, epochs=80, batch=8, weight_decay=0.001)
type Tensors = tuple[Tensor, Tensor]


def development(
    root: Path, task: Task, rows: list[data.Sample], *, device: torch.device
) -> Tensors:
    if not rows:
        raise PipelineError(Reason.EMPTY_PARTITION)
    with data.RELEASES[task].archive().open_zip(root) as archive:
        images, targets = [], []
        for sample in rows:
            if sample.task != task or sample.split not in ("train", "validation"):
                raise PipelineError(Reason.NON_DEVELOPMENT_DATA)
            pixels = preprocess.decode(archive.read(sample.member), sample.split)
            image = torch.from_numpy(preprocess.normalize(pixels))[None, None]
            images.append(field(image.to(device), task)[0])
            if task == "rotation":
                targets.append(
                    torch.tensor(sample.landmarks, dtype=torch.float32, device=device) - OFFSET
                )
            else:
                targets.append(mask_target(data.masks(archive, sample), device=device))
    return torch.stack(images), torch.stack(targets)


def provenance(files: tuple[str, ...]) -> dict[str, str]:
    here = Path(__file__).parent
    return {name: sha256((here / name).read_bytes()).hexdigest() for name in files}


def releases() -> dict[Task, dict[str, object]]:
    return {k: asdict(v) for k, v in data.RELEASES.items()}


def check_versions(requirements: Path) -> None:
    for pin in requirements.read_text().splitlines():
        name, required = pin.split("==")
        installed = version(name)
        # Official PyTorch wheels can add a backend tag to the pinned version.
        # The complete build remains part of the run and resume signature.
        if name == "torch":
            installed = re.sub(r"\+(?:cpu|cu[0-9]{3})\Z", "", installed)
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


def _valid_split(split: object) -> bool:
    if not isinstance(split, dict) or split.keys() != set(data.PARTITIONS):
        return False
    return all(
        isinstance(row, dict)
        and row.keys() == data.Counts.__required_keys__
        and all(type(n) is int and n >= 0 for n in row.values())
        and row["positive"] <= row["images"]
        and row["clusters"] <= row["subjects"] <= row["images"]
        for row in split.values()
    )


def plan(environment: dict[str, str]) -> checkpoint.Plan[Task]:
    return checkpoint.Plan(
        names={task: task for task in TASKS},
        selector="task",
        config=CONFIG,
        provenance={
            "code": provenance(SOURCES),
            "releases": releases(),
            **environment,
        },
        checks={"split": _valid_split},
    )


def train(
    model: Masks | Landmarks,
    training: Tensors,
    validation: Tensors,
    trial: checkpoint.Trial,
    *,
    on_checkpoint: Callable[[CheckpointProgress], None] | None = None,
) -> checkpoint.Result:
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
        training,
        validation,
        trial,
        transform=lambda x, y: augment(x, y, model.task),
        criterion=criterion,
        metric=metric,
        on_checkpoint=on_checkpoint,
    )


@torch.no_grad()
def predict_batches(model: torch.nn.Module, inputs: Tensor, batch: int) -> Tensor:
    """Check each batch before concatenation can promote dtype or hide displaced rows."""
    if model.training:
        raise PipelineError(Reason.TRAINING_MODE)
    outputs: list[Tensor] = []
    for x in torch.split(inputs, batch):
        y = model(x)
        if (
            not isinstance(y, Tensor)
            or y.shape[:1] != x.shape[:1]
            or y.dtype != torch.float32
            or y.device != inputs.device
            or (outputs and y.shape[1:] != outputs[0].shape[1:])
        ):
            raise PipelineError(Reason.INVALID_MODEL_OUTPUT)
        outputs.append(y)
    return torch.cat(outputs)


def optimize(
    model: torch.nn.Module,
    training: Tensors,
    validation: Tensors,
    trial: checkpoint.Trial,
    *,
    transform: Callable[[Tensor, Tensor], Tensors],
    criterion: Callable[[Tensor, Tensor], Tensor],
    metric: Callable[[Tensor, Tensor], Tensor],
    on_checkpoint: Callable[[CheckpointProgress], None] | None = None,
) -> checkpoint.Result:
    """One replayable optimizer and checkpoint policy for both graphs."""
    config, device = trial.config, trial.device
    for inputs, labels in (training, validation):
        if (
            inputs.ndim == 0
            or labels.ndim == 0
            or not len(inputs)
            or len(inputs) != len(labels)
            or inputs.dtype != torch.float32
            or labels.dtype != torch.float32
        ):
            raise PipelineError(Reason.INVALID_COHORT)
        if inputs.device != device or labels.device != device:
            raise PipelineError(Reason.DEVICE_MISMATCH)
    if any(t.device != device for t in model.state_dict().values()):
        raise PipelineError(Reason.DEVICE_MISMATCH)
    # Channels-last convolution backward aborts inside Metal on Apple M5.
    layout = torch.contiguous_format if device == execution.MPS else torch.channels_last
    model.to(memory_format=layout)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    train_x, train_y = training
    valid_x, valid_y = validation
    weights, selected, history = checkpoint.restore(
        trial, model, optimizer, schedule, math.ceil(len(train_x) / config.batch)
    )
    best = history[selected - 1][1] if history else float("inf")
    start = monotonic()
    for epoch in range(len(history), config.epochs):
        model.train()
        losses = []
        batches = torch.split(torch.randperm(len(train_x), device=device), config.batch)
        for idx in batches:
            x, y = transform(train_x[idx], train_y[idx])
            optimizer.zero_grad(set_to_none=True)
            objective = criterion(model(x), y)
            torch.autograd.backward(objective)
            optimizer.step()
            losses.append(objective.detach())
        schedule.step()
        model.eval()
        with torch.no_grad():
            pred = predict_batches(model, valid_x, config.batch)
            value = metric(pred, valid_y).item()
        # Read the scalars together, then weight each batch by its actual size.
        total = sum(
            item * len(idx) for item, idx in zip(torch.stack(losses).tolist(), batches, strict=True)
        )
        if not math.isfinite(total) or not math.isfinite(value):
            raise PipelineError(Reason.NONFINITE_TRAINING)
        if value < best:
            weights = checkpoint.snapshot(model)
            best = value
            selected = epoch + 1
        history.append([total / len(train_x), value])
        if checkpoint.due(epoch + 1):
            checkpoint.save(
                trial,
                model,
                optimizer,
                schedule,
                checkpoint.Result(weights, selected, history),
            )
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
    return checkpoint.Result(weights, selected, history)


def fit(
    root: Path,
    task: Task,
    *,
    device: torch.device,
    report: Callable[[data.Summary | CheckpointProgress], None] | None = None,
) -> int:
    """Publish the fit and return the selected epoch. Report only aggregate progress."""
    with plan(environment()).begin(root, task, device) as trial:
        rows = data.audit(root).cohorts[task]
        split = data.summary(rows)
        trial.details["split"] = split
        if report is not None:
            report(split)
        train_rows = [s for s in rows if s.split == "train"]
        valid_rows = [s for s in rows if s.split == "validation"]
        training = development(root, task, train_rows, device=device)
        validation = development(root, task, valid_rows, device=device)
        with device:
            model = estimator(task)
        result = train(model, training, validation, trial, on_checkpoint=report)
        trial.publish(result)
        return result.selected

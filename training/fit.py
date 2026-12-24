"""Fit using development cases only. All artifacts are private to the run."""

import platform
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

import artifact
import data
from contract import SPEC, Task
from errors import PipelineError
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
    "contract.py",
    SPEC.name,
    "data.py",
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


def configure(config: Config) -> None:
    if min(config.epochs, config.batch, config.threads) < 1:
        raise PipelineError("Invalid training configuration")
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)


def development(root: Path, task: Task, rows: list[data.Sample]) -> Tensors:
    rotation = task == "rotation"
    with ZipFile(root / data.RELEASES[task].name) as archive:
        images, targets = [], []
        for sample in rows:
            if sample.task != task or sample.split not in ("train", "validation"):
                raise PipelineError("Non-development partition")
            pixels = data.decode(archive.read(sample.member), sample.split)
            image = torch.from_numpy(data.normalize(pixels))[None, None]
            images.append(field(image, rotation)[0])
            if rotation:
                targets.append(torch.tensor(sample.landmarks) - OFFSET)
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


def environment() -> dict[str, str]:
    if sys.version_info[:2] != (3, 14):
        raise PipelineError("Use Python 3.14")
    requirements = Path(__file__).with_name("requirements.txt").read_text().splitlines()
    for pin in requirements:
        name, required = pin.split("==")
        installed = version(name)
        # The official Linux CPU wheel adds this local tag. Retain the full
        # build in the run record so it cannot be mixed with another build.
        if name == "torch":
            installed = installed.removesuffix("+cpu")
        if installed != required:
            raise PipelineError("Dependency version mismatch")
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
    }


def train(
    model: Masks | Landmarks,
    config: Config,
    training: Tensors,
    validation: Tensors,
    resume: Path,
    signature: str,
) -> tuple[Weights, int, History]:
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
        if not resume.is_file(follow_symlinks=False):
            raise PipelineError("Invalid resume file")
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise PipelineError("Run configuration changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        history, checkpoint, selected = state["history"], state["best"], state["epoch"]
        if not 1 <= selected <= len(history) <= config.epochs:
            raise PipelineError("Invalid resume epoch")
        best = history[selected - 1][1]
    start = monotonic()
    for epoch in range(len(history), config.epochs):
        model.train()
        total = 0.0
        for idx in torch.split(torch.randperm(len(train_x)), config.batch):
            x, y = augment(train_x[idx], train_y[idx], model.rotation)
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(x), y, model.rotation)
            torch.autograd.backward(objective)
            optimizer.step()
            total += objective.item() * len(idx)
        schedule.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x) for x in torch.split(valid_x, config.batch)])
            metric = (
                (positions(pred) - valid_y).abs().mean()
                if model.rotation
                else loss(pred, valid_y, False)
            )
            value = metric.item()
        if not np.isfinite([total, value]).all():
            raise PipelineError("Nonfinite training run")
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
            print(
                f"Epoch {epoch + 1} of {config.epochs}  loss {total / len(train_x):.4f}"
                f"  validation {value:.4f}  best {best:.4f}  {monotonic() - start:.1f}s",
                flush=True,
            )
    return checkpoint, selected, history


def fit(root: Path, task: Task, config: Config = Config()) -> None:
    configure(config)
    destination = root / (task + ".pt")
    if destination.exists(follow_symlinks=False):
        raise PipelineError("Checkpoint already exists")
    run_environment = environment()
    rows = data.audit(root)[task]
    split = data.summary(rows)
    print(task, split, flush=True)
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
    weights, epoch, history = train(model, config, training, validation, resume, signature)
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
    print(f"Selected epoch {epoch}", flush=True)

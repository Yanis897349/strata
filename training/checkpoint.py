"""Save CPU snapshots and validate the entire training state before continuing a fit."""

import math
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from typing import NamedTuple, TypedDict, TypeGuard
from zipfile import BadZipFile, ZipFile

import torch
from torch import Tensor

import artifact
import execution
from contract import checked_digest, json_object
from errors import PipelineError, Reason

type Weights = dict[str, Tensor]
type History = list[list[float]]
_MOMENTS = ("exp_avg", "exp_avg_sq")


class Resume(TypedDict):
    record: bytes
    history: History
    selected_epoch: int
    model: Weights
    best: Weights | None
    optimizer: dict[str, object]
    schedule: dict[str, object]
    rng: dict[str, Tensor]


class Completion(TypedDict):
    history: History
    selected_epoch: int
    checkpoint_sha256: str


class Result(NamedTuple):
    weights: Weights
    selected: int
    history: History


@dataclass(frozen=True, slots=True)
class _Pending:
    """Check provenance and selection before allocating a model or its data."""

    record: dict[str, object]
    history: History
    selected: int
    state: dict[str, object]


def _serialize(state: Resume | Weights) -> bytes:
    # A fit resumed at the final epoch may publish without another save.
    # Both paths must keep the previous checkpoint if checksums are disabled.
    if not torch.serialization.get_crc32_options():
        raise PipelineError(Reason.CHECKPOINT_CHECKSUMS)
    buffer = BytesIO()
    torch.save(state, buffer)
    payload = buffer.getvalue()
    if len(payload) > artifact.MAX_RECORD_BYTES:
        raise PipelineError(Reason.INVALID_FILE)
    return payload


@dataclass(slots=True)
class Trial:
    destination: Path
    runtime: execution.Record
    config: execution.Config
    details: dict[str, object]
    pending: _Pending | None = None

    @property
    def device(self) -> torch.device:
        return torch.device(self.runtime["device"])

    @property
    def record(self) -> dict[str, object]:
        return self.details | {"execution": self.runtime}

    @property
    def resume(self) -> Path:
        return self.destination.with_suffix(".resume.pt")

    def publish(self, result: Result) -> None:
        """Commit the CPU weights last. A partial publication must repeat exactly."""
        payload = _serialize(result.weights)
        record = self.record | Completion(
            history=result.history,
            selected_epoch=result.selected,
            checkpoint_sha256=sha256(payload).hexdigest(),
        )
        _result_info(record, self.config.epochs)
        artifact.publish_pair(
            self.destination.with_suffix(".json"),
            artifact.json_bytes(record),
            self.destination,
            payload,
        )
        self.resume.unlink(missing_ok=True)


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


@dataclass(frozen=True, slots=True)
class Plan[K: str | int]:
    """The same candidate identities and record rules apply before fit and at freeze."""

    names: dict[K, str]
    selector: str
    config: execution.Config
    provenance: dict[str, object]
    checks: dict[str, Callable[[object], bool]] = field(default_factory=dict)

    @property
    def settings(self) -> dict[str, object]:
        return self.provenance | {"config": asdict(self.config)}

    @contextmanager
    def begin(self, root: Path, key: K, device: torch.device) -> Iterator[Trial]:
        with execution.training(device, self.config) as runtime:
            yield self._prepare(root, key, runtime)

    def _prepare(self, root: Path, key: K, runtime: execution.Record) -> Trial:
        if key not in self.names:
            raise PipelineError(Reason.TRAINING_CONFIG)
        destination = root / f"{self.names[key]}.pt"
        if destination.exists(follow_symlinks=False):
            raise PipelineError(Reason.CHECKPOINT_EXISTS)
        details = self.settings | {"revision": revision()}
        expected = details | {"execution": runtime}
        trial = Trial(destination, runtime, self.config, details | {self.selector: key})
        for member, name in self.names.items():
            weights = root / f"{name}.pt"
            final = weights.with_suffix(".json")
            resume = weights.with_suffix(".resume.pt")
            if final.exists(follow_symlinks=False):
                record = json_object(artifact.read_file(final), Reason.TRAINING_RECORD)
                self._check(member, record, expected, complete=True)
                _, digest = _result_info(record, self.config.epochs)
                if weights.exists(follow_symlinks=False):
                    verified_bytes(weights, digest)
                    continue
            elif weights.exists(follow_symlinks=False):
                raise PipelineError(Reason.TRAINING_RECORD)
            if resume.exists(follow_symlinks=False):
                pending = _read(resume, self.config.epochs)
                self._check(member, pending.record, expected, complete=False)
                if member == key:
                    trial.pending = pending
        return trial

    def results(
        self, records: dict[K, dict[str, object]], *, published: bool
    ) -> dict[K, tuple[float, str]]:
        """Verify a complete pair without querying a training device."""
        if records.keys() != self.names.keys():
            raise PipelineError(Reason.TRAINING_RECORD)
        expected = self.settings
        if published:
            # Only the exact pinned archive can carry historical provenance.
            del expected["code"]
        results = {}
        for key, record in records.items():
            self._check(key, record, expected, complete=True, published=published)
            results[key] = _result_info(record, self.config.epochs)
        return results

    def _check(
        self,
        key: K,
        record: dict[str, object],
        expected: dict[str, object],
        *,
        complete: bool,
        published: bool = False,
    ) -> None:
        reason = Reason.TRAINING_RECORD if complete else Reason.INVALID_RESUME
        if (
            type(record.get(self.selector)) is not type(key)
            or record[self.selector] != key
            or any(not check(record.get(name)) for name, check in self.checks.items())
        ):
            raise PipelineError(reason)
        if not published:
            fields = expected.keys() | {self.selector, "revision", "execution", *self.checks}
            if complete:
                fields |= Completion.__required_keys__
            if record.keys() != fields:
                raise PipelineError(reason)
            rev = record["revision"]
            if rev is not None and (not isinstance(rev, str) or not rev):
                raise PipelineError(reason)
            # At freeze the first record supplies the pair's execution and revision.
            expected.setdefault("execution", execution.checked_record(record["execution"]))
            expected.setdefault("revision", rev)
        # Compare canonical JSON to distinguish booleans, integers and floats.
        if not expected.keys() <= record.keys() or artifact.digest(
            {name: record[name] for name in expected}
        ) != artifact.digest(expected):
            raise PipelineError(Reason.CHANGED_CONFIG)


def _checked_history(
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


def _matches(value: object, template: Tensor) -> TypeGuard[Tensor]:
    return (
        isinstance(value, Tensor)
        and value.device == execution.CPU
        and value.layout == template.layout
        and value.shape == template.shape
        and value.dtype == template.dtype
        and bool(torch.isfinite(value).all())
    )


def _checked_weights(model: torch.nn.Module, weights: object, reason: Reason) -> Weights:
    """PyTorch accepts implicit dtype conversion when loading a state dictionary."""
    expected = model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        raise PipelineError(reason)
    if any(not _matches(weights[key], template) for key, template in expected.items()):
        raise PipelineError(reason)
    return weights


def _result_info(record: dict[str, object], epochs: int) -> tuple[float, str]:
    """A published record must include all epochs and the first minimum."""
    history, selected = _checked_history(
        record.get("history"), record.get("selected_epoch"), epochs, Reason.TRAINING_RECORD
    )
    if len(history) != epochs:
        raise PipelineError(Reason.TRAINING_RECORD)
    digest = checked_digest(record.get("checkpoint_sha256"), Reason.TRAINING_RECORD)
    return history[selected - 1][1], digest


def verified_bytes(path: Path, digest: str) -> bytes:
    payload = artifact.read_file(path)
    if sha256(payload).hexdigest() != digest:
        raise PipelineError(Reason.CHECKPOINT_CHANGED)
    return payload


def load(model: torch.nn.Module, path: Path, digest: str) -> None:
    payload = verified_bytes(path, digest)
    state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    model.load_state_dict(_checked_weights(model, state, Reason.CHECKPOINT_CHANGED))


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
    if (
        not isinstance(saved, dict)
        or saved.keys() != {"param_groups", "state"}
        or not isinstance(saved_schedule, dict)
    ):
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
    if (
        not isinstance(buffers, dict)
        or any(type(key) is not int for key in buffers)
        or buffers.keys() != set(range(len(params)))
    ):
        raise PipelineError(Reason.INVALID_RESUME)
    for index, param in enumerate(params):
        moments = buffers[index]
        if not isinstance(moments, dict) or moments.keys() != {"step", *_MOMENTS}:
            raise PipelineError(Reason.INVALID_RESUME)
        step = moments["step"]
        if (
            not isinstance(step, Tensor)
            or step.device != execution.CPU
            or step.layout != torch.strided
            or step.ndim != 0
            or step.dtype != torch.float32
            or step.item() != epochs * batches
        ):
            raise PipelineError(Reason.INVALID_RESUME)
        for name in _MOMENTS:
            t = moments[name]
            if not _matches(t, param) or (name == "exp_avg_sq" and (t < 0).any()):
                raise PipelineError(Reason.INVALID_RESUME)
    optimizer.load_state_dict(saved)
    for param in params:
        if any(optimizer.state[param][key].device != param.device for key in _MOMENTS):
            raise PipelineError(Reason.DEVICE_MISMATCH)


def snapshot(model: torch.nn.Module) -> Weights:
    """Own a copy even on CPU, where .cpu() alone aliases the live parameters."""
    weights = model.state_dict()
    for name, tensor in weights.items():
        weights[name] = tensor.to(device="cpu", copy=True)
    return weights


def due(epoch: int) -> bool:
    return epoch == 1 or epoch % 5 == 0


def save(
    trial: Trial,
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    schedule: torch.optim.lr_scheduler.CosineAnnealingLR,
    result: Result,
) -> None:
    # The optimizer's state_dict shares its moment buffers with the live fit.
    saved = optimizer.state_dict()
    saved["state"] = {
        index: {name: value.cpu() for name, value in buffers.items()}
        for index, buffers in saved["state"].items()
    }
    # Never store two potentially conflicting copies of the same epoch.
    selected = result.selected == len(result.history)
    state = Resume(
        record=artifact.json_bytes(trial.record),
        history=result.history,
        selected_epoch=result.selected,
        model=result.weights if selected else snapshot(model),
        best=None if selected else result.weights,
        optimizer=saved,
        schedule=schedule.state_dict(),
        rng=execution.rng_state(trial.device),
    )
    path = trial.resume
    with TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / path.name
        pending.write_bytes(_serialize(state))
        pending.replace(path)


def _read(path: Path, epochs: int) -> _Pending:
    payload = artifact.read_file(path)
    try:
        # torch.load can accept a bit flip in tensor storage, including RNG bytes.
        # Check the archive PyTorch wrote before handing it to the deserializer.
        with ZipFile(BytesIO(payload)) as archive:
            if sum(item.file_size for item in archive.infolist()) > artifact.MAX_RECORD_BYTES:
                raise PipelineError(Reason.INVALID_RESUME)
            if archive.testzip() is not None:
                raise PipelineError(Reason.INVALID_RESUME)
        state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    except (BadZipFile, UnpicklingError, EOFError, RuntimeError) as error:
        raise PipelineError(Reason.INVALID_RESUME) from error
    if not isinstance(state, dict) or state.keys() != Resume.__required_keys__:
        raise PipelineError(Reason.INVALID_RESUME)
    metadata = state["record"]
    if not isinstance(metadata, bytes):
        raise PipelineError(Reason.INVALID_RESUME)
    history, selected = _checked_history(
        state["history"], state["selected_epoch"], epochs, Reason.INVALID_RESUME
    )
    if not due(len(history)) or (state["best"] is None) != (selected == len(history)):
        raise PipelineError(Reason.INVALID_RESUME)
    return _Pending(json_object(metadata, Reason.INVALID_RESUME), history, selected, state)


def restore(
    trial: Trial,
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    schedule: torch.optim.lr_scheduler.CosineAnnealingLR,
    batches: int,
) -> Result:
    pending = trial.pending
    if pending is None:
        return Result({}, 0, [])
    if artifact.digest(pending.record) != artifact.digest(trial.record):
        raise PipelineError(Reason.CHANGED_CONFIG)
    state = pending.state
    current = _checked_weights(model, state["model"], Reason.INVALID_RESUME)
    best = (
        current
        if state["best"] is None
        else _checked_weights(model, state["best"], Reason.INVALID_RESUME)
    )
    _restore_optimizer(
        optimizer, schedule, state["optimizer"], state["schedule"], len(pending.history), batches
    )
    model.load_state_dict(current)
    execution.restore_rng(trial.device, state["rng"])
    trial.pending = None
    return Result(best, pending.selected, pending.history)

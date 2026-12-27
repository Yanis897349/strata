"""Compare two spatial resolutions with identical initialization and data order."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor

import artifact
import checkpoint
import execution
import fit
from contract import json_object
from errors import PipelineError, Reason
from view import cohort, model
from view.contract import HEADS, SIDES
from view.sources import Part

type Loss = Callable[[Tensor, Tensor], Tensor]
CONFIG = execution.Config(seed=3097, epochs=30, batch=96, weight_decay=0.005)


@dataclass(frozen=True, slots=True)
class Verified[K: str | int]:
    """A complete series. Source identity has been checked before extracting scientific inputs."""

    audit_sha256: str
    training_sha256: dict[str, str]
    results: dict[K, tuple[float, str]]
    audit: cohort.Audit
    histories: dict[K, dict[str, object]]

    @property
    def splits(self) -> dict[str, object]:
        # Preserve all split definitions and counts. The source digests have
        # already been checked against the archive or current checkout.
        settings = {k: v for k, v in self.audit["settings"].items() if k != "code"}
        return {**self.audit, "settings": settings}


@dataclass(frozen=True, slots=True)
class Series[K: str | int]:
    """One definition of the expected fits, their files and their provenance."""

    selector: str
    prefix: str
    sides: dict[K, int]
    inputs: cohort.Inputs
    modules: tuple[str, ...] = ()

    @property
    def sources(self) -> tuple[str, ...]:
        return (
            *self.inputs.code,
            "view/model.py",
            "view/fitting.py",
            *self.modules,
        )

    @property
    def names(self) -> dict[K, str]:
        return {key: f"{self.prefix}-{key}" for key in self.sides}

    def plan(self, audit: bytes) -> checkpoint.Plan[K]:
        return checkpoint.Plan(
            names=self.names,
            selector=self.selector,
            config=CONFIG,
            provenance={
                "audit": sha256(audit).hexdigest(),
                "code": fit.provenance(self.sources),
                "environment": fit.environment(),
            },
        )

    def read(self, root: Path) -> dict[K, bytes]:
        return {key: artifact.read_file(root / f"{name}.json") for key, name in self.names.items()}

    def verify(
        self, root: Path, audit: bytes, records: dict[K, bytes], *, published: bool
    ) -> Verified[K]:
        evidence = cohort.checked_audit(audit, inputs=self.inputs, published=published)
        if records.keys() != self.sides.keys():
            raise PipelineError(Reason.TRAINING_RECORD)
        runs = {key: json_object(records[key], Reason.TRAINING_RECORD) for key in self.sides}
        plan = self.plan(audit)
        results = plan.results(runs, published=published)
        for key, (_, digest) in results.items():
            checkpoint.verified_bytes(root / f"{plan.names[key]}.pt", digest)
        # Preserve every split, reference count, training setting and result.
        # Only independently checked provenance varies across revisions.
        return Verified(
            audit_sha256=sha256(audit).hexdigest(),
            training_sha256={str(k): sha256(records[k]).hexdigest() for k in self.sides},
            results=results,
            audit=evidence,
            histories={
                key: {k: v for k, v in row.items() if k not in ("audit", "code", "revision")}
                for key, row in runs.items()
            },
        )

    def load(self, root: Path, key: K, digest: str) -> model.Classifier:
        with execution.CPU:
            net = model.Classifier(self.sides[key])
            checkpoint.load(net, root / f"{self.names[key]}.pt", digest)
        return net.eval()

    def train(
        self,
        root: Path,
        key: K,
        *,
        device: torch.device,
        transform: Callable[[Tensor, Tensor], fit.Tensors] = model.augment,
        criterion: Loss = model.loss,
        select_metric: Callable[[cohort.Audit, Tensor], Loss] | None = None,
        report: Callable[[fit.CheckpointProgress], None] | None = None,
    ) -> dict[str, object]:
        raw = cohort.audit_bytes(root)
        audit = cohort.checked_audit(raw, inputs=self.inputs)
        with self.plan(raw).begin(root, key, device) as trial:
            with device:
                net = model.Classifier(self.sides[key])
            training = model.training_examples(
                cohort.development(root, Part.TRAIN, audit=audit), device=device
            )
            x, y = cohort.development(root, Part.SELECT, audit=audit)
            metric = model.loss if select_metric is None else select_metric(audit, y)
            result = fit.optimize(
                net,
                training,
                (x.to(device), model.targets(y, device=device)),
                trial,
                transform=transform,
                criterion=criterion,
                metric=metric,
                on_checkpoint=report,
            )
            trial.publish(result)
            return {
                self.selector: key,
                "epoch": result.selected,
                "selection_loss": result.history[result.selected - 1][1],
            }


BASELINE = Series("side", "view", {side: side for side in SIDES}, cohort.BASE)


def logits(net: torch.nn.Module, fields: Tensor) -> Tensor:
    cohort.check_fields(fields)
    result = fit.predict_batches(net, fields, CONFIG.batch)
    if result.shape != (len(fields), len(HEADS)) or not result.isfinite().all():
        raise PipelineError(Reason.INVALID_MODEL_OUTPUT)
    return result

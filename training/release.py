"""Publish a frozen graph and verify its identity before any inference or timing."""

import json
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Literal, NotRequired, TypedDict

import numpy as np
import torch

import artifact
import data
import evaluate
import fit
import metrics
import probe
from contract import CONTRACT, TASKS, Task
from errors import PipelineError
from network import Landmarks, Masks, Quality

SOURCES = (*fit.SOURCES, "metrics.py", "evaluate.py", "probe.py", "release.py")


class Frozen(TypedDict):
    sha256: str
    thresholds: dict[Task, evaluate.Thresholds]
    checkpoints: list[str]
    training_sha256: NotRequired[dict[Task, str]]
    validation: dict[Task, evaluate.Report]
    code: dict[str, str]
    environment: dict[str, str]


def records(root: Path) -> dict[Task, bytes]:
    return {task: artifact.read_file(root / f"{task}.json") for task in TASKS}


def record_hashes(training: dict[Task, bytes]) -> dict[Task, str]:
    return {task: sha256(training[task]).hexdigest() for task in TASKS}


def check_training(
    training: dict[Task, bytes],
    environment: dict[str, str],
    *,
    published: bool = False,
    cohorts: dict[Task, list[data.Sample]] | None = None,
) -> list[str]:
    config = fit.Config()
    code = fit.provenance(fit.SOURCES)
    hashes = []
    for task in TASKS:
        record = json.loads(training[task])
        history = np.asarray(record["history"], dtype=np.float64)
        if (
            record["task"] != task
            or record["releases"] != fit.releases()
            or record["config"] != asdict(config)
            or any(record[k] != v for k, v in environment.items())
            or (not published and record["code"] != code)
            or (cohorts is not None and record["split"] != data.summary(cohorts[task]))
            or history.shape != (config.epochs, 2)
            or not np.isfinite(history).all()
            or record["selected_epoch"] != np.argmin(history[:, 1]) + 1
        ):
            raise PipelineError("Wrong training record")
        hashes.append(record["checkpoint_sha256"])
    return hashes


def load_model(root: Path, hashes: list[str], cutoff: float) -> Quality:
    net = Quality(Masks(), Landmarks(), cutoff)
    for task, module, digest in zip(TASKS, (net.inspiration, net.rotation), hashes, strict=True):
        weights = artifact.read_file(root / f"{task}.pt")
        if sha256(weights).hexdigest() != digest:
            raise PipelineError("Checkpoint changed")
        module.load_state_dict(torch.load(BytesIO(weights), map_location="cpu", weights_only=True))
    return net.eval()


def validation_digest(frozen: Frozen) -> str:
    # Code and environment are checked separately from the scientific choices.
    choices = {key: frozen[key] for key in ("checkpoints", "thresholds", "validation")}
    return sha256(json.dumps(choices, sort_keys=True, allow_nan=False).encode()).hexdigest()


def reviewed_release(root: Path, *, require_current: bool = False) -> Frozen:
    blob = artifact.read_file(root / "frozen.json")
    frozen: Frozen = json.loads(blob)
    training = records(root)
    rules = CONTRACT.verification
    # The original release predates this verifier. Only its exact three records
    # can be used for generated checks across revisions, never for a new test.
    digest = sha256(b"".join(sha256(b).digest() for b in (blob, *training.values()))).hexdigest()
    published = not require_current and digest == rules.published_records_sha256
    if not published and (
        frozen["code"] != fit.provenance(SOURCES)
        or frozen.get("training_sha256") != record_hashes(training)
    ):
        raise PipelineError("Sources or training records changed after freeze")
    environment = fit.environment()
    if (
        frozen["sha256"] != CONTRACT.sha256
        or validation_digest(frozen) != rules.validation_sha256
        or frozen["environment"] != environment
        or check_training(training, environment, published=published) != frozen["checkpoints"]
    ):
        raise PipelineError("Run or artifact changed after freeze")
    artifact.reviewed_graph(root / CONTRACT.filename)
    return frozen


def frozen_model(root: Path, frozen: Frozen) -> Quality:
    return load_model(root, frozen["checkpoints"], frozen["thresholds"]["inspiration"]["model"])


def export(net: Quality) -> bytes:
    import onnx

    example = torch.zeros(1, 1, data.SIDE, data.SIDE)
    program = torch.onnx.export(
        net,
        (example,),
        dynamo=True,
        opset_version=20,
        external_data=False,
        input_names=["image"],
        output_names=["measurements"],
        verbose=False,
    )
    if program is None:
        raise PipelineError("No ONNX export")
    graph = program.model_proto
    # Remove exporter stack traces, including machine-specific source paths.
    messages: list[
        onnx.ModelProto | onnx.GraphProto | onnx.NodeProto | onnx.TensorProto | onnx.ValueInfoProto
    ] = [
        graph,
        graph.graph,
        *graph.graph.node,
        *graph.graph.initializer,
        *graph.graph.value_info,
        *graph.graph.input,
        *graph.graph.output,
    ]
    for node in messages:
        node.ClearField("metadata_props")
        node.ClearField("doc_string")
    if any(t.external_data for t in graph.graph.initializer):
        raise PipelineError("External data not supported")
    onnx.checker.check_model(graph)
    return bytes(graph.SerializeToString(deterministic=True))


@torch.no_grad()
def freeze(root: Path) -> Frozen:
    if (root / "frozen.json").exists(follow_symlinks=False):
        raise FileExistsError
    fit.configure(fit.Config())
    environment = fit.environment()
    training = records(root)
    cohorts = data.audit(root)
    hashes = check_training(training, environment, cohorts=cohorts)
    net = load_model(root, hashes, 0.5)
    thresholds: dict[Task, evaluate.Thresholds] = {}
    validation: dict[Task, evaluate.Report] = {}
    for task, rows in cohorts.items():
        validation[task], thresholds[task] = evaluate.report(root, task, rows, net)
    net.cutoff.fill_(thresholds["inspiration"]["model"])
    graph = export(net)
    if not 0 < len(graph) <= CONTRACT.max_model_bytes:
        raise PipelineError("Invalid graph size")
    frozen = Frozen(
        sha256=sha256(graph).hexdigest(),
        thresholds=thresholds,
        checkpoints=hashes,
        training_sha256=record_hashes(training),
        validation=validation,
        code=fit.provenance(SOURCES),
        environment=environment,
    )
    artifact.publish_pair(
        root / CONTRACT.filename, graph, root / "frozen.json", artifact.json_bytes(frozen)
    )
    return frozen


@torch.no_grad()
def verify(
    root: Path, mode: Literal["verify", "stress", "evaluate"] = "verify"
) -> dict[str, object]:
    test = mode == "evaluate"
    destination = root / "evaluation.json"
    if test and destination.exists(follow_symlinks=False):
        raise FileExistsError
    fit.configure(fit.Config())
    frozen = reviewed_release(root, require_current=test)
    net = frozen_model(root, frozen)
    with probe.connect(root) as pipe:
        if mode == "stress":
            return dict(probe.check(net, pipe, stress=True))
        result: dict[str, object] = {"sha256": frozen["sha256"], "parity": probe.check(net, pipe)}
        if test:
            for task, rows in data.audit(root).items():
                held_out = evaluate.HeldOut(pipe, frozen["thresholds"][task])
                result[task], _ = evaluate.report(root, task, rows, net, held_out)
    if test:
        artifact.publish(destination, artifact.json_bytes(result))
    return result


@torch.no_grad()
def benchmark(root: Path) -> dict[str, float]:
    """Compare after decoding. Exclude Python startup and the provenance audit."""
    fit.configure(fit.Config())
    pixels = probe.pattern(2788, 2446)
    frozen = reviewed_release(root)
    start = perf_counter()
    net = frozen_model(root, frozen)

    def predict() -> None:
        image = data.normalize(data.reduce_pixels(pixels))
        output = net(torch.from_numpy(image)[None, None]).numpy()
        metrics.signals(output)

    predict()
    cold = (perf_counter() - start) * 1000
    warm = []
    for _ in range(101):
        start = perf_counter()
        predict()
        warm.append((perf_counter() - start) * 1000)
    warm.sort()
    return {"cold_ms": cold, "warm_median_ms": warm[50], "warm_p95_ms": warm[95]}

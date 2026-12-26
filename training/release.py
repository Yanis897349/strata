"""Publish a frozen graph and verify its identity before any inference or timing."""

from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Literal, TypedDict

import torch

import artifact
import data
import evaluate
import fit
import measurements
import preprocess
import probe
from contract import CONTRACT, INPUT_SHAPE, OUTPUT_SHAPE, TASKS, Task, checked_digest, json_object
from errors import PipelineError, Reason
from network import Landmarks, Masks, Quality

SOURCES = (*fit.SOURCES, "metrics.py", "evaluate.py", "probe.py", "release.py")


class Reviewed(TypedDict):
    sha256: str
    thresholds: dict[Task, evaluate.Thresholds]
    checkpoints: list[str]


class Frozen(Reviewed):
    training_sha256: dict[Task, str]
    validation: dict[Task, evaluate.Report]
    code: dict[str, str]
    environment: dict[str, str]


def records(root: Path) -> dict[Task, bytes]:
    return {task: artifact.read_file(root / f"{task}.json") for task in TASKS}


def record_hashes(training: dict[Task, bytes]) -> dict[Task, str]:
    return {task: sha256(training[task]).hexdigest() for task in TASKS}


def valid_split(split: object) -> bool:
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


def check_training(
    training: dict[Task, bytes],
    environment: dict[str, str],
    *,
    published: bool = False,
    cohorts: dict[Task, list[data.Sample]] | None = None,
) -> list[str]:
    config = fit.Config()
    expected_settings = asdict(config)
    code = fit.provenance(fit.SOURCES)
    hashes = []
    for task in TASKS:
        record = json_object(training[task], Reason.TRAINING_RECORD)
        history, _ = fit.checked_history(
            record.get("history"),
            record.get("selected_epoch"),
            config.epochs,
            Reason.TRAINING_RECORD,
        )
        split = record.get("split")
        settings = record.get("config")
        if (
            record.get("task") != task
            or record.get("releases") != fit.releases()
            or not isinstance(settings, dict)
            or settings != expected_settings
            or any(
                type(settings[key]) is not type(value) for key, value in expected_settings.items()
            )
            or any(record.get(k) != v for k, v in environment.items())
            or (not published and record.get("code") != code)
            or not valid_split(split)
            or (cohorts is not None and split != data.summary(cohorts[task]))
            or len(history) != config.epochs
        ):
            raise PipelineError(Reason.TRAINING_RECORD)
        hashes.append(checked_digest(record.get("checkpoint_sha256"), Reason.TRAINING_RECORD))
    return hashes


def load_model(root: Path, hashes: list[str], cutoff: float) -> Quality:
    net = Quality(Masks(), Landmarks(), cutoff)
    modules = {module.task: module for module in (net.inspiration, net.rotation)}
    for task, digest in zip(TASKS, hashes, strict=True):
        module = modules[task]
        weights = artifact.read_file(root / f"{task}.pt")
        if sha256(weights).hexdigest() != digest:
            raise PipelineError(Reason.CHECKPOINT_CHANGED)
        state = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
        module.load_state_dict(fit.checked_weights(module, state, Reason.CHECKPOINT_CHANGED))
    return net.eval()


def validation_digest(frozen: Mapping[str, object]) -> str:
    # Code and environment are checked separately from the scientific choices.
    choices = {key: frozen.get(key) for key in ("checkpoints", "thresholds", "validation")}
    return artifact.digest(choices)


def reviewed_release(root: Path, *, require_current: bool = False) -> Reviewed:
    blob = artifact.read_file(root / "frozen.json")
    frozen = json_object(blob, Reason.FROZEN_RUN_CHANGED)
    training = records(root)
    rules = CONTRACT.verification
    # The original release predates this verifier. Only its exact three records
    # can be used for generated checks across revisions, never for a new test.
    identity = artifact.records_digest(blob, *training.values())
    published = identity == rules.published_records_sha256
    if published and require_current:
        raise PipelineError(Reason.ARCHIVED_EVALUATION)
    if not published and (
        frozen.get("code") != fit.provenance(SOURCES)
        or frozen.get("training_sha256") != record_hashes(training)
    ):
        raise PipelineError(Reason.SOURCES_CHANGED)
    environment = fit.environment()
    checkpoints = check_training(training, environment, published=published)
    thresholds = frozen.get("thresholds")
    if (
        frozen.get("sha256") != CONTRACT.export.sha256
        or validation_digest(frozen) != rules.validation_sha256
        or frozen.get("environment") != environment
        or frozen.get("checkpoints") != checkpoints
        or not isinstance(thresholds, dict)
        or thresholds.keys() != set(TASKS)
    ):
        raise PipelineError(Reason.FROZEN_RUN_CHANGED)
    reviewed: dict[Task, evaluate.Thresholds] = {}
    for task in TASKS:
        row = thresholds[task]
        if (
            not isinstance(row, dict)
            or row.keys() != evaluate.Thresholds.__required_keys__
            or any(type(value) is not float for value in row.values())
            or not 0 < row["model"] < 1
            or (task == "rotation" and row["model"] != CONTRACT.rotation_cutoff)
        ):
            raise PipelineError(Reason.FROZEN_RUN_CHANGED)
        reviewed[task] = evaluate.Thresholds(
            spatial=row["spatial"], border=row["border"], model=row["model"]
        )
    artifact.reviewed_graph(root / CONTRACT.export.filename, CONTRACT.export)
    return Reviewed(sha256=CONTRACT.export.sha256, checkpoints=checkpoints, thresholds=reviewed)


def frozen_model(root: Path, frozen: Reviewed) -> Quality:
    return load_model(root, frozen["checkpoints"], frozen["thresholds"]["inspiration"]["model"])


def export(
    net: torch.nn.Module,
    *,
    output_name: str = "measurements",
    shape: tuple[int, int] = OUTPUT_SHAPE,
) -> bytes:
    import onnx

    example = torch.zeros(INPUT_SHAPE)
    program = torch.onnx.export(
        net,
        (example,),
        dynamo=True,
        opset_version=20,
        external_data=False,
        input_names=["image"],
        output_names=[output_name],
        verbose=False,
    )
    if program is None:
        raise PipelineError(Reason.NO_EXPORT)
    graph = program.model_proto
    # ONNX permits dynamic shapes and other precisions. The desktop accepts
    # exactly one fixed-size FP32 image and one row of FP32 measurements.
    for ports, name, dimensions in (
        (graph.graph.input, "image", INPUT_SHAPE),
        (graph.graph.output, output_name, shape),
    ):
        expected = onnx.helper.make_tensor_type_proto(onnx.TensorProto.FLOAT, dimensions)
        if len(ports) != 1 or ports[0].name != name or ports[0].type != expected:
            raise PipelineError(Reason.GRAPH_INTERFACE)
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
        raise PipelineError(Reason.EXTERNAL_DATA)
    onnx.checker.check_model(graph)
    return bytes(graph.SerializeToString(deterministic=True))


@torch.no_grad()
def freeze(root: Path) -> Frozen:
    if (root / "frozen.json").exists(follow_symlinks=False):
        raise FileExistsError
    fit.configure(fit.Config())
    environment = fit.environment()
    training = records(root)
    cohorts = data.audit(root).cohorts
    hashes = check_training(training, environment, cohorts=cohorts)
    net = load_model(root, hashes, 0.5)
    thresholds: dict[Task, evaluate.Thresholds] = {}
    validation: dict[Task, evaluate.Report] = {}
    for task, rows in cohorts.items():
        validation[task], thresholds[task] = evaluate.report(root, task, rows, net)
    net.cutoff.fill_(thresholds["inspiration"]["model"])
    graph = export(net)
    if not 0 < len(graph) <= CONTRACT.export.max_model_bytes:
        raise PipelineError(Reason.GRAPH_SIZE)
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
        root / CONTRACT.export.filename, graph, root / "frozen.json", artifact.json_bytes(frozen)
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
            for task, rows in data.audit(root).cohorts.items():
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
        image = preprocess.normalize(preprocess.reduce_pixels(pixels))
        output = net.measure_one(torch.from_numpy(image)[None, None])
        measurements.signals(output[None])

    predict()
    cold = (perf_counter() - start) * 1000
    warm = []
    for _ in range(101):
        start = perf_counter()
        predict()
        warm.append((perf_counter() - start) * 1000)
    warm.sort()
    return {"cold_ms": cold, "warm_median_ms": warm[50], "warm_p95_ms": warm[95]}

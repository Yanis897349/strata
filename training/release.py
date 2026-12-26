"""Publish a frozen graph and verify its identity before any inference or timing."""

from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal, TypedDict

import torch

import artifact
import checkpoint
import data
import evaluate
import execution
import fit
import measurements
import preprocess
import probe
from contract import CONTRACT, INPUT_SHAPE, OUTPUT_SHAPE, TASKS, Task, json_object
from errors import PipelineError, Reason
from network import Landmarks, Masks, Quality

PUBLICATION_SOURCES = ("metrics.py", "evaluate.py", "probe.py", "release.py")
SOURCES = (*fit.SOURCES, *PUBLICATION_SOURCES)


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


def check_training(
    training: dict[Task, bytes],
    environment: dict[str, str],
    *,
    published: bool = False,
    cohorts: dict[Task, list[data.Sample]] | None = None,
) -> list[str]:
    runs = {task: json_object(training[task], Reason.TRAINING_RECORD) for task in TASKS}
    results = fit.plan(environment).results(runs, published=published)
    if cohorts is not None and any(
        runs[task]["split"] != data.summary(cohorts[task]) for task in TASKS
    ):
        raise PipelineError(Reason.TRAINING_RECORD)
    return [results[task][1] for task in TASKS]


def load_model(root: Path, hashes: list[str], cutoff: float) -> Quality:
    with execution.CPU:
        net = Quality(Masks(), Landmarks(), cutoff)
        modules = {module.task: module for module in (net.inspiration, net.rotation)}
        for task, digest in zip(TASKS, hashes, strict=True):
            checkpoint.load(modules[task], root / f"{task}.pt", digest)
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

    example = torch.zeros(INPUT_SHAPE, dtype=torch.float32, device="cpu")
    program = torch.onnx.export(
        net.cpu().eval(),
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
    fit.CONFIG.configure_cpu()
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
    fit.CONFIG.configure_cpu()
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
    fit.CONFIG.configure_cpu()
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

"""One paired external comparison, then v2 alone on the known regression stream."""

from collections.abc import Callable, Iterable
from hashlib import sha256
from pathlib import Path

import numpy as np

import artifact
import probe
from contract import checked_digest
from errors import PipelineError, Reason
from view import cohort, contract, fitting, raster, scoring
from view import publish as baseline
from view import testing as parity
from view.sources import Case, Part
from view2 import comparison, external, publish, shanghai, study


def generated(root: Path, *, benchmark: bool) -> dict[str, object]:
    fitting.CONFIG.configure_cpu()
    pin = contract.load(contract.RESEARCH_SPEC)
    record = publish.reviewed(root, pin)
    if benchmark:
        return dict(parity.time_reference(pin, lambda: record.load(root)))
    with probe.connect(root, pin) as pipe:
        return parity.Engine(pipe, pin, record.load(root)).generated()


def compare(
    stream: Iterable[external.Example],
    index: tuple[scoring.Labels, str],
    engines: dict[contract.Version, parity.Engine],
    progress: Callable[[int], None] | None = None,
) -> dict[str, object]:
    if engines.keys() not in ({"v1", "v2"}, {"v2"}) or any(
        key != engine.pin.profile.version for key, engine in engines.items()
    ):
        raise PipelineError(Reason.INVALID_CONTRACT)
    groups, digest = index
    checked_digest(digest, Reason.INVALID_COHORT)
    if groups.dtype != np.int64 or groups.ndim != 1 or not len(groups) or (groups < 0).any():
        raise PipelineError(Reason.INVALID_GROUPS)
    signature = sha256()
    cases: list[Case] = []
    native: list[bool | None] = []
    usable = []
    results = {key: parity.Record(engine) for key, engine in engines.items()}
    for example in stream:
        if example.case.part is not Part.TEST or len(cases) >= len(groups):
            raise PipelineError(Reason.INVALID_PARTITIONS)
        signature.update(external.identity(example))
        cases.append(example.case)
        if isinstance(example, shanghai.Oversize):
            native.append(None)
            usable.append(False)
            for engine in engines.values():
                engine.reject_oversize(example.blob)
        else:
            if example.grouping_only:
                raise PipelineError(Reason.INVALID_PARTITIONS)
            native.append(example.original is not None)
            usable.append(example.usable)
            for record in results.values():
                record.observe(example)
        if progress is not None and len(cases) % 1000 == 0:
            progress(len(cases))
    if len(cases) != len(groups) or signature.hexdigest() != digest:
        raise PipelineError(Reason.INVALID_COHORT)
    return comparison.report(cases, groups, native, usable, results)


def same_base(root: Path, new: cohort.Audit, prior: Path, pin: contract.ViewContract) -> None:
    """Ensure the external overlap audit really covers both models' inputs."""
    original = cohort.audit_bytes(prior)
    if sha256(original).hexdigest() != pin.published_audit_sha256:
        raise PipelineError(Reason.ARCHIVED_EVALUATION)
    old = cohort.checked_audit(original, published=True)
    if (
        old["test_digest"] != new["test_digest"]
        or old["files"]["TEST.npz"] != new["files"]["TEST.npz"]
    ):
        raise PipelineError(Reason.INVALID_COHORT)
    for part in (Part.TRAIN, Part.SELECT, Part.CALIBRATE):
        with (
            cohort.checked_split(prior, part, old) as a_stream,
            cohort.checked_split(root, part, new) as b_stream,
            np.load(a_stream, allow_pickle=False) as first,
            np.load(b_stream, allow_pickle=False) as second,
        ):
            count = cohort.size(old, part)
            extras = new["counts"][f"aachen/{part.name}/AP/included"]
            if part is Part.TRAIN:
                extras += new["counts"]["shenzhen/TRAIN/PA/included"]
            if count + extras != cohort.size(new, part):
                raise PipelineError(Reason.INVALID_COHORT)
            for key in ("labels", "fields"):
                a, b = first[key], second[key][:count]
                if a.dtype != b.dtype or not np.array_equal(a, b):
                    raise PipelineError(Reason.INVALID_COHORT)
                del a, b


def evaluate(
    root: Path, prior: Path, *, progress: Callable[[int], None] | None = None
) -> dict[str, object]:
    destination = root / study.REPORT
    if destination.exists(follow_symlinks=False):
        raise FileExistsError
    protocol = study.reviewed()
    independent = external.checked(root, protocol)
    fitting.CONFIG.configure_cpu()
    old, new = protocol.baseline, protocol.candidate
    current = publish.reviewed(root, new, evaluation=True)
    regression = cohort.test_index(root, audit=current.audit)
    prior = artifact.private_directory(prior)
    with artifact.exclusive(prior):
        previous = baseline.reviewed(prior, old)
        same_base(root, current.audit, prior, old)
        with (
            probe.connect(root, new) as candidate,
            probe.connect(prior, old) as original,
        ):
            v1 = parity.Engine(original, old, previous.load(prior))
            v2 = parity.Engine(candidate, new, current.load(root))
            fixtures = {"v1": v1.generated(), "v2": v2.generated()}
            paired = compare(external.examples(root), independent, {"v1": v1, "v2": v2}, progress)
            legacy = compare(raster.examples(root, testing=True), regression, {"v2": v2}, progress)
    result: dict[str, object] = {
        "generated": fixtures,
        "audit_sha256": protocol.audit_sha256,
        "external": paired,
        "regression": legacy,
    }
    artifact.publish(destination, artifact.json_bytes(result))
    return result

"""Exercise a complete release with generated examples and no installed weights."""

import json
import platform
import shutil
import unittest
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import artifact
import fit
import probe
from errors import PipelineError, Reason
from test_execution import training_device
from view import cohort, contract, fitting, model, publish, raster, testing
from view.sources import Case, Label, Part
from view2 import external
from view2 import publish as view2_publish


def examples(
    _: Path, *, testing: bool, excluded: list[Case] | None = None
) -> Iterator[raster.Example]:
    rng = np.random.default_rng(314)
    for part in Part:
        for i in range(10):
            label = Label(i % 5)
            source = "nih" if label in (Label.PA, Label.AP) else "aux"
            case = Case(source, f"generated-{part}-{i}", label, part)
            image = rng.integers(0, 256, (32, 32), np.uint8).repeat(16, 0).repeat(16, 1)
            if part == Part.TEST or not testing:
                yield raster.Example(case, image, None, usable=True)
    flat = Case("nih", "flat", Label.AP, Part.TEST)
    yield raster.Example(flat, np.zeros((512, 512), np.uint8), None, usable=False)


def response(
    _pipe: probe.Pipe, _pin: contract.ViewContract, _net: object, item: raster.Example
) -> (
    tuple[
        np.ndarray[tuple[int], np.dtype[np.float32]],
        np.ndarray[tuple[int], np.dtype[np.float32]],
        float,
    ]
    | None
):
    if not item.usable:
        return None
    values = np.array(
        {
            Label.PA: [1, 1, 1],
            Label.AP: [1, 1, 0],
            Label.LATERAL: [1, 0, 0],
            Label.OTHER: [0, 0, 0],
            Label.FRONTAL: [1, 1, 0.5],
        }[item.case.label],
        np.float32,
    )
    return values, values, 0.0


class Pipeline(unittest.TestCase):
    def test_resuming_a_view_fit_reproduces_the_uninterrupted_checkpoint(self) -> None:
        device = training_device()

        def interrupt(progress: fit.CheckpointProgress) -> None:
            if progress.epoch == 5:
                raise KeyboardInterrupt

        with (
            TemporaryDirectory() as folder,
            patch.object(raster, "examples", side_effect=examples),
            patch.object(fitting, "CONFIG", replace(fitting.CONFIG, epochs=6, batch=8, threads=1)),
        ):
            continuous, resumed = Path(folder) / "continuous", Path(folder) / "resumed"
            for root in (continuous, resumed):
                root.mkdir()
                cohort.prepare(root)
            fitting.BASELINE.train(continuous, 64, device=device)
            with self.assertRaises(KeyboardInterrupt):
                fitting.BASELINE.train(resumed, 64, device=device, report=interrupt)
            pending = resumed / "view-64.resume.pt"
            self.assertTrue(pending.is_file())
            self.assertFalse((resumed / "view-64.pt").exists())
            # An interruption has no final JSON yet. Both the same fit and
            # its partner must still check the saved provenance and selection.
            original = pending.read_bytes()
            state = torch.load(pending, weights_only=True)

            def reject(reason: Reason, **changes: object) -> None:
                torch.save(state | changes, pending)
                for side in contract.SIDES:
                    with (
                        self.subTest(fields=tuple(changes), side=side),
                        patch.object(
                            cohort, "development", side_effect=AssertionError("opened fields")
                        ),
                    ):
                        with self.assertRaises(PipelineError) as failure:
                            fitting.BASELINE.train(resumed, side, device=device)
                        self.assertIs(failure.exception.reason, reason)

            record = json.loads(state["record"])
            other_revision = artifact.json_bytes(record | {"revision": "e" * 40})
            reject(Reason.CHANGED_CONFIG, record=other_revision)
            record["execution"]["device"] = "mps:0" if device.type == "cpu" else "cpu"
            reject(Reason.CHANGED_CONFIG, record=artifact.json_bytes(record))
            reject(Reason.INVALID_RESUME, history=[])
            reject(Reason.INVALID_RESUME, selected_epoch=True)
            reject(Reason.INVALID_RESUME, best={} if state["best"] is None else None)
            pending.write_bytes(original)
            self.assertFalse((resumed / "view-128.pt").exists())
            fitting.BASELINE.train(resumed, 64, device=device)
            self.assertFalse(pending.exists())
            for name in ("view-64.json", "view-64.pt"):
                self.assertEqual(
                    sha256((continuous / name).read_bytes()).digest(),
                    sha256((resumed / name).read_bytes()).digest(),
                    name,
                )

    def test_every_module_is_in_the_release_and_fit_avoids_test_fields(self) -> None:
        root = Path(__file__).parent
        needed = {
            p.relative_to(root).as_posix()
            for p in root.rglob("*.py")
            if not p.name.startswith("test_")
        }
        self.assertEqual(
            {p for p in needed if not p.startswith("view2/")},
            {p for p in publish.SOURCES if p.endswith(".py")},
        )
        all_files = (*view2_publish.SOURCES, *external.SOURCES)
        self.assertEqual(needed, {p for p in all_files if p.endswith(".py")})
        self.assertEqual(len(set(all_files)), len(all_files))
        with TemporaryDirectory() as folder, patch.object(raster, "examples", side_effect=examples):
            run = Path(folder)
            with self.assertRaises(PipelineError) as failure:
                cohort.development(run, Part.TEST)
            self.assertIs(failure.exception.reason, Reason.NON_DEVELOPMENT_DATA)
            audit = cohort.prepare(run)
            with np.load(run / cohort.CACHE / "TEST.npz", allow_pickle=False) as data:
                self.assertEqual(data.files, ["groups"])
                self.assertEqual(len(data["groups"]), 11)
            with self.assertRaises(FileExistsError):
                cohort.prepare(run)
            with cohort.checked_split(run, Part.SELECT, audit) as stream:
                replacement = run / "replacement"
                replacement.write_bytes(b"changed")
                replacement.replace(run / cohort.CACHE / "SELECT.npz")
                with np.load(stream, allow_pickle=False) as split:
                    self.assertEqual(split.files, ["fields", "labels"])
            with self.assertRaises(PipelineError) as failure:
                cohort.development(run, Part.SELECT)
            self.assertIs(failure.exception.reason, Reason.INVALID_COHORT)

    def test_invalid_test_index_is_rejected_before_opening_the_held_out_stream(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(raster, "examples", side_effect=examples):
                audit = cohort.prepare(root)
            cache = root / cohort.CACHE
            index = cache / "TEST.npz"
            groups, _ = cohort.test_index(root)
            with patch.object(raster, "examples", side_effect=AssertionError("opened test images")):
                for bad in (
                    groups[:-1],
                    -np.ones_like(groups),
                    groups.astype(float),
                    np.zeros_like(groups),
                    groups[:, None],
                ):
                    # Even a matching file hash cannot authorize an invalid layout.
                    np.savez(index, groups=bad)
                    audit["files"][index.name] = sha256(index.read_bytes()).hexdigest()
                    (cache / "audit.json").write_text(json.dumps(audit))
                    with self.assertRaises(PipelineError) as error:
                        testing.evaluate(
                            root,
                            testing.Engine(
                                probe.Pipe(BytesIO(), BytesIO()),
                                contract.load(),
                                model.Screen(model.Classifier(64), [1.0] * 3),
                            ),
                            {},
                        )
                    self.assertIs(error.exception.reason, Reason.INVALID_GROUPS)


class FrozenRelease(unittest.TestCase):
    """Fit and export once. Each test mutates its own private copy."""

    original: Path
    pin: contract.ViewContract
    summary: dict[str, object]

    @classmethod
    def setUpClass(cls) -> None:
        cls.original = Path(cls.enterClassContext(TemporaryDirectory()))
        config = replace(fitting.CONFIG, epochs=2, batch=8, threads=1)
        cls.enterClassContext(patch.object(fitting, "CONFIG", config))
        with patch.object(raster, "examples", side_effect=examples):
            cohort.prepare(cls.original)
        for side in contract.SIDES:
            fitting.BASELINE.train(cls.original, side, device=training_device())
        with patch("execution.select", side_effect=AssertionError("GPU selection at freeze")):
            cls.summary = publish.freeze(cls.original)
        record = json.loads((cls.original / "view-frozen.json").read_bytes())
        proof = cls.summary["reproduction_sha256"]
        assert isinstance(proof, str)
        base = contract.load()
        cls.pin = replace(
            base,
            export=replace(base.export, sha256=record["sha256"]),
            validation_sha256=record["validation_sha256"],
            published_audit_sha256=sha256(
                (cls.original / cohort.CACHE / "audit.json").read_bytes()
            ).hexdigest(),
            reproduction_sha256=proof,
            thresholds=contract.Thresholds(**record["validation"]["thresholds"]),
        )

    def setUp(self) -> None:
        scratch = Path(self.enterContext(TemporaryDirectory()))
        self.root = shutil.copytree(self.original, scratch / "run")
        self.frozen = self.root / "view-frozen.json"

    def test_best_resolution_is_exported_and_cannot_be_overwritten(self) -> None:
        runs = {s: (self.root / f"view-{s}.json").read_bytes() for s in (64, 128)}
        side = min(runs, key=lambda s: min(row[1] for row in json.loads(runs[s])["history"]))
        self.assertEqual(json.loads(self.frozen.read_bytes())["validation"]["side"], side)
        reviewed = publish.reviewed(self.root, self.pin)
        with torch.device("meta"):
            screen = reviewed.load(self.root)
        self.assertEqual(screen.classifier.side, side)
        self.assertTrue(all(t.device.type == "cpu" for t in screen.state_dict().values()))
        with self.assertRaises(PipelineError) as failure:
            fitting.BASELINE.train(self.root, 64, device=training_device())
        self.assertIs(failure.exception.reason, Reason.CHECKPOINT_EXISTS)
        with self.assertRaises(FileExistsError):
            publish.freeze(self.root)

    def test_ties_require_the_first_epoch_and_prefer_the_smaller_model(self) -> None:
        audit = cohort.audit_bytes(self.root)
        runs = {s: json.loads(blob) for s, blob in fitting.BASELINE.read(self.root).items()}
        for record in runs.values():
            record.update(history=[[0.5, 0.3], [0.2, 0.3]], selected_epoch=1)

        def select() -> int:
            training = {s: json.dumps(record).encode() for s, record in runs.items()}
            return publish.select(self.root, audit, training).side

        self.assertEqual(select(), 64)
        runs[128]["selected_epoch"] = 2
        with self.assertRaises(PipelineError) as failure:
            select()
        self.assertIs(failure.exception.reason, Reason.TRAINING_RECORD)

    def test_selection_requires_matching_execution_records(self) -> None:
        audit = cohort.audit_bytes(self.root)
        training = fitting.BASELINE.read(self.root)
        run = json.loads(training[128])
        run["execution"]["hardware"] += " changed"
        training[128] = json.dumps(run).encode()
        with self.assertRaises(PipelineError) as failure:
            publish.select(self.root, audit, training)
        self.assertIs(failure.exception.reason, Reason.CHANGED_CONFIG)
        del run["execution"]
        training[128] = json.dumps(run).encode()
        with self.assertRaises(PipelineError) as failure:
            publish.select(self.root, audit, training)
        self.assertIs(failure.exception.reason, Reason.TRAINING_RECORD)

    def test_cross_revision_reproduction_can_verify_but_cannot_reopen_test(self) -> None:
        reviewed = publish.reviewed(self.root, self.pin)
        # Change only the historical source provenance and its dependent digests.
        historical = json.loads((self.root / cohort.CACHE / "audit.json").read_bytes())
        historical["settings"]["code"] = {"old.py": "c" * 64}
        old_hash = sha256(json.dumps(historical).encode()).hexdigest()
        validation = json.loads(self.frozen.read_bytes())["validation"] | {"audit_sha256": old_hash}
        previous = replace(
            self.pin,
            published_audit_sha256=old_hash,
            validation_sha256=sha256(json.dumps(validation, sort_keys=True).encode()).hexdigest(),
        )
        self.assertEqual(publish.reviewed(self.root, previous), reviewed)
        with (
            patch.object(contract, "load", return_value=previous),
            patch.object(probe, "connect", side_effect=AssertionError("opened inference pipe")),
            self.assertRaises(PipelineError) as failure,
        ):
            testing.run(self.root, "evaluate")
        self.assertIs(failure.exception.reason, Reason.ARCHIVED_EVALUATION)

    def test_pre_accelerator_proof_accepts_only_matching_host_cpu_evidence(self) -> None:
        frozen = json.loads(self.frozen.read_bytes())
        audit = json.loads(cohort.audit_bytes(self.root))
        del audit["settings"]["code"]
        validation = frozen["validation"].copy()
        del validation["audit_sha256"]
        runs = {side: json.loads(raw) for side, raw in fitting.BASELINE.read(self.root).items()}
        legacy = []
        for run in runs.values():
            old = run.copy()
            for key in ("execution", "revision", "code", "audit"):
                del old[key]
            legacy.append(old)
        original = {
            "sha256": frozen["sha256"],
            "audit": audit,
            "training": legacy,
            "validation": validation,
        }
        pin = replace(self.pin, reproduction_sha256=artifact.digest(original))
        cpu = {"device": "cpu", "hardware": platform.machine(), "precision": "float32"}
        for change in ({}, {"device": "mps:0"}, {"hardware": "other"}, {"precision": "float16"}):
            with self.subTest(change=change):
                for side, run in runs.items():
                    data = artifact.json_bytes(run | {"execution": cpu | change})
                    (self.root / f"view-{side}.json").write_bytes(data)
                    frozen["training"][str(side)] = sha256(data).hexdigest()
                self.frozen.write_bytes(artifact.json_bytes(frozen))
                if change:
                    with self.assertRaises(PipelineError):
                        publish.reviewed(self.root, pin)
                else:
                    publish.reviewed(self.root, pin)

    def test_only_exact_archive_bytes_allow_historical_sources(self) -> None:
        records = ("view-frozen.json", "view-64.json", "view-128.json", "view-cohort/audit.json")
        published = sha256(
            b"".join(sha256((self.root / name).read_bytes()).digest() for name in records)
        ).hexdigest()
        self.assertEqual(self.summary["published_records_sha256"], published)
        archived = replace(self.pin, published_records_sha256=published)
        reviewed = publish.reviewed(self.root, self.pin)
        with patch.object(fit, "provenance", return_value={"updated.py": "a" * 64}):
            self.assertEqual(publish.reviewed(self.root, archived), reviewed)
            with self.assertRaises(PipelineError) as failure:
                publish.reviewed(self.root, archived, require_current=True)
            self.assertIs(failure.exception.reason, Reason.ARCHIVED_EVALUATION)
            self.frozen.write_bytes(self.frozen.read_bytes() + b"\n")
            with self.assertRaises(PipelineError) as failure:
                publish.reviewed(self.root, archived)
            self.assertIs(failure.exception.reason, Reason.SOURCES_CHANGED)

    def test_invalid_pins_or_calibration_changes_cannot_pass_review(self) -> None:
        for invalid in (
            replace(self.pin, validation_sha256="0" * 64),
            replace(self.pin, reproduction_sha256="0" * 64),
            replace(self.pin, published_audit_sha256="0" * 64),
        ):
            with self.assertRaises(PipelineError):
                publish.reviewed(self.root, invalid)
        record = json.loads(self.frozen.read_bytes())
        record["validation"]["temperatures"][0] += 0.1
        self.frozen.write_text(json.dumps(record))
        with self.assertRaises(PipelineError) as failure:
            publish.reviewed(self.root, self.pin)
        self.assertIs(failure.exception.reason, Reason.FROZEN_RUN_CHANGED)

    def test_rehashing_the_unselected_training_history_cannot_change_it(self) -> None:
        record = json.loads(self.frozen.read_bytes())
        other = 128 if record["validation"]["side"] == 64 else 64
        trial = self.root / f"view-{other}.json"
        changed = json.loads(trial.read_bytes())
        changed["history"][0][0] += 0.25
        trial.write_text(json.dumps(changed))
        record["training"][str(other)] = sha256(trial.read_bytes()).hexdigest()
        self.frozen.write_text(json.dumps(record))
        with self.assertRaises(PipelineError) as failure:
            publish.reviewed(self.root, self.pin)
        self.assertIs(failure.exception.reason, Reason.FROZEN_RUN_CHANGED)

    def test_review_also_checks_the_unselected_checkpoint(self) -> None:
        selected = json.loads(self.frozen.read_bytes())["validation"]["side"]
        other = 128 if selected == 64 else 64
        (self.root / f"view-{other}.pt").write_bytes(b"changed")
        with self.assertRaises(PipelineError) as failure:
            publish.reviewed(self.root, self.pin)
        self.assertIs(failure.exception.reason, Reason.CHECKPOINT_CHANGED)

    def test_evaluation_retains_abstentions_and_is_single_use(self) -> None:
        pipe = probe.Pipe(BytesIO(), BytesIO())
        with (
            patch.object(contract, "load", return_value=self.pin),
            patch.object(raster, "examples", side_effect=examples),
            patch.object(probe, "connect", return_value=nullcontext(pipe)),
            patch.object(testing, "generated", return_value={}),
            patch.object(testing, "compare", side_effect=response) as compare,
        ):
            testing.run(self.root, "evaluate")
            self.assertEqual(compare.call_count, 11)
            report = json.loads((self.root / "view-evaluation.json").read_bytes())
            counts = report["sources"]["nih"]["counts"]
            self.assertEqual(counts["PA"]["PA"], 2)
            self.assertEqual(counts["AP"]["AP"], 2)
            self.assertEqual(counts["AP"]["UNCERTAIN"], 1)
            self.assertEqual(report["overall"]["low_contrast"], 1)
            self.assertEqual(report["overall"]["controls"]["classifier"]["auc"], 1.0)
            with self.assertRaises(FileExistsError):
                testing.run(self.root, "evaluate")
            self.assertEqual(compare.call_count, 11)

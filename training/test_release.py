"""Exercise publication and verification without downloading data or a model."""

import json
import unittest
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import tifffile
import torch
from PIL import Image

import artifact
import data
import fit
import network
import probe
import release
from contract import CONTRACT, TASKS, Split, Task
from errors import PipelineError, Reason


def generated_cohort(root: Path, task: Task) -> list[data.Sample]:
    rows = []
    side = CONTRACT.side
    with ZipFile(root / data.RELEASES[task].name, "w") as archive:
        for i in range(6):
            split: Split = "train" if i < 4 else "validation"
            member = f"{split}/image/{i}.png"
            # Small vertical shifts remain near-duplicates across the split.
            pixels = np.roll(probe.pattern(side, side), i * side // 6, axis=1)
            pixels[: side // 8] = 220 if i % 2 else 30
            blob = BytesIO()
            Image.fromarray(pixels).save(blob, format="PNG")
            archive.writestr(member, blob.getvalue())
            row = data.Sample(task, member, str(i), split, bool(i % 2), "", cluster=i)
            if task == "rotation":
                row.landmarks = (225, 285, 265 if i % 2 else 255)
            else:
                for kind, level in (("lung", 100), ("rib", 125)):
                    mask = np.zeros((side, side, 3), np.uint8)
                    mask[:, :, 1] = pixels > level
                    target = BytesIO()
                    tifffile.imwrite(target, mask, photometric="rgb")
                    archive.writestr(f"{split}/mask/{kind}/{kind}_{i}.tiff", target.getvalue())
            rows.append(row)
    return rows


def initialized(task: Task) -> network.Masks | network.Landmarks:
    # One epoch on stripes cannot learn a thin rib contour. Start the generated
    # fixture inside the rib gate so freeze can exercise threshold selection.
    net = network.estimator(task)
    if isinstance(net, network.Masks):
        with torch.no_grad():
            assert net.out.bias is not None
            net.out.bias[1] = -2
    return net


class Release(unittest.TestCase):
    def test_provenance_covers_every_pipeline_module(self) -> None:
        sources = {
            p.name for p in Path(__file__).parent.glob("*.py") if not p.name.startswith("test_")
        }
        self.assertSetEqual(sources, {name for name in release.SOURCES if name.endswith(".py")})

    def test_records_are_validated_before_loading_any_checkpoint(self) -> None:
        config = fit.Config(epochs=2)
        records = {
            task: {
                "task": task,
                "releases": fit.releases(),
                "config": asdict(config),
                "split": data.summary([]),
                "code": fit.provenance(fit.SOURCES),
                "history": [[0.1, 0.2], [0.3, 0.4]],
                "selected_epoch": 1,
                "checkpoint_sha256": "a" * 64,
            }
            for task in TASKS
        }
        with patch.object(fit, "Config", return_value=config):
            training = {task: artifact.json_bytes(record) for task, record in records.items()}
            self.assertEqual(release.check_training(training, {}), ["a" * 64] * len(TASKS))
            for field, value in (
                ("checkpoint_sha256", None),
                ("split", None),
                ("split", data.summary([]) | {"validation": None}),
                ("split", data.summary([]) | {"train": data.counts([]) | {"positive": True}}),
                ("history", [["0.1", "0.2"], [0.3, 0.4]]),
                ("selected_epoch", True),
                ("selected_epoch", 2),
            ):
                changed = records["inspiration"] | {field: value}
                training["inspiration"] = artifact.json_bytes(changed)
                with self.subTest(field=field):
                    with self.assertRaises(PipelineError) as failure:
                        release.check_training(training, {})
                    self.assertIs(failure.exception.reason, Reason.TRAINING_RECORD)

    def test_frozen_evaluation_cannot_be_overwritten(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "evaluation.json").touch()
            with self.assertRaises(FileExistsError):
                release.verify(root, "evaluate")

    def test_two_fits_freeze_reload_and_tamper_checks(self) -> None:
        cfg = fit.Config(epochs=1, batch=2, threads=1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cohorts = {task: generated_cohort(root, task) for task in TASKS}
            with (
                patch.object(data, "index", side_effect=lambda _, task: cohorts[task]),
                patch.object(fit, "Config", return_value=cfg),
                patch.object(fit, "estimator", side_effect=initialized),
            ):
                for task in TASKS:
                    fit.fit(root, task, cfg)
                frozen = release.freeze(root)
                with self.assertRaises(FileExistsError):
                    release.freeze(root)
                rules = replace(
                    CONTRACT.verification, validation_sha256=release.validation_digest(frozen)
                )
                reviewed = replace(
                    CONTRACT,
                    export=replace(CONTRACT.export, sha256=frozen["sha256"]),
                    verification=rules,
                )
                with (
                    patch.object(release, "CONTRACT", reviewed),
                ):
                    verified = release.reviewed_release(root, require_current=True)
                    net = release.frozen_model(root, verified)
                    self.assertEqual(
                        float(net.cutoff.item()), verified["thresholds"]["inspiration"]["model"]
                    )
                    record = root / "frozen.json"
                    original = record.read_bytes()
                    # Even a byte-identical source checkout must keep archived test data sealed.
                    blobs = [original, *((root / f"{task}.json").read_bytes() for task in TASKS)]
                    archive = sha256(b"".join(sha256(b).digest() for b in blobs)).hexdigest()
                    archived = replace(
                        reviewed, verification=replace(rules, published_records_sha256=archive)
                    )
                    with patch.object(release, "CONTRACT", archived):
                        self.assertEqual(release.reviewed_release(root), verified)
                        with self.assertRaises(PipelineError) as failure:
                            release.verify(root, "evaluate")
                        self.assertIs(failure.exception.reason, Reason.ARCHIVED_EVALUATION)
                    changed = json.loads(original)
                    changed["thresholds"]["rotation"]["border"] += 0.1
                    record.write_bytes(artifact.json_bytes(changed))
                    with self.assertRaises(ValueError):
                        release.benchmark(root)
                    record.write_bytes(original)
                    training = root / "inspiration.json"
                    training.write_bytes(training.read_bytes() + b" ")
                    with self.assertRaises(ValueError):
                        release.reviewed_release(root)
                    (root / "rotation.pt").write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        release.frozen_model(root, verified)

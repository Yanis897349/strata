"""Exercise publication and verification without downloading data or a model."""

import json
import unittest
from dataclasses import replace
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
from contract import CONTRACT, TASKS, Task


class Storage(unittest.TestCase):
    def test_concurrent_run_stops_before_any_work_and_releases_on_failure(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(KeyboardInterrupt), artifact.exclusive(root):
                with self.assertRaisesRegex(ValueError, "busy"), artifact.exclusive(root):
                    self.fail("second writer was admitted")
                raise KeyboardInterrupt
            with artifact.exclusive(root):
                self.assertEqual(list(root.iterdir()), [])

    def test_install_does_not_follow_a_link_or_write_into_a_checkout(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, other = root / "source", root / "other"
            source.write_bytes(b"generated")
            other.mkdir(mode=0o700)
            link = root / "models"
            link.symlink_to(other, target_is_directory=True)
            reviewed = replace(CONTRACT, sha256=sha256(source.read_bytes()).hexdigest())
            with patch.object(artifact, "CONTRACT", reviewed):
                for target in (link, link / "nested"):
                    with self.assertRaises(ValueError):
                        artifact.install(source, target)
                self.assertFalse(list(other.iterdir()))
                (other / ".git").mkdir()
                with self.assertRaises(ValueError):
                    artifact.install(source, other / "nested")
                self.assertFalse((other / "nested").exists())

    def test_interrupted_pair_only_accepts_identical_bytes_and_commits_once(self) -> None:
        with TemporaryDirectory() as folder:
            first, final = Path(folder) / "graph", Path(folder) / "record"
            artifact.publish(first, b"graph")
            with self.assertRaises(FileExistsError):
                artifact.publish_pair(first, b"other", final, b"record")
            self.assertFalse(final.exists())
            artifact.publish_pair(first, b"graph", final, b"record")
            with self.assertRaises(FileExistsError):
                artifact.publish_pair(first, b"graph", final, b"different")
            self.assertEqual(first.read_bytes(), b"graph")
            self.assertEqual(final.read_bytes(), b"record")


def generated_cohort(root: Path, task: Task) -> list[data.Sample]:
    rows = []
    side = CONTRACT.side
    with ZipFile(root / data.RELEASES[task].name, "w") as archive:
        for i in range(6):
            split: data.Split = "train" if i < 4 else "validation"
            member = f"{split}/image/{i}.png"
            pixels = np.roll(probe.pattern(side, side), i * 13, axis=0)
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
    def test_two_fits_freeze_reload_and_tamper_checks(self) -> None:
        cfg = fit.Config(epochs=1, batch=2, threads=1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cohorts = {task: generated_cohort(root, task) for task in TASKS}
            with (
                patch.object(data, "audit", return_value=cohorts),
                patch.object(fit, "Config", return_value=cfg),
                patch.object(fit, "estimator", side_effect=initialized),
                patch("builtins.print"),
            ):
                for task in TASKS:
                    fit.fit(root, task, cfg)
                frozen = release.freeze(root)
                with self.assertRaises(FileExistsError):
                    release.freeze(root)
                rules = replace(
                    CONTRACT.verification, validation_sha256=release.validation_digest(frozen)
                )
                reviewed = replace(CONTRACT, sha256=frozen["sha256"], verification=rules)
                with (
                    patch.object(artifact, "CONTRACT", reviewed),
                    patch.object(release, "CONTRACT", reviewed),
                ):
                    verified = release.reviewed_release(root, require_current=True)
                    net = release.frozen_model(root, verified)
                    self.assertEqual(
                        float(net.cutoff.item()), verified["thresholds"]["inspiration"]["model"]
                    )
                    record = root / "frozen.json"
                    original = record.read_bytes()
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

"""Check isolation and reporting on generated cohorts."""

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

import data
import evaluate
import metrics
import network
import probe
from acquire import Archive
from contract import Split, Task


def pinned[T: Archive | data.Release](root: Path, release: T) -> T:
    """Give a generated file its own expected length and digest."""
    payload = (root / release.name).read_bytes()
    return replace(release, size=len(payload), sha256=sha256(payload).hexdigest())


def generated_releases(root: Path) -> dict[Task, data.Release]:
    return {
        task: pinned(root, release)
        for task, release in data.RELEASES.items()
        if (root / release.name).is_file()
    }


def sample(i: int | str, patient: str, split: Split) -> data.Sample:
    return data.Sample("rotation", str(i), patient, split, positive=False, sex="synthetic")


class Cohorts(unittest.TestCase):
    def test_patient_and_pixel_components_across_all_three_splits(self) -> None:
        rows = data.partition(
            [
                sample(0, "a", "train"),
                sample(1, "a", "validation"),
                sample(2, "b", "train"),
                sample(3, "b", "train"),
                sample(4, "c", "test"),
                sample(5, "d", "test"),
                sample(6, "e", "train"),
                sample(7, "f", "train"),
                sample(8, "g", "train"),
            ]
        )
        self.assertEqual(rows[0].split, "validation")
        # A links to B through pixels and B links to the test set through another image.
        keep = data.isolate(rows, [1, 2, 2, 3, 3, 3, 4, 4, 5], [])
        self.assertEqual(keep, [rows[4], rows[5], rows[8]])
        self.assertEqual(len({row.cluster for row in rows[:6]}), 1)
        self.assertEqual(data.counts([rows[4], rows[5]])["clusters"], 1)

    def test_overlapping_test_subject_and_similarities_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            data.partition([sample(0, "a", "train"), sample(1, "a", "test")])
        x = np.arange(128, dtype=np.float64)
        pair = np.stack([x, 2 * x + 1])
        self.assertEqual(list(data.similar_pairs(pair)), [(0, 1)])

    def test_external_audit_checks_new_and_cross_pairs_across_block_boundaries(self) -> None:
        rng = np.random.default_rng(718)
        data_set = rng.normal(size=(2053, 32))
        data_set[[1, 2048, 2052]] = data_set[0]
        data_set[2051] = data_set[2049]
        pairs = list(data.similar_pairs(data_set))
        self.assertIn((2049, 2051), pairs)
        for n in (1, 2048, 2049, len(data_set)):
            self.assertEqual(
                list(data.similar_pairs(data_set, prefix=n)),
                [pair for pair in pairs if pair[0] < n],
            )
        for n in (True, 0, -1, len(data_set) + 1):
            with self.assertRaises(ValueError):
                list(data.similar_pairs(data_set, prefix=n))

    def test_cross_dataset_and_excluded_matches_remove_all_related_development_rows(self) -> None:
        rows = [
            sample(1, "p", "test"),
            sample(2, "p", "excluded"),
            sample(3, "x", "train"),
            sample(4, "x", "train"),
            sample(5, "p", "train"),
        ]
        for row in rows[2:]:
            row.task = "inspiration"
        # Only the excluded follow-up matches. The same ID in a different
        # collection does not imply the same participant.
        keep = data.isolate(rows, list(range(5)), [(1, 2)])
        self.assertEqual(keep, [rows[0], rows[4]])
        self.assertEqual(rows[0].cluster, rows[3].cluster)

    def test_foreground_is_the_union_of_both_sides(self) -> None:
        mask = np.ones((512, 512, 3), dtype=np.uint8)
        mask[:, :, 1:] = 0
        mask[0, 0, 1] = mask[1, 1, 2] = 1
        blob = BytesIO()
        tifffile.imwrite(blob, mask, photometric="rgb")
        with patch("data.ZipFile") as archive:
            archive.read.return_value = blob.getvalue()
            maps = data.masks(archive, sample("example/image/example.png", "a", "train"))
        self.assertEqual(maps.shape, (2, 512, 512))
        self.assertEqual(maps.sum(), 4)


class Reports(unittest.TestCase):
    def test_frozen_report_uses_rust_decisions_and_complete_denominator_without_retuning(
        self,
    ) -> None:
        rows, responses, votes = [], BytesIO(), []
        with TemporaryDirectory() as folder, torch.no_grad():
            root = Path(folder)
            with ZipFile(root / data.RELEASES["rotation"].name, "w") as archive:
                for i in range(8):
                    s = sample(i, str(i), "train" if i < 4 else "test")
                    s.cluster, s.positive = i, bool(i % 2)
                    s.landmarks = (243.5, 267.5, 255.5)
                    rows.append(s)
                    pixels = (probe.pattern(512, 512) // 2) + 100 * (i % 2)
                    buffer = BytesIO()
                    Image.fromarray(pixels).save(buffer, format="PNG")
                    archive.writestr(s.member, buffer.getvalue())
                    if s.split == "test":
                        votes.append([s.member] + ["Left rotate" if s.positive else "Normal"] * 20)
                        image = pixels.astype("<f4") / 255
                        responses.write(sha256(image.tobytes()).digest())
                        alpha = 0.3 if s.positive else 0.1
                        values = np.array([0.5, 0.2, 0.03, alpha + 0.00001, 0.1, 0.5], "<f4")
                        responses.write(values.tobytes() + bytes([1, int(s.positive)]))
                header = ["Image", *map(str, range(20))]
                archive.writestr(
                    "Dataset/human/visual_raters.csv",
                    "\n".join(",".join(r) for r in [header, *votes]),
                )
            responses.seek(0)
            pipe = probe.Pipe(stdin=BytesIO(), stdout=responses)

            class Generated(network.Quality):
                def forward(self, image: torch.Tensor) -> torch.Tensor:
                    alpha = 0.3 if image[0, 0, 0, 0] > 0 else 0.1
                    return torch.tensor([[0.5, 0.2, 0.03, alpha, 0.1, 0.5]])

            net = Generated(network.Masks(), network.Landmarks(), 0.5).eval()
            thresholds = evaluate.Thresholds(spatial=0.5, border=0.5, model=0.2)
            with (
                patch.dict(data.RELEASES, generated_releases(root)),
                patch.object(metrics, "cutoff", side_effect=AssertionError("retuning")),
                patch.object(net.rotation, "forward", return_value=torch.zeros(1, 3, 128)),
            ):
                result, _ = evaluate.report(
                    root, "rotation", rows, net, evaluate.HeldOut(pipe, thresholds)
                )
            self.assertGreater(result["max_abs_error"], 0)
            self.assertEqual(result["model"]["balanced_accuracy"], 1.0)
            self.assertEqual(result["model"]["images"], 4)
            self.assertEqual(result["model"]["paired_gain"], 0.0)
            self.assertEqual(result["readers"]["model_agrees"], 4)
            self.assertEqual(result["by_sex"]["unknown"]["images"], 4)
            self.assertEqual(result["pytorch_anatomy"]["horizontal_mae_px_ci95"], [8.0, 8.0])

    def test_reader_panel_matches_by_filename_and_keeps_ties_out_of_agreement(self) -> None:
        rows = [sample(i, str(i), "test") for i in range(3)]

        def votes(index: int, yes: int) -> dict[str, str]:
            return {
                "Image": str(index),
                **{str(i): "Left rotate" if i < yes else "Normal" for i in range(20)},
            }

        labels = np.array([False, True, True])
        decisions = np.array([0, 0, -1])
        archive = ZipFile(BytesIO(), "w")
        self.addCleanup(archive.close)
        with patch.object(data, "records", return_value=[votes(2, 11), votes(0, 0), votes(1, 10)]):
            result = evaluate.reader_agreement(archive, "rotation", rows, labels, decisions)
            self.assertEqual(result["tied"], 1)
            self.assertEqual(result["unanimous"], 1)
            self.assertEqual(result["model_agrees"], 1)
            self.assertEqual(result["decided_with_majority"], 1)
            self.assertEqual(result["reference_agrees"], 2)
        rows[2].split = "validation"
        with self.assertRaises(ValueError):
            evaluate.reader_agreement(archive, "rotation", rows, labels, decisions)

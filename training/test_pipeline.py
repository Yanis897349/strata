"""Only generated data, in memory or temporary owner-only directories."""

import struct
import unittest
import zlib
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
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
import evaluate
import fit
import metrics
import network
import probe
import release
import run
from contract import CONTRACT


def sample(i: int | str, patient: str, split: data.Split) -> data.Sample:
    return data.Sample("rotation", str(i), patient, split, False, "synthetic")


class Cohorts(unittest.TestCase):
    def test_rejects_unsupported_png_metadata_and_incomplete_files(self) -> None:
        image = Image.fromarray(probe.pattern(512, 512))
        exif = Image.Exif()
        exif[274] = 6
        for options in ({"exif": exif}, {"dpi": (120, 80)}, {"transparency": 23}):
            buf = BytesIO()
            image.save(buf, format="PNG", **options)
            with self.subTest(option=next(iter(options))), self.assertRaises(ValueError):
                data.decode(buf.getvalue(), "train")
        buf = BytesIO()
        image.save(buf, format="PNG")
        blob = buf.getvalue()

        def extra_chunk(kind: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(kind + payload).to_bytes(4, "big")
            return blob[:33] + len(payload).to_bytes(4, "big") + kind + payload + crc + blob[33:]

        # The desktop routes an ambiguous Part 10 preamble to the DICOM decoder.
        ambiguous = extra_chunk(b"tEXt", b"comment\0" + b"." * 79 + b"DICM")
        self.assertEqual(ambiguous[128:132], b"DICM")
        density = extra_chunk(b"pHYs", struct.pack(">IIB", 100_000_001, 100_000_000, 0))
        damaged = bytearray(blob)
        damaged[-13] ^= 1
        for invalid in (
            ambiguous,
            density,
            bytes(damaged),
            blob + blob,
            blob + b"extra",
            blob[:-4],
            blob[:-1] + b"\x00",
        ):
            with self.subTest(size=len(invalid)), self.assertRaises(ValueError):
                data.decode(invalid, "test")

    def test_reduced_contrast_threshold_includes_exactly_eight_gray_levels(self) -> None:
        pixels = np.full((data.SIDE, data.SIDE), 120, np.uint8)
        pixels[: data.SIDE // 2] = 136
        data.check_contrast(pixels)
        pixels[0, 0] = 135
        with self.assertRaisesRegex(ValueError, "contrast"):
            data.check_contrast(pixels)

    def test_private_workdir_cannot_be_created_inside_another_checkout(self) -> None:
        with TemporaryDirectory() as folder:
            repo = Path(folder)
            (repo / ".git").touch()  # a worktree can use a file
            with self.assertRaises(ValueError):
                artifact.private_directory(repo / "run")
            self.assertFalse((repo / "run").exists())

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
        self.assertEqual(data.similar_pairs(pair), [[0, 1]])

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

    def test_verified_acquisition_cleans_up_mismatches_and_reuses_valid_file(self) -> None:
        payload = b"synthetic"
        release = data.Release(0, "sample.zip", len(payload), sha256(payload).hexdigest())
        with TemporaryDirectory() as directory:
            root = artifact.private_directory(Path(directory))
            for bad in [b"", b"incorrect", b"out of bounds"]:
                with (
                    patch("data.urlopen", return_value=BytesIO(bad)),
                    self.assertRaises(ValueError),
                ):
                    release.fetch(root)
                self.assertFalse(list(root.iterdir()))
            with patch("data.urlopen", return_value=BytesIO(payload)) as request:
                release.fetch(root)
                release.fetch(root)
                request.assert_called_once()
            with self.assertRaises(ValueError):
                artifact.private_directory(Path(__file__).parent)

    def test_pixel_contract_and_only_lossless_training_channel_repair(self) -> None:
        image = np.zeros((513, 513), np.uint8)
        image[-2:, -2:] = [[0, 1], [0, 1]]
        result = data.reduce_pixels(image)
        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(result[-1, -1], 1)
        for dimensions in [(511, 512), (513, 700)]:
            with self.assertRaises(ValueError):
                data.reduce_pixels(np.zeros(dimensions, np.uint8))
        buffer = BytesIO()
        Image.fromarray(image).convert("RGBA").save(buffer, format="PNG")
        with self.assertRaises(ValueError):
            data.decode(buffer.getvalue(), "test")
        np.testing.assert_array_equal(data.decode(buffer.getvalue(), "train"), result)
        rgba = Image.fromarray(image).convert("RGBA")
        rgba.putpixel((1, 1), (0, 0, 1, 255))
        buffer = BytesIO()
        rgba.save(buffer, format="PNG")
        with self.assertRaises(ValueError):
            data.decode(buffer.getvalue(), "train")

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


class Evaluation(unittest.TestCase):
    def test_probe_refuses_stale_rules_before_sending_an_image(self) -> None:
        for stale in (b"", bytes(44), CONTRACT.source_sha256 + bytes(12)):
            request = BytesIO()
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                probe.handshake(probe.Pipe(request, BytesIO(stale)))
            self.assertEqual(request.getvalue(), b"SQA1")

    def test_cutoff_between_successive_fp32_values_keeps_the_positive_separate(self) -> None:
        a = np.float32(0.125)
        scores = np.array([a, np.nextafter(a, np.float32(2))])
        labels = np.array([False, True])
        threshold = np.float32(metrics.cutoff(labels, scores))
        np.testing.assert_array_equal(scores >= threshold, labels)

    def test_total_or_class_specific_abstention_preserves_denominators(self) -> None:
        labels = np.array([True, False])
        for decisions in [np.array([-1, -1]), np.array([-1, 0])]:
            result = metrics.estimates(
                labels, np.array([0.7, 0.2]), decisions, np.array([1, 2]), 50
            )
            self.assertEqual(result["images"], 2)
            self.assertEqual(result["abstained"], int((decisions < 0).sum()))
            self.assertEqual(result["fn"], 0)
            self.assertIsNone(result["balanced_accuracy"])
            self.assertIsNone(result["sensitivity"])
            self.assertIsNone(result["auroc"])
            self.assertEqual(result["valid_resamples"], 0)
            self.assertIsNone(result["specificity_ci95"])
            self.assertEqual(result["specificity"], 1.0 if decisions[1] == 0 else None)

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

            net = Generated(network.Masks(), network.Landmarks(), 0.5)
            thresholds = evaluate.Thresholds(spatial=0.5, border=0.5, model=0.2)
            with (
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

    def test_parity_requires_matching_input_values_and_decisions(self) -> None:
        image = np.array([[0.0, 0.5, 1.0]], dtype="<f4")
        output = np.array([0.5, 0.3, 0.06, 0.2, 0.12, 0.5], dtype="<f4")
        digest = sha256(image.tobytes()).digest()

        def check(
            header: bytes = digest,
            values: data.FloatImage = output,
            decisions: bytes = b"\x01\x01",
        ) -> tuple[data.FloatImage, float]:
            stream = probe.Pipe(
                stdin=BytesIO(), stdout=BytesIO(header + values.tobytes() + decisions)
            )
            return probe.compare(stream, b"generated", image, output)

        self.assertEqual(check()[1], 0.0)
        with self.assertRaises(ValueError):
            check(header=bytes(32))
        with self.assertRaises(ValueError):
            check(values=output + 0.0002)
        with self.assertRaises(ValueError):
            check(decisions=b"\x01\xff")
        crossed = output.copy()
        crossed[0] -= 0.00001
        with self.assertRaises(ValueError):
            check(values=crossed)

    def test_invalid_command_does_not_echo_an_accidental_path(self) -> None:
        with (
            patch("sys.argv", ["run.py", "--root", ".", "private-marker"]),
            patch("sys.stderr", new_callable=StringIO) as errors,
            patch("os.umask"),
            self.assertRaises(SystemExit) as exit_code,
        ):
            run.main()
        self.assertEqual(exit_code.exception.code, 2)
        self.assertNotIn("private-marker", errors.getvalue())

    def test_cli_errors_do_not_echo_private_paths_or_third_party_messages(self) -> None:
        argv = ["run.py", "--root", "private-marker", "audit"]
        with (
            patch("sys.argv", argv),
            patch("sys.stderr", new_callable=StringIO) as errors,
            patch.object(run, "execute", side_effect=ValueError("private-marker")),
            patch("os.umask"),
        ):
            self.assertEqual(run.main(), 1)
        self.assertIn("audit failed", errors.getvalue())
        self.assertNotIn("private-marker", errors.getvalue())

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

    def test_ties_inclusive_thresholds_independent_abstention_and_invalid_values(self) -> None:
        truth = np.array([False, True, False, True])
        self.assertEqual(metrics.cutoff(truth, np.array([0.0, 1.0, 2.0, 3.0])), 0.5)
        with self.assertRaises(ValueError):
            metrics.cutoff(truth, np.ones(4))
        values = np.array(
            [
                [0.5, 0.06, 0.001, 0.2, 0.04, 0.5],
                [0.4, 0.65, 0.12, 0.19, 0.32, 0.5],
                [0.4, 0.65, 0.12, 0.2, -0.02, 0.5],
                [0.4, 0.01, 0.12, 0.2, 0.1, 0.5],
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(metrics.signals(values), [[1, 1], [0, 0], [0, -1], [-1, 1]])
        values[0, 0] = np.nan
        with self.assertRaises(ValueError):
            metrics.signals(values)

    def test_paired_bootstrap_preserves_clusters_abstentions_and_score_ties(self) -> None:
        truth = np.array([True, True, False, False, False])
        scores = np.array([0.5, 0.5, 0.5, 0.5, 0.4])
        decisions = np.array([1, 1, 0, 0, -1])
        summary = metrics.estimates(truth, scores, decisions, [0, 0, 1, 1, 2], 500, 1 - decisions)
        self.assertEqual(summary["clusters"], 3)
        self.assertEqual(summary["abstained"], 1)
        valid = summary["valid_resamples"]
        assert isinstance(valid, int)
        self.assertLess(valid, 500)
        self.assertEqual(summary["auroc_ci95"], [0.5, 0.5])
        self.assertEqual(summary["paired_gain_ci95"], [1.0, 1.0])

    def test_border_control_is_blind_to_center(self) -> None:
        x = np.zeros((2, 512, 512), dtype=np.uint8)
        x[1, 128:384, 128:384] = 200
        y = np.array([False, True])
        np.testing.assert_array_equal(metrics.ridge(x, y, x, True), [0.5, 0.5])
        scores = metrics.ridge(x, y, x, False)
        self.assertLess(scores[0], scores[1])

    def test_install_refuses_changed_bytes_or_a_different_existing_model(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "generated"
            source.write_bytes(b"example")
            reviewed = replace(CONTRACT, sha256=sha256(source.read_bytes()).hexdigest())
            target = root / "local"
            with patch.object(artifact, "CONTRACT", reviewed):
                artifact.install(source, target)
                artifact.install(source, target)
                (target / CONTRACT.filename).write_bytes(b"other")
                with self.assertRaises(FileExistsError):
                    artifact.install(source, target)
                source.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    artifact.install(source, target)
                self.assertEqual((target / CONTRACT.filename).read_bytes(), b"other")

    def test_frozen_evaluation_cannot_be_overwritten(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "evaluation.json").touch()
            with self.assertRaises(FileExistsError):
                release.verify(root, "evaluate")


class Training(unittest.TestCase):
    def test_rotation_index_is_invariant_to_reflection_with_exchanged_clavicles(self) -> None:
        logits = torch.full((1, 3, 128), -100.0)
        logits[0, [0, 1, 2], [40, 70, 58]] = 0.0
        reflected = logits.flip(-1)[:, [1, 0, 2]]
        for x in [logits, reflected]:
            torch.testing.assert_close(network.rotation_values(x), torch.tensor([[0.2, 60 / 512]]))

    def test_fields_use_the_full_image_and_the_upper_central_crop(self) -> None:
        image = probe.pattern(512, 512).astype(np.float32) / 255
        tensor = torch.from_numpy(image)[None, None]
        whole = image.astype(np.float64).reshape(256, 2, 256, 2).mean((1, 3))
        for rotation, x in [(False, whole), (True, image[:256, 128:384].astype(np.float64))]:
            expected = (x - x.mean()) / np.sqrt(x.var() + 1e-4)
            actual = network.field(tensor, rotation)[0, 0].numpy()
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    def test_resume_restores_optimizer_schedule_and_random_stream(self) -> None:
        cfg = fit.Config(epochs=3, batch=2, threads=1)
        x = torch.linspace(-1, 1, 4 * 64 * 64).reshape(4, 1, 64, 64)
        y = (x[:, :, ::2, ::2] > 0).float().expand(-1, 2, -1, -1)
        with TemporaryDirectory() as directory:
            resume = Path(directory) / "state.pt"

            def train(signature: str) -> tuple[fit.Weights, int, fit.History]:
                fit.configure(cfg)
                return fit.train(network.Masks(), cfg, (x, y), (x, y), resume, signature)

            with (
                patch("builtins.print", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                train("same")
            with self.assertRaises(ValueError):
                train("different")
            resumed, epoch, history = train("same")
            resume.unlink()
            with patch("builtins.print"):
                uninterrupted, best, expected = train("same")
            self.assertEqual(epoch, best)
            self.assertEqual(history, expected)
            self.assertTrue(all(torch.equal(t, uninterrupted[k]) for k, t in resumed.items()))

    def test_generated_network_exports_six_measurements_without_external_files(self) -> None:
        import onnx

        fit.configure(fit.Config(threads=1))
        net = network.Quality(network.Masks(), network.Landmarks(), 0.25).eval()
        blob = release.export(net)
        graph = onnx.load_model_from_string(blob).graph
        shape = graph.output[0].type.tensor_type.shape.dim
        self.assertEqual([dim.dim_value for dim in shape], [1, 6])
        self.assertTrue(all(not n.metadata_props for n in graph.node))
        self.assertTrue(all(not t.external_data for t in graph.initializer))


if __name__ == "__main__":
    unittest.main()

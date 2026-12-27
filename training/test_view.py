"""Conditional references, supported decisions, and rejection before assessment."""

import json
import unittest
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
import torch

import execution
import preprocess
import probe
from contract import CONTRACT, INPUT_SHAPE
from errors import PipelineError, Reason
from test_execution import training_device
from view import cohort, contract, controls, fitting, model, publish, raster, scoring, testing
from view.contract import Decision, Thresholds
from view.sources import Case, Label, Part


class Learning(unittest.TestCase):
    def test_validation_rejects_bad_batches_before_concatenation(self) -> None:
        x = torch.ones(fitting.CONFIG.batch + 1, 1, cohort.SIDE, cohort.SIDE)
        classifier = model.Classifier(64).eval()
        n = fitting.CONFIG.batch
        for first, last in (
            (torch.ones(n, 3, dtype=torch.float16), torch.ones(1, 3)),
            (torch.ones(n - 1, 3), torch.ones(2, 3)),
        ):
            with (
                patch.object(classifier, "forward", side_effect=[first, last]),
                self.assertRaises(PipelineError) as error,
            ):
                fitting.logits(classifier, x)
            self.assertIs(error.exception.reason, Reason.INVALID_MODEL_OUTPUT)

    def test_invalid_training_rows_fail_before_broadcasting_or_masking(self) -> None:
        target = model.targets(torch.tensor([Label.PA, Label.LATERAL]))
        for logits, truth in (
            (torch.zeros(1, 3), target),
            (torch.zeros(2, 1), target),
            (torch.zeros_like(target), target.double()),
            (torch.zeros_like(target), torch.full_like(target, 0.5)),
            (torch.zeros_like(target), torch.full_like(target, -1)),
            (torch.zeros_like(target), torch.tensor([[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])),
        ):
            with self.subTest(shape=logits.shape), self.assertRaises(PipelineError):
                model.loss(logits, truth)
        for temperatures in ([True, 1.0, 1.0], [1.0, 1.0, 1e-60], [1.0, 1.0, float("inf")]):
            with self.assertRaises(PipelineError):
                model.Screen(model.Classifier(64), temperatures)

    def test_unknown_projections_have_zero_gradient(self) -> None:
        labels = torch.tensor(
            [Label.PA, Label.AP, Label.LATERAL, Label.OTHER, Label.FRONTAL, Label.CHEST]
        )
        logits = torch.zeros(6, 3, requires_grad=True)
        loss = model.loss(logits, model.targets(labels))
        torch.autograd.backward(loss)
        self.assertAlmostEqual(loss.item(), float(np.log(2)), places=6)
        assert logits.grad is not None
        np.testing.assert_array_equal(
            logits.grad.sign().int().numpy(),
            np.array(
                [[-1, -1, -1], [-1, -1, 1], [-1, 1, 0], [1, 0, 0], [-1, -1, 0], [-1, 0, 0]],
                np.int32,
            ),
            strict=True,
        )
        # Giving each sign equal weight makes the gradient sum to zero for a constant prediction.
        np.testing.assert_allclose(logits.grad.sum(0).numpy(), np.zeros(3), atol=1e-8, rtol=0)
        for bad in [
            torch.tensor([[0]]),
            torch.tensor([1.0]),
            torch.tensor([-1]),
            torch.tensor([6]),
        ]:
            with self.assertRaises(PipelineError):
                model.targets(bad)

    def test_distinct_resolutions_share_parameters_and_cannot_mutate_the_cache(self) -> None:
        torch.default_generator.manual_seed(4)
        x = torch.rand(6, 1, cohort.SIDE, cohort.SIDE)
        initial = x.clone()
        y = torch.arange(5).repeat(2)[:6]
        device = training_device()
        with execution.training(device, replace(fitting.CONFIG, threads=1)):
            train, refs = model.training_examples((x, y), device=device)
            self.assertEqual(len(train), 10)
            self.assertEqual(refs[-1].tolist(), [0, -1, -1])
            transformed, truth = model.augment(train, refs)
            for value in (train, refs, transformed, truth):
                self.assertEqual(value.device, device)
            self.assertEqual(transformed.shape, train.shape)
            self.assertTrue(torch.equal(truth, refs))
            self.assertTrue(torch.equal(x, initial))
        weights = []
        for side in (64, 128):
            with execution.training(device, replace(fitting.CONFIG, threads=1)):
                with device:
                    net = model.Classifier(side)
                weights.append(torch.nn.utils.parameters_to_vector(net.parameters()).detach())
                self.assertEqual(sum(p.numel() for p in net.parameters()), 150591)
                self.assertEqual(net(x.to(device)).shape, (6, 3))
        self.assertTrue(torch.equal(*weights))
        with self.assertRaises(PipelineError):
            model.Classifier(32)

    def test_inference_rejects_a_bad_input_or_any_invalid_output(self) -> None:
        net = model.Screen(model.Classifier(64), [1.0, 1.0, 1.0])
        x = torch.zeros(INPUT_SHAPE)
        with self.assertRaises(PipelineError):
            net.predict(x)
        net.eval()
        for bad in [x.repeat(2, 1, 1, 1), x + float("nan"), x - 1, x.double(), x[0]]:
            with self.assertRaises(PipelineError) as failure:
                net.predict(bad)
            self.assertIs(failure.exception.reason, Reason.INVALID_MODEL_INPUT)
        for output in [
            torch.zeros(2, 3),
            torch.zeros(1, 4),
            torch.zeros(1, 3).double(),
            torch.tensor([[0.0, float("nan"), 1.0]]),
            torch.tensor([[0.0, 0.0, 1.1]]),
        ]:
            with (
                patch.object(net, "forward", return_value=output),
                self.assertRaises(PipelineError) as failure,
            ):
                net.predict(x)
            self.assertIs(failure.exception.reason, Reason.INVALID_MODEL_OUTPUT)


class Decisions(unittest.TestCase):
    def test_contract_bounds_must_remain_distinct_in_the_runtime_precision(self) -> None:
        spec = json.loads(contract.SPEC.read_bytes())
        for name, value in (
            ("ap", 1e-200),
            ("chest", 0.500000001),
            ("lateral", 0.499999999),
            ("pa", 0.999999999),
            ("other", True),
        ):
            raw = spec | {"thresholds": spec["thresholds"] | {name: value}}
            with self.subTest(field=name):
                with (
                    patch.object(Path, "read_bytes", return_value=json.dumps(raw).encode()),
                    self.assertRaises(PipelineError) as failure,
                ):
                    contract.load()
                self.assertIs(failure.exception.reason, Reason.INVALID_CONTRACT)

    def test_calibration_rejects_unknown_codes_and_invalid_parent_decisions(self) -> None:
        scores = np.zeros((2, 3), np.float32)
        with self.assertRaises(PipelineError):
            scoring.calibrate(scores, np.array([Label.AP, 200], np.int64))
        partial = np.array([Label.CHEST, Label.OTHER], np.int64)
        for invalid in ([0, 1, 1], [1, 0, 1], [-1, 0, -1], [1, -1, 0], [0, -1, 4]):
            with self.subTest(levels=invalid), self.assertRaises(PipelineError):
                scoring.summarize(partial, np.array([invalid, [0, -1, -1]], np.int8))

    def test_orientation_uses_only_initially_accepted_reference_pas(self) -> None:
        # A top-left marker drives this synthetic classifier. The first image
        # has it in all corners except the bottom right.
        x = torch.ones(3, 1, 128, 128)
        x[0, 0, -1, -1] = 0
        x[1, 0, 0, 0] = 0

        def marker(_: model.Classifier, fields: torch.Tensor) -> torch.Tensor:
            z = torch.full((len(fields), 3), 10.0)
            z[:, 2] = fields[:, 0, 0, 0] * 20 - 10
            return z

        labels = np.array([Label.PA, Label.PA, Label.AP], np.int64)
        chosen = np.array([Decision.PA, Decision.AP, Decision.PA], np.int8)
        screen = model.Screen(model.Classifier(64), [1.0] * 3).eval()
        with patch.object(fitting, "logits", side_effect=marker):
            report = publish.stress_tests(screen, x, labels, chosen, contract.load().thresholds)
        self.assertEqual(
            report["orientation"],
            {"accepted_pa": 1, "clockwise": 1, "upside_down": 0, "mirrored": 1},
        )
        self.assertEqual(report["masked_corners"]["changed"], 2)
        self.assertEqual(x.count_nonzero(), x.numel() - 2)

    def test_shared_fp32_boundaries_and_uncertainty(self) -> None:
        cases = json.loads(Path(__file__).with_name("view-v1-cases.json").read_bytes())
        inputs, expected = zip(*cases["decisions"], strict=True)
        scores = np.array(inputs, np.float32)
        rules = contract.load().thresholds
        np.testing.assert_array_equal(
            scoring.decisions(scores, rules), np.array(expected, np.int8), strict=True
        )
        for bad in [
            scores[0],
            cast(scoring.Scores, scores.astype(np.float64)),
            scores[:, :2],
            scores[:0],
            np.array([[0.0, 1.0, np.nan]], np.float32),
            np.array([[0.0, 1.0, 1.01]], np.float32),
        ]:
            with self.assertRaises(PipelineError):
                scoring.decisions(bad, rules)
        for key in asdict(rules):
            with self.assertRaises(PipelineError):
                Thresholds(**(asdict(rules) | {key: 0.5}))

    def test_cutoff_uses_only_ap_denominator_and_keeps_exactly_one_percent(self) -> None:
        scores = np.zeros((101, 3), np.float32)
        scores[:, :2] = 1
        scores[:3, 2] = [0.97, 0.99, 0.8]
        reference = np.full(101, Label.AP, np.int64)
        reference[0] = Label.PA
        self.assertEqual(scoring.calibrate(scores, reference).pa, 0.85)
        self.assertEqual(scoring.calibrate(scores[:-1], reference[:-1]).pa, 0.995)
        # Even a large PA score cannot bypass an uncertain parent.
        scores[1, 1] = 0.4
        self.assertEqual(scoring.calibrate(scores, reference).pa, 0.8)
        scores[1] = 1
        with self.assertRaises(PipelineError) as failure:
            scoring.calibrate(scores[:-1], reference[:-1])
        self.assertIs(failure.exception.reason, Reason.NO_THRESHOLD)

    def test_partial_references_and_upstream_abstentions_have_explicit_denominators(self) -> None:
        y = np.arange(6, dtype=np.int64)
        p = np.array(
            [[1, 1, 1], [0.4, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 0], [1, 1, 1]], np.float32
        )
        _, stages = scoring.summarize(y, scoring.levels(p, contract.load().thresholds))
        self.assertEqual([s["images"] for s in stages.values()], [6, 4, 2])
        self.assertEqual([s["abstained"] for s in stages.values()], [1, 1, 1])
        self.assertEqual(stages["pa"]["tp"], 1)
        self.assertEqual(stages["pa"]["tn"], 0)
        stats = scoring.calibration(y, p)
        self.assertEqual(stats["pa"]["brier"], 0)
        self.assertAlmostEqual(stats["chest"]["brier"], 0.36 / 6)
        self.assertAlmostEqual(stats["chest"]["ece"], 0.6 / 6)
        targets = model.targets(torch.from_numpy(y))
        logits = targets * 4 - 2
        self.assertEqual(scoring.temperatures(logits, torch.from_numpy(y)), [0.5] * 3)
        with self.assertRaises(PipelineError):
            scoring.temperatures(logits[:2], torch.from_numpy(y[:2]))

    def test_bootstrap_resamples_groups_together_and_auc_counts_ties(self) -> None:
        labels = np.array([True, False, True, False])
        interval = scoring.interval(labels, np.array([0, 0, 0, 1], np.int64), repeats=200)
        self.assertEqual(interval["groups"], 2)
        self.assertEqual(interval["ci95"], [0.0, 2 / 3])
        # Both groups have exactly one hit per two images. Repeated draws
        # cannot estimate uncertainty even though the individual labels vary.
        self.assertIsNone(scoring.interval(labels, np.array([0, 0, 1, 1], np.int64))["ci95"])
        self.assertIsNone(
            scoring.interval(np.zeros_like(labels), np.arange(4, dtype=np.int64))["ci95"]
        )
        # Scores of 2 and 3 beat one and two negatives, with one tie.
        self.assertEqual(controls.auc(labels, np.array([2.0, 1.0, 3.0, 2.0])), 3.5 / 4)

    def test_controls_never_treat_an_unlabeled_projection_as_ap(self) -> None:
        scores = np.zeros((3, 3), np.float32)
        fields = np.zeros((3, 16, 16), np.float64)
        labels = np.array([Label.PA, Label.AP, Label.FRONTAL], np.int64)
        cutoffs = {"border": 0.2, "field": 0.5, "classifier": 0.7}
        with patch.object(cohort, "development", side_effect=AssertionError("opened cache")):
            with self.assertRaises(PipelineError):
                controls.evaluate(Path(), fields, labels, scores, cutoffs)
            for bad in ({"border": True}, {"classifier": 1.1}, {"field": float("nan")}):
                with self.assertRaises(PipelineError):
                    controls.evaluate(Path(), fields[:2], labels[:2], scores[:2], cutoffs | bad)
            scores[2, 2] = np.nan
            with self.assertRaises(PipelineError):
                controls.calibrate(Path(), torch.zeros(3, 1, 128, 128), labels, scores)


class Parity(unittest.TestCase):
    def test_rejects_invalid_rows_before_stacking_can_promote_their_dtype(self) -> None:
        example = raster.Example(
            Case("generated", "sample", Label.AP, Part.TEST),
            np.zeros((512, 512), np.uint8),
            None,
            usable=True,
        )
        screen = model.Screen(model.Classifier(64), [1.0] * 3)
        engine = testing.Engine(probe.Pipe(BytesIO(), BytesIO()), contract.load(), screen)
        record = testing.Record(engine)
        scores = np.ones(3, np.float32)
        with patch.object(testing, "compare", return_value=(scores, scores, 0.0)):
            record.observe(example)
        for bad in (
            (scores.astype(np.float16), scores, 0.0),
            (scores, scores.astype(np.float16), 0.0),
            (scores, scores[None], 0.0),
            (scores, scores, float("nan")),
            None,
        ):
            with (
                patch.object(testing, "compare", return_value=bad),
                self.assertRaises(PipelineError),
            ):
                record.observe(example)
        output = record.finish(np.array([False, True]))
        self.assertEqual(
            output.decisions.tolist(), [contract.Decision.UNCERTAIN, contract.Decision.PA]
        )
        self.assertTrue(np.isnan(output.probabilities[0]).all())

    def test_image_frames_cannot_end_the_session_or_exceed_the_viewer_bound(self) -> None:
        sent = BytesIO()
        pipe = probe.Pipe(sent, BytesIO())
        with patch.object(preprocess, "IMAGE_RULES", replace(preprocess.IMAGE_RULES, max_bytes=3)):
            for blob in (b"", b"1234"):
                with self.assertRaises(PipelineError):
                    pipe.send(blob)
            pipe.send(b"abc")
        self.assertEqual(sent.getvalue(), b"\x03\0\0\0abc")

    def test_older_handshake_or_changed_decision_fails_even_when_scores_are_close(self) -> None:
        pin = contract.load()
        header = CONTRACT.export.source_sha256 + preprocess.IMAGE_RULES.source_sha256
        with self.assertRaises(PipelineError):
            probe.handshake(probe.Pipe(BytesIO(), BytesIO(header)), pin)
        stream = BytesIO()
        probe.handshake(probe.Pipe(stream, BytesIO(header + pin.export.source_sha256)), pin)
        self.assertEqual(stream.getvalue(), b"SVW1")
        net = model.Screen(model.Classifier(64), [1.0, 1.0, 1.0]).eval()
        case = Case("generated", "example", Label.OTHER, Part.TEST)
        pixels = probe.pattern(512, 512)
        example = raster.Example(case, pixels, None, usable=True)
        digest = sha256((pixels.astype("<f4") / 255).tobytes()).digest()
        threshold = np.float32(pin.thresholds.pa)
        expected = torch.tensor([[1.0, 1.0, threshold]])
        output = testing.RESPONSE.pack(digest, 1.0, 1.0, threshold, Decision.PA)
        with (
            patch.object(net, "predict", return_value=expected.repeat(2, 1)),
            self.assertRaises(PipelineError) as failure,
        ):
            testing.compare(probe.Pipe(BytesIO(), BytesIO(b"\x01" + output)), pin, net, example)
        self.assertIs(failure.exception.reason, Reason.COMPARISON_SHAPE)
        for raw, choice in [
            (threshold, Decision.UNCERTAIN),
            (np.nextafter(threshold, np.float32(0)), Decision.PA),
        ]:
            output = testing.RESPONSE.pack(digest, 1.0, 1.0, raw, choice)
            with (
                patch.object(net, "predict", return_value=expected),
                self.assertRaises(PipelineError) as failure,
            ):
                testing.compare(probe.Pipe(BytesIO(), BytesIO(b"\x01" + output)), pin, net, example)
            self.assertIs(failure.exception.reason, Reason.PARITY_MISMATCH)
        flat = raster.Example(case, np.zeros_like(pixels), None, usable=False)
        self.assertIsNone(testing.compare(probe.Pipe(BytesIO(), BytesIO(b"\0")), pin, net, flat))
        with self.assertRaises(PipelineError):
            testing.compare(probe.Pipe(BytesIO(), BytesIO(b"\0")), pin, net, example)

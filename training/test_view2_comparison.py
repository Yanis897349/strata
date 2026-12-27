"""Independent checks of paired comparisons and the research probe."""

import json
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

import preprocess
import probe
from contract import CONTRACT
from errors import PipelineError, Reason
from test_view_pipeline import response
from view import cohort, contract, model, raster, scoring
from view.sources import Case, Label, Part
from view.testing import Engine
from view2 import (
    comparison,
    testing,
)


class Comparison(unittest.TestCase):
    def test_rejects_mislabeled_engines_or_bad_groups_before_reading_the_stream(self) -> None:
        pipe = probe.Pipe(BytesIO(), BytesIO())
        screen = model.Screen(model.Classifier(64), [1.0] * 3)
        v1 = Engine(pipe, contract.load(), screen)
        v2 = Engine(pipe, contract.load(contract.RESEARCH_SPEC), screen)
        index = (np.arange(1, dtype=np.int64), "0" * 64)
        invalid: list[dict[contract.Version, Engine]] = [
            {},
            {"v1": v1},
            {"v2": v1},
            {"v1": v2, "v2": v1},
        ]
        with patch("view2.external.identity", side_effect=AssertionError("accessed stream")):
            stream = [
                raster.Example(
                    Case("generated", "sample", Label.AP, Part.TEST),
                    np.zeros((512, 512), np.uint8),
                    None,
                    usable=True,
                )
            ]
            for engines in invalid:
                with self.assertRaises(PipelineError) as failure:
                    testing.compare(stream, index, engines)
                self.assertIs(failure.exception.reason, Reason.INVALID_CONTRACT)
            for groups in (index[0][:0], -index[0] - 1, index[0][:, None], np.zeros(1, bool)):
                with self.assertRaises(PipelineError) as failure:
                    testing.compare(stream, (groups, index[1]), {"v2": v2})
                self.assertIs(failure.exception.reason, Reason.INVALID_GROUPS)

    def test_paired_intervals_resample_groups_not_independent_images_or_models(self) -> None:
        groups = np.array([0, 0, 0, 1], np.int64)
        a = np.array([True, False, True, False])
        b = np.array([False, False, True, True])
        self.assertEqual(
            comparison.paired(a, b, groups),
            {"only_v1": 1, "only_v2": 1, "difference": 0.0, "ci95": [-1 / 3, 1.0]},
        )
        self.assertIsNone(comparison.paired(a, a, groups)["ci95"])
        self.assertIsNone(comparison.paired(a, b, groups * 0)["ci95"])
        with self.assertRaises(PipelineError):
            comparison.paired(a[:-1], b, groups)

    def test_release_targets_use_every_original_image_and_integer_bounds(self) -> None:
        for label, exact, miss in (
            (Label.PA, 80, 79),
            (Label.AP, 2, 3),
            (Label.LATERAL, 1, 2),
            (Label.OTHER, 1, 2),
        ):
            self.assertTrue(comparison.meets_target(label, exact, 100))
            self.assertFalse(comparison.meets_target(label, miss, 100))
        with self.assertRaises(PipelineError):
            comparison.meets_target(Label.CHEST, 3, 3)
        with self.assertRaises(PipelineError):
            comparison.meets_target(Label.OTHER, 0, 0)

    def test_one_source_can_fail_even_when_pooled_admissions_look_safe(self) -> None:
        # Only one error among 51 APs, all from one small stratum.
        labels = [Label.AP] * 51 + [Label.PA, Label.LATERAL, Label.OTHER, Label.FRONTAL]
        stream = [
            raster.Example(
                Case("small" if i == 0 else "big", str(i), label, Part.TEST),
                np.zeros((512, 512), np.uint8),
                None,
                usable=i != 1,
            )
            for i, label in enumerate(labels)
        ]
        pin = contract.load()
        pipe = probe.Pipe(BytesIO(), BytesIO())
        a = Engine(pipe, pin, model.Screen(model.Classifier(64), [1.0] * 3))
        b = Engine(
            pipe,
            contract.load(contract.RESEARCH_SPEC),
            model.Screen(model.Classifier(128), [1.0] * 3),
        )

        def answer(
            p: probe.Pipe, spec: contract.ViewContract, net: model.Screen, item: raster.Example
        ) -> tuple[scoring.Scores, scoring.Scores, float] | None:
            if net is b.net and item.case.source == "small":
                scores = np.ones(3, np.float32)
                return scores, scores, 0.0
            return response(p, spec, net, item)

        signature = sha256(b"".join(map(cohort.identity, stream))).hexdigest()
        index = np.arange(len(stream), dtype=np.int64), signature
        with patch("view.testing.compare", side_effect=answer):
            engines: dict[contract.Version, Engine] = {"v1": a, "v2": b}
            report = testing.compare(stream, index, engines)
            for changed in (stream[1:], stream[::-1], stream + stream[:1]):
                with self.assertRaises(PipelineError):
                    testing.compare(changed, index, engines)
        self.assertEqual(report["missed_targets"], {"v1": [], "v2": ["small/AP"]})
        self.assertEqual(report["low_contrast"], 1)
        overall = report["overall"]
        assert isinstance(overall, dict)
        self.assertEqual(overall["v2"]["counts"]["AP"]["UNCERTAIN"], 1)
        self.assertEqual(overall["v2"]["called_pa"]["AP"]["images"], 51)
        self.assertEqual(overall["paired_pa"]["AP"]["difference"], 1 / 51)
        self.assertNotIn("FRONTAL", overall["paired_pa"])

    def test_v2_boundary_cases_and_protocol_are_bound_to_the_research_pin(self) -> None:
        spec = contract.load(contract.RESEARCH_SPEC)
        path = Path(__file__).parent / "view2/view-v2-cases.json"
        inputs, expected = zip(*json.loads(path.read_bytes())["decisions"], strict=True)
        np.testing.assert_array_equal(
            scoring.decisions(np.array(inputs, np.float32), spec.thresholds),
            np.array(expected, np.int8),
            strict=True,
        )
        header = CONTRACT.export.source_sha256 + preprocess.IMAGE_RULES.source_sha256
        with self.assertRaises(PipelineError):
            probe.handshake(
                probe.Pipe(BytesIO(), BytesIO(header + contract.load().export.source_sha256)), spec
            )
        request = BytesIO()
        probe.handshake(probe.Pipe(request, BytesIO(header + spec.export.source_sha256)), spec)
        self.assertEqual(request.getvalue(), b"SVW2")

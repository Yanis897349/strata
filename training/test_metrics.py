"""Check decision thresholds, resampling and baseline estimates."""

import unittest
from itertools import pairwise

import numpy as np

import measurements
import metrics
from errors import PipelineError, Reason


class Metrics(unittest.TestCase):
    def test_invalid_groups_or_decisions_cannot_be_counted_as_cases(self) -> None:
        labels = np.array([False, True])
        with self.assertRaises(PipelineError):
            metrics.confusion(labels, labels.copy())
        with self.assertRaises(PipelineError):
            metrics.estimates(
                labels, labels.astype(float), labels.astype(np.int8), [0, 1], 0, labels
            )
        for invalid in (np.array([0.0, np.nan]), np.array([True, False])):
            with self.assertRaises(PipelineError):
                metrics.bootstrap(invalid, 1)
        with self.assertRaises(PipelineError):
            metrics.bootstrap([0, 1], repeats=True)
        with self.assertRaises(PipelineError):
            metrics.means([{"value": 1.0}], [1, 2], 1)

    def test_cutoff_between_successive_fp32_values_keeps_the_positive_separate(self) -> None:
        a = np.float32(0.125)
        scores = np.array([a, np.nextafter(a, np.float32(2))])
        labels = np.array([False, True])
        threshold = np.float32(metrics.cutoff(labels, scores))
        np.testing.assert_array_equal(scores >= threshold, labels)

    def test_sweeping_scores_matches_independent_exhaustive_thresholds(self) -> None:
        rng = np.random.default_rng(3)
        for dtype in (np.float32, np.float64):
            for _ in range(50):
                scores: metrics.Scores = rng.integers(-8, 8, size=100).astype(dtype)
                truth = rng.random(100) < 0.3
                a = int(truth.sum())
                b = len(truth) - a
                values = np.unique(scores)
                # Enumerate every threshold, including ties in both criteria.
                options = []
                for low, high in pairwise(values):
                    threshold = float((low + high) / 2)
                    tp = int(np.sum(scores[truth] >= threshold))
                    tn = int(np.sum(scores[~truth] < threshold))
                    options.append((-(tp * b + tn * a), abs(tp * b - tn * a), threshold))
                self.assertEqual(metrics.cutoff(truth, scores), min(options)[2])
            small = np.finfo(dtype).smallest_subnormal
            for low in (-small, dtype(0), 2 * small):
                pair: metrics.Scores = np.array([low, np.nextafter(low, dtype(1))], dtype)
                labels = np.array([False, True])
                self.assertEqual(metrics.cutoff(labels, pair), pair[1])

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

    def test_threshold_ties_and_constant_scores(self) -> None:
        truth = np.array([False, True, False, True])
        self.assertEqual(metrics.cutoff(truth, np.array([0.0, 1.0, 2.0, 3.0])), 0.5)
        with self.assertRaises(ValueError):
            metrics.cutoff(truth, np.ones(4))

    def test_invalid_measurements_fail_the_whole_check(self) -> None:
        values = np.full((2, 6), 0.25, dtype=np.float32)
        values[0, 0] = np.nan
        with self.assertRaises(PipelineError) as failure:
            measurements.signals(values)
        self.assertIs(failure.exception.reason, Reason.INVALID_MODEL_OUTPUT)
        with self.assertRaises(PipelineError) as failure:
            measurements.signals(values[:0])
        self.assertIs(failure.exception.reason, Reason.MEASUREMENT_SHAPE)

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

    def test_control_requires_aligned_grayscale_batches_before_reshaping(self) -> None:
        x = np.zeros((2, 512, 512), dtype=np.uint8)
        y = np.array([False, True])
        for train, labels, images in (
            (x.reshape(2, -1), y, x),
            (x, y, x.reshape(2, 1024, 256)),
            (x, y[:, None], x),
            (x, y[:1], x),
        ):
            with (
                self.subTest(train=train.shape, labels=labels.shape, images=images.shape),
                self.assertRaises(PipelineError),
            ):
                metrics.ridge(train, labels, images, border=True)

    def test_border_control_is_blind_to_center(self) -> None:
        x = np.zeros((2, 512, 512), dtype=np.uint8)
        x[1, 128:384, 128:384] = 200
        y = np.array([False, True])
        np.testing.assert_array_equal(metrics.ridge(x, y, x, border=True), [0.5, 0.5])
        scores = metrics.ridge(x, y, x, border=False)
        self.assertLess(scores[0], scores[1])

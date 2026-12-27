"""Generated selection, calibration and training record checks."""

import json
import unittest
from collections.abc import Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import artifact
from errors import PipelineError, Reason
from test_execution import training_device
from test_view_pipeline import examples
from view import cohort, contract, model, raster, scoring
from view import fitting as reference
from view.sources import Case, Label, Part
from view2 import (
    Arm,
    bedside,
    development,
    fitting,
    outpatient,
    presentation,
    publish,
    selection,
    study,
    testing,
)
from view2.presentation import Mode


class Development(unittest.TestCase):
    def test_augmentation_is_paired_and_never_changes_the_references(self) -> None:
        x = torch.linspace(0, 1, 128).expand(8, 1, 128, -1).clone()
        original = x.clone()
        y = model.targets(torch.arange(8) % 6)
        branches = []
        for simulate in (False, True):
            torch.default_generator.manual_seed(3097)
            changed, target = fitting.augment(x, y, simulate=simulate)
            self.assertIs(target, y)
            self.assertEqual(changed.shape, x.shape)
            self.assertTrue(changed.isfinite().all())
            branches.append((changed, torch.randperm(32)))
        self.assertTrue(torch.equal(branches[0][1], branches[1][1]))
        self.assertFalse(torch.equal(branches[0][0], branches[1][0]))
        self.assertTrue(torch.equal(x, original))

    def test_consistency_penalty_ignores_unknown_projection_and_requires_pairs(self) -> None:
        y = model.targets(torch.tensor([Label.FRONTAL, Label.AP] * 2))
        z = torch.zeros((4, 3))
        z[0, 2] = 10  # A partial reference, so no gradient on the PA head.
        z[1, 2] = 2
        z.requires_grad_()
        loss = fitting.consistent_loss(z, y)
        shift = 1 / (1 + np.exp(-1.0)) - 0.5
        # Two known heads on the frontal and three on the AP.
        expected = float(model.loss(z.detach(), y)) + 2 * shift**2 / 5
        self.assertAlmostEqual(float(loss.detach()), expected, places=6)
        torch.autograd.backward(loss)
        self.assertIsNotNone(z.grad)
        assert z.grad is not None
        self.assertEqual(float(z.grad[0, 2]), 0.0)
        with self.assertRaises(PipelineError):
            fitting.consistent_loss(
                z, y.roll(1, dims=0).index_select(0, torch.tensor([0, 1, 3, 2]))
            )
        with self.assertRaises(PipelineError):
            fitting.consistent_loss(z[:3], y[:3])

    def test_shifted_coverage_can_outweigh_a_better_loss_on_clean_fields(self) -> None:
        fields = torch.zeros(3, 1, cohort.SIDE, cohort.SIDE)
        y = torch.tensor([Label.PA, Label.AP, Label.AP], dtype=torch.int64)
        reliable = torch.tensor([[10.0, 10.0, 4.0], [10.0, 10.0, -4.0], [10.0, 10.0, -4.0]])
        fragile = reliable * 2
        failed = fragile.clone()
        failed[0, 2] = -10
        # The lower-loss arm and its blend lose the PA after the acquisition change.
        with patch(
            "view.fitting.logits",
            side_effect=[fragile, reliable, failed, reliable] + [reliable] * 6,
        ):
            nets: dict[Arm, model.Classifier] = {
                "standard": model.Classifier(128),
                "compact": model.Classifier(64),
            }
            chosen = selection.select((fields, y, 1), nets)
        standard, compact = chosen.trials["standard"], chosen.trials["compact"]
        assert standard is not None and compact is not None
        self.assertLess(standard["loss"], compact["loss"])
        self.assertEqual(chosen.members, ("compact",))
        self.assertIs(chosen.mode, Mode.SINGLE)

    def test_infeasible_is_distinct_from_feasible_but_zero_retention(self) -> None:
        x = torch.zeros(3, 1, cohort.SIDE, cohort.SIDE)
        y = torch.tensor([Label.PA, Label.AP, Label.AP])
        bad = torch.full((3, 3), 16.0)
        nets: dict[Arm, model.Classifier] = {"standard": model.Classifier(128)}
        with (
            patch("view.fitting.logits", return_value=bad),
            self.assertRaises(PipelineError) as failure,
        ):
            selection.select((x, y, 1), nets)
        self.assertIs(failure.exception.reason, Reason.NO_THRESHOLD)
        # The AP domain cap is feasible, even though no PA was retained.
        empty = -bad
        with patch("view.fitting.logits", side_effect=[empty, empty] + [bad] * 6):
            chosen = selection.select((x, y, 1), nets)
        trial = chosen.trials["standard"]
        assert trial is not None
        self.assertEqual(trial["pa_retained"], 0.0)
        self.assertIsNone(chosen.presentations[Mode.FOUR])
        self.assertIs(chosen.mode, Mode.SINGLE)

    def test_ensemble_order_matches_the_archive_even_with_reversed_input(self) -> None:
        fields = torch.zeros(3, 1, cohort.SIDE, cohort.SIDE)
        sample = (fields, torch.tensor([Label.PA, Label.AP, Label.AP]), 1)
        nets: dict[Arm, model.Classifier] = {
            "standard": model.Classifier(128),
            "compact": model.Classifier(64),
        }
        # Each arm violates an AP limit. Only their average is feasible.
        scores = torch.tensor([[8.0, 8.0, 7.0], [8.0, 8.0, 16.0], [8.0, 8.0, -20.0]])

        def logits(net: model.Classifier, _: torch.Tensor) -> torch.Tensor:
            return scores if net.side == 64 else scores[[0, 2, 1]]

        with patch("view.fitting.logits", side_effect=logits):
            first = selection.select(sample, nets)
            second = selection.select(sample, dict(reversed(nets.items())))
            self.assertEqual(first.members, ("standard", "compact"))
            self.assertEqual(first, second)
            with self.assertRaises(PipelineError):
                selection.select(sample, {"compact": nets["standard"]})

    def test_worse_ap_domain_contributes_even_with_many_easy_examples(self) -> None:
        y = torch.tensor([Label.PA, Label.AP, Label.AP, Label.AP], dtype=torch.int64)
        z = torch.zeros(4, 3)
        z[:, 2] = torch.tensor([0.0, -3.0, -3.0, 2.0])
        target = model.targets(y)
        expected = 0.85 * model.loss(z, target).item() + 0.15 * np.log1p(np.exp(2.0))
        self.assertAlmostEqual(fitting.objective(z, target, 1).item(), expected, places=6)
        # Swap which domain has the hard examples.
        z[:, 2] *= -1
        expected = 0.85 * model.loss(z, target).item() + 0.15 * np.log1p(np.exp(3.0))
        self.assertAlmostEqual(fitting.objective(z, target, 1).item(), expected, places=6)

    def test_invalid_ap_domains_are_rejected_before_averaging(self) -> None:
        z = torch.zeros(3, 3)
        target = model.targets(torch.tensor([Label.PA, Label.AP, Label.AP]))
        for count in (0, -1, True, 2):
            with self.subTest(count=count), self.assertRaises(PipelineError):
                fitting.objective(z, target, count)
        with self.assertRaises(PipelineError):
            fitting.objective(z, target.flip(0), 1)

    def test_no_feasible_pooled_control_cannot_veto_a_valid_site_cutoff(self) -> None:
        y = torch.tensor([Label.PA, Label.AP, Label.LATERAL, Label.OTHER, Label.AP])
        z = (2 * model.targets(y) - 1).clamp(-1, 1) * 16
        # The hard AP clears the largest threshold on the v1 grid (0.999).
        z[1, 2] = 7.5
        x = torch.zeros(len(y), 1, cohort.SIDE, cohort.SIDE)
        with (
            patch("view.fitting.logits", return_value=z),
            patch.object(scoring, "temperatures", return_value=[1.0] * 3),
        ):
            _, info = selection.calibrate(
                (x, y, 1), ("standard",), {"standard": model.Classifier(128)}, mode=Mode.SINGLE
            )
        reports, cutoffs = info["decisions"], info["thresholds"]
        assert isinstance(reports, dict) and isinstance(cutoffs, dict)
        self.assertIsNone(reports["pooled_rule"])
        self.assertEqual(cutoffs["pa"], 0.9995)
        self.assertEqual(reports["selected"]["nih_ap"], 0)

    def test_cutoff_requires_enough_pa_and_separate_natural_and_shifted_ap_budgets(self) -> None:
        labels = np.full(1005, Label.AP, np.int64)
        labels[:5] = Label.PA
        p = np.ones((len(labels), 3), np.float32)
        p[4:, 2] = 0
        p[[5, -1], 2] = 0.9
        # One false acceptance in each 500, exactly four of five PAs.
        self.assertEqual(selection.cutoff(labels, p, p, 500).pa, 0.80)
        p[-1, 2] = 0
        p[6, 2] = 0.8
        # Pooling would accept 2/1000. One domain has 2/500.
        self.assertEqual(selection.cutoff(labels, p, p, 500).pa, 0.8001)
        shifted = p.copy()
        shifted[-3:, 2] = 0.90
        self.assertEqual(selection.cutoff(labels, p, shifted, 500).pa, 0.9001)
        p[3, 2] = 0.90
        with self.assertRaises(PipelineError) as failure:
            selection.cutoff(labels, p, shifted, 500)
        self.assertIs(failure.exception.reason, Reason.NO_THRESHOLD)
        labels[-1] = Label.FRONTAL
        with self.assertRaises(PipelineError) as failure:
            selection.cutoff(labels, p, shifted, 500)
        self.assertIs(failure.exception.reason, Reason.INVALID_COHORT)

    def test_inference_pairs_share_weights_and_preserve_the_original_field(self) -> None:
        net = model.Classifier(64).eval()
        fields = torch.rand((2, 1, 128, 128), generator=torch.Generator().manual_seed(710))
        original = fields.clone()
        cleared = fields.clone()
        # Independently construct the 21-square corner masks at pooled resolution.
        for band in (slice(21), slice(107, 128)):
            cleared[:, :, band, :21] = 0
            cleared[:, :, band, 107:] = 0
        with torch.no_grad():
            a, b = net(fields), net(fields.flip(-1))
            c, d = net(cleared), net(cleared.flip(-1))
            for mode, expected in (
                (Mode.SINGLE, a),
                (Mode.MIRROR, (a + b) / 2),
                (Mode.CORNERS, (a + c) / 2),
                (Mode.FOUR, ((a + b) + (c + d)) / 4),
            ):
                candidate = presentation.classifier([net], mode)
                self.assertEqual(
                    list(map(id, net.parameters())), list(map(id, candidate.parameters()))
                )
                torch.testing.assert_close(candidate(fields), expected, rtol=0, atol=0)
                if mode in (Mode.MIRROR, Mode.FOUR):
                    torch.testing.assert_close(candidate(fields.flip(-1)), expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(fields, original))
        for count, raw_mode in (
            (2, "four"),
            (1, "unknown"),
            (0, "single"),
            (4, "single"),
            (1, True),
        ):
            with self.assertRaises(PipelineError):
                presentation.checked_mode(raw_mode, count)

    def test_extra_passes_must_improve_both_presentations_at_the_same_ap_limits(self) -> None:
        x = torch.zeros(7, 1, 128, 128)
        y = torch.tensor([Label.PA] * 5 + [Label.AP] * 2, dtype=torch.int64)

        def offers(n: int) -> torch.Tensor:
            scores = torch.full((7, 3), 8.0)
            scores[n:5, 2] = 0.0
            scores[5:, 2] = -8.0
            return scores

        # Mirroring helps only unmodified PAs. The four-pass arm admits all
        # PAs but assigns 0.73 to both APs, increasing the selection loss.
        high_loss = offers(5)
        high_loss[5:, 2] = 1.0
        with patch(
            "view.fitting.logits",
            side_effect=[
                offers(3),
                offers(3),
                offers(5),
                offers(3),
                offers(4),
                offers(4),
                high_loss,
                high_loss,
            ],
        ):
            chosen = selection.select((x, y, 1), {"consistent": model.Classifier(128)})
        four, single = chosen.presentations[Mode.FOUR], chosen.presentations[Mode.SINGLE]
        assert four is not None and single is not None
        self.assertGreater(four["score"], single["score"])
        self.assertIs(chosen.mode, Mode.CORNERS)

    def test_export_uses_mean_logits_before_temperature_and_sigmoid(self) -> None:
        members = [model.Classifier(128), model.Classifier(64)]
        with torch.no_grad():
            for member, bias in zip(members, (0, 4), strict=True):
                layer = member.features[-1]
                assert isinstance(layer, torch.nn.Linear)
                layer.weight.zero_()
                layer.bias.fill_(bias)
        screen = model.Screen(presentation.classifier(members, Mode.SINGLE), [0.5, 1.0, 2.0]).eval()
        out = screen.predict(torch.zeros(1, 1, 512, 512))
        torch.testing.assert_close(out, torch.tensor([[4.0, 2.0, 1.0]]).sigmoid(), atol=0, rtol=0)


def supplemental() -> Iterator[raster.Example]:
    rng = np.random.default_rng(981)
    for source, part, label in (
        ("shenzhen", Part.TRAIN, Label.PA),
        ("aachen", Part.TRAIN, Label.AP),
        ("aachen", Part.SELECT, Label.AP),
        ("aachen", Part.CALIBRATE, Label.AP),
    ):
        yield raster.Example(
            Case(source, f"generated-{part}", label, part),
            rng.integers(0, 255, (512, 512), np.uint8),
            None,
            usable=True,
        )


class TrainingRecord(unittest.TestCase):
    def setUp(self) -> None:
        pa, *aps = supplemental()
        self.enterContext(patch.object(outpatient, "examples", return_value=[pa]))
        self.enterContext(patch.object(bedside, "examples", return_value=aps))

    def test_an_ap_label_alone_cannot_establish_the_held_out_source(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _, *aps = supplemental()
            original = aps[1]
            for bad in (
                replace(original.case, source="nih"),
                replace(original.case, part=Part.TEST),
                replace(original.case, label=Label.PA),
            ):
                with (
                    self.subTest(case=bad),
                    patch.object(raster, "examples", side_effect=examples),
                    patch.object(
                        bedside, "examples", return_value=[*aps, replace(original, case=bad)]
                    ),
                    self.assertRaises(PipelineError) as failure,
                ):
                    cohort.prepare(root, inputs=development.INPUTS)
                self.assertIs(failure.exception.reason, Reason.INVALID_COHORT)
                self.assertFalse((root / cohort.CACHE).exists())

    def test_equal_counts_cannot_hide_changes_to_the_baseline_cohort(self) -> None:
        with (
            TemporaryDirectory() as folder,
        ):
            prior = Path(folder)
            with patch.object(raster, "examples", side_effect=examples):
                cohort.prepare(prior)
            spec = replace(
                contract.load(),
                published_audit_sha256=sha256(cohort.audit_bytes(prior)).hexdigest(),
            )
            for change in ("none", "pixels", "reference", "regression"):
                root = artifact.private_directory(prior / change)
                items = list(examples(root, testing=False))
                if change == "pixels":
                    items[0] = replace(items[0], pixels=255 - items[0].pixels)
                elif change == "reference":
                    first, second = items[10:12]
                    items[10] = replace(first, case=replace(first.case, label=second.case.label))
                    items[11] = replace(second, case=replace(second.case, label=first.case.label))
                elif change == "regression":
                    items[-2], items[-3] = items[-3], items[-2]
                with patch.object(raster, "examples", return_value=iter(items)):
                    audit = cohort.prepare(root, inputs=development.INPUTS)
                if change == "none":
                    testing.same_base(root, audit, prior, spec)
                else:
                    with self.subTest(change=change), self.assertRaises(PipelineError) as error:
                        testing.same_base(root, audit, prior, spec)
                    self.assertIs(error.exception.reason, Reason.INVALID_COHORT)

    def test_only_the_research_contract_can_select_the_comparison_graph(self) -> None:
        research = Path(publish.__file__).with_name("view-v2.json")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            nested = root / "view2"
            nested.mkdir()
            (nested / research.name).write_bytes(research.read_bytes())
            (root / research.name).write_bytes(
                contract.SPEC.read_bytes().replace(b"view-v1.onnx", b"view-v2.onnx")
            )
            with patch.object(contract, "RESEARCH_SPEC", nested / research.name):
                self.assertEqual(study.reviewed().candidate, contract.load(research))
                altered = json.loads(research.read_bytes())
                altered["thresholds"]["pa"] = 0.75
                (nested / research.name).write_bytes(artifact.json_bytes(altered))
                with self.assertRaises(PipelineError) as error:
                    study.reviewed()
                self.assertIs(error.exception.reason, Reason.INVALID_CONTRACT)
                (nested / research.name).unlink()
                with self.assertRaises(FileNotFoundError):
                    study.reviewed()

    def test_real_fits_and_export_are_bound_to_all_histories_not_only_winners(self) -> None:
        config = replace(reference.CONFIG, epochs=1, batch=8, threads=1)
        with (
            TemporaryDirectory() as folder,
            patch.object(raster, "examples", side_effect=examples),
            patch.object(reference, "CONFIG", config),
        ):
            root = Path(folder)
            cohort.prepare(root, inputs=development.INPUTS)
            for name in fitting.CANDIDATES.names:
                fitting.train(root, name, device=training_device())
            # Random generated images carry no projection signal. Inject
            # clearly separated synthetic logits for the operating-point
            # calculation only, retaining the actual trained export.
            calibrate = selection.calibrate

            def controlled(
                sample: development.Sample,
                members: tuple[Arm, ...],
                nets: dict[Arm, model.Classifier],
                *,
                mode: Mode,
            ) -> tuple[model.Screen, dict[str, object]]:
                synthetic = (2 * model.targets(sample[1]) - 1).clamp(-1, 1) * 8
                with patch("view.fitting.logits", return_value=synthetic):
                    return calibrate(sample, members, nets, mode=mode)

            with patch.object(selection, "calibrate", side_effect=controlled):
                summary = publish.freeze(root)
            pin_file = root / "view-v2.json"
            pin_file.write_bytes(artifact.json_bytes(summary["candidate"]))
            spec = contract.load(pin_file)
            checked = publish.reviewed(root, spec, evaluation=True)
            self.assertEqual(checked.load(root).predict(torch.zeros(1, 1, 512, 512)).shape, (1, 3))
            with self.assertRaises(FileExistsError):
                publish.freeze(root)
            with patch.object(publish, "SOURCES", ()):
                publish.reviewed(root, spec)
                with self.assertRaises(PipelineError) as failure:
                    publish.reviewed(root, spec, evaluation=True)
                self.assertIs(failure.exception.reason, Reason.SOURCES_CHANGED)
            for key in fitting.CANDIDATES.names:
                path = root / f"view2-{key}.pt"
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with self.assertRaises(PipelineError) as failure:
                    publish.reviewed(root, spec)
                self.assertIs(failure.exception.reason, Reason.CHECKPOINT_CHANGED)
                path.write_bytes(original)
            (root / study.REPORT).write_bytes(b"completed")
            with self.assertRaises(FileExistsError):
                testing.evaluate(root, root)

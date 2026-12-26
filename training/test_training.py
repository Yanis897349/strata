"""Exercise model fitting, single-image inference and export on generated tensors."""

import unittest
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from numpy.typing import NDArray

import data
import fit
import network
import preprocess
import probe
import release
from contract import Task
from errors import PipelineError, Reason


class Training(unittest.TestCase):
    def test_invalid_configuration_cannot_change_the_random_stream(self) -> None:
        invalid: tuple[Callable[[], fit.Config], ...] = (
            lambda: fit.Config(seed=True),
            lambda: fit.Config(seed=2**64),
            lambda: fit.Config(weight_decay=True),
            lambda: fit.Config(learning_rate=True),
            lambda: fit.Config(learning_rate=float("nan")),
            lambda: fit.Config(threads=0),
        )
        for build in invalid:
            with patch("fit.torch.manual_seed") as seed, self.assertRaises(PipelineError) as error:
                fit.configure(build())
            seed.assert_not_called()
            self.assertIs(error.exception.reason, Reason.TRAINING_CONFIG)

    def test_empty_development_partition_reports_the_split_failure(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with ZipFile(root / data.RELEASES["rotation"].name, "w") as archive:
                archive.writestr("excluded", b"unused")
            with self.assertRaises(PipelineError) as failure:
                fit.development(root, "rotation", [])
            self.assertIs(failure.exception.reason, Reason.EMPTY_PARTITION)

    def test_optimizer_rejects_misaligned_or_empty_data_before_using_randomness(self) -> None:
        cfg = fit.Config(epochs=1)
        x = torch.zeros(2, 1, 64, 64)
        y = torch.zeros(2, 2, 32, 32)
        net = network.Masks()
        with TemporaryDirectory() as folder:
            for train, valid in (
                ((x, y[:1]), (x, y)),
                ((x, y), (x, y[0:1])),
                ((x, y), (x[:0], y[:0])),
            ):
                with self.subTest(train=train[1].shape, valid=valid[1].shape):
                    state = torch.get_rng_state()
                    with self.assertRaises(PipelineError):
                        fit.train(net, cfg, train, valid, Path(folder) / "resume.pt", "same")
                    self.assertTrue(torch.equal(state, torch.get_rng_state()))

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
        fields: dict[Task, NDArray[np.float64]] = {
            "inspiration": whole,
            "rotation": image[:256, 128:384].astype(np.float64),
        }
        for task, x in fields.items():
            expected = (x - x.mean()) / np.sqrt(x.var() + 1e-4)
            actual = network.field(tensor, task)[0, 0].numpy()
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    def test_resume_restores_optimizer_schedule_and_random_stream(self) -> None:
        cfg = fit.Config(epochs=3, batch=2, threads=1)
        x = torch.linspace(-1, 1, 4 * 64 * 64).reshape(4, 1, 64, 64)
        y = (x[:, :, ::2, ::2] > 0).float().expand(-1, 2, -1, -1)
        with TemporaryDirectory() as directory:
            resume = Path(directory) / "state.pt"

            def train(
                signature: str,
                on_checkpoint: Callable[[fit.CheckpointProgress], None] | None = None,
            ) -> tuple[fit.Weights, int, fit.History]:
                fit.configure(cfg)
                return fit.train(
                    network.Masks(),
                    cfg,
                    (x, y),
                    (x, y),
                    resume,
                    signature,
                    on_checkpoint=on_checkpoint,
                )

            def interrupt(progress: fit.CheckpointProgress) -> None:
                self.assertTrue(resume.is_file())
                self.assertEqual(progress.epoch, 1)
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                train("same", interrupt)
            with self.assertRaises(ValueError):
                train("different")
            state = torch.load(resume, weights_only=True)
            key = next(iter(state["best"]))
            optimizer = state["optimizer"]
            (group,) = optimizer["param_groups"]
            buffers = optimizer["state"]
            for corrupt in (
                {"epoch": True},
                {"history": [[0.25, float("nan")]]},
                {"history": [[0.25, 0.9], [0.25, 0.2]], "epoch": 1},
                {"best": state["best"] | {key: torch.zeros(1)}},
                {"model": state["model"] | {key: state["model"][key].double()}},
                {"schedule": state["schedule"] | {"last_epoch": True}},
                {"schedule": state["schedule"] | {"T_max": float(cfg.epochs)}},
                {"optimizer": optimizer | {"param_groups": [group | {"lr": 0.0}]}},
                {"optimizer": optimizer | {"param_groups": [group | {"weight_decay": 1.0}]}},
                {
                    "optimizer": optimizer
                    | {"state": buffers | {0: buffers[0] | {"step": torch.tensor(0.0)}}}
                },
                {"rng": state["rng"][:8]},
            ):
                with (
                    patch("fit.torch.load", return_value=state | corrupt),
                    self.assertRaises(PipelineError) as failure,
                ):
                    train("same")
                self.assertIs(failure.exception.reason, Reason.INVALID_RESUME)
            resumed, epoch, history = train("same")
            resume.unlink()
            uninterrupted, best, expected = train("same")
            self.assertEqual(epoch, best)
            self.assertEqual(history, expected)
            self.assertTrue(all(torch.equal(t, uninterrupted[k]) for k, t in resumed.items()))


class Inference(unittest.TestCase):
    def test_single_image_inference_owns_its_gradient_context(self) -> None:
        fit.configure(fit.Config(threads=1))
        net = network.Quality(network.Masks(), network.Landmarks(), 0.25).eval()
        image = torch.from_numpy(preprocess.normalize(probe.pattern(512, 512)))[None, None]
        with torch.enable_grad():
            output = net.measure_one(image)
            self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(output.shape, (6,))
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(output[-1], 0.25)

    def test_invalid_input_is_rejected_before_inference(self) -> None:
        net = network.Quality(network.Masks(), network.Landmarks(), 0.25).eval()
        image = torch.zeros(1, 1, 512, 512)
        for invalid in (
            image[0],
            image.double(),
            torch.full_like(image, torch.nan),
            torch.full_like(image, -0.1),
            torch.full_like(image, 1.1),
        ):
            with (
                self.subTest(shape=invalid.shape, dtype=invalid.dtype),
                patch.object(net, "forward", side_effect=AssertionError("ran the model")),
            ):
                with self.assertRaises(PipelineError) as failure:
                    net.measure_one(invalid)
                self.assertIs(failure.exception.reason, Reason.INVALID_MODEL_INPUT)

    def test_inference_rejects_training_mode_and_invalid_graph_values(self) -> None:
        net = network.Quality(network.Masks(), network.Landmarks(), 0.25)
        image = torch.zeros(1, 1, 512, 512)
        with (
            patch.object(net, "forward", side_effect=AssertionError("updated batch statistics")),
            self.assertRaises(PipelineError),
        ):
            net.measure_one(image)
        net.eval()
        for value in (torch.nan, torch.inf, -0.1, 1.1):
            with (
                patch.object(net, "forward", return_value=torch.full((1, 6), value)),
                self.assertRaises(PipelineError),
            ):
                net.measure_one(image)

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

    def test_export_rejects_an_incompatible_but_well_formed_graph(self) -> None:
        class WrongBatch(network.Quality):
            def forward(self, image: torch.Tensor) -> torch.Tensor:
                return super().forward(image).expand(2, -1)

        net = WrongBatch(network.Masks(), network.Landmarks(), 0.25).eval()
        with self.assertRaises(PipelineError) as failure:
            release.export(net)
        self.assertIs(failure.exception.reason, Reason.GRAPH_INTERFACE)

"""Exercise model fitting, single-image inference and export on generated tensors."""

import unittest
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from numpy.typing import NDArray

import checkpoint
import data
import execution
import fit
import network
import preprocess
import probe
import release
from contract import Task
from errors import PipelineError, Reason
from test_execution import training_device


def trial_for(directory: str, device: str) -> checkpoint.Trial:
    runtime = execution.Record(device=device, hardware="generated", precision="float32")
    return checkpoint.Trial(Path(directory) / "model.pt", runtime, fit.CONFIG, {})


class Training(unittest.TestCase):
    def test_invalid_configuration_cannot_change_the_random_stream(self) -> None:
        invalid: tuple[Callable[[], execution.Config], ...] = (
            lambda: replace(fit.CONFIG, seed=True),
            lambda: replace(fit.CONFIG, seed=2**64),
            lambda: replace(fit.CONFIG, weight_decay=True),
            lambda: replace(fit.CONFIG, learning_rate=True),
            lambda: replace(fit.CONFIG, learning_rate=float("nan")),
            lambda: replace(fit.CONFIG, threads=0),
        )
        for build in invalid:
            before = torch.get_rng_state()
            with self.assertRaises(PipelineError) as error:
                build().configure_cpu()
            self.assertTrue(torch.equal(torch.get_rng_state(), before))
            self.assertIs(error.exception.reason, Reason.TRAINING_CONFIG)

    def test_empty_development_partition_reports_the_split_failure(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with ZipFile(root / data.RELEASES["rotation"].name, "w") as archive:
                archive.writestr("excluded", b"unused")
            with self.assertRaises(PipelineError) as failure:
                fit.development(root, "rotation", [], device=torch.device("cpu"))
            self.assertIs(failure.exception.reason, Reason.EMPTY_PARTITION)

    def test_optimizer_rejects_misaligned_or_empty_data_before_using_randomness(self) -> None:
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
                        fit.train(
                            net,
                            train,
                            valid,
                            trial_for(folder, "cpu"),
                        )
                    self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_optimizer_rejects_cpu_data_for_a_gpu_fit(self) -> None:
        batch = (torch.zeros(2, 1, 64, 64), torch.zeros(2, 2, 32, 32))
        with TemporaryDirectory() as folder, self.assertRaises(PipelineError) as failure:
            fit.train(
                network.Masks(),
                batch,
                batch,
                trial_for(folder, "cuda:0"),
            )
        self.assertIs(failure.exception.reason, Reason.DEVICE_MISMATCH)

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
        cfg = replace(fit.CONFIG, epochs=3, batch=2, threads=1)
        device = training_device()
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "state.pt"
            resume = Path(directory) / "state.resume.pt"

            def train(
                signature: str,
                on_checkpoint: Callable[[fit.CheckpointProgress], None] | None = None,
            ) -> checkpoint.Result:
                plan = checkpoint.Plan({"state": "state"}, "name", cfg, {"case": signature})
                with plan.begin(destination.parent, "state", device) as trial:
                    x = torch.linspace(-1, 1, 5 * 64 * 64, device=device).reshape(5, 1, 64, 64)
                    y = (x[:, :, ::2, ::2] > 0).float().expand(-1, 2, -1, -1)
                    with device:
                        model = network.Masks()
                    result = fit.train(
                        model,
                        (x, y),
                        (x, y),
                        trial,
                        on_checkpoint=on_checkpoint,
                    )
                self.assertTrue(all(t.device == device for t in model.state_dict().values()))
                self.assertTrue(all(t.device.type == "cpu" for t in result.weights.values()))
                return result

            def interrupt(progress: fit.CheckpointProgress) -> None:
                self.assertTrue(resume.is_file())
                self.assertEqual(progress.epoch, 1)
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                train("same", interrupt)
            with self.assertRaises(PipelineError) as failure:
                train("different")
            self.assertIs(failure.exception.reason, Reason.CHANGED_CONFIG)
            state = torch.load(resume, weights_only=True)
            self.assertEqual(state["rng"].keys(), {"cpu", device.type})
            self.assertTrue(all(t.device.type == "cpu" for t in state["model"].values()))
            original = resume.read_bytes()
            damaged = bytearray(original)
            stream = state["rng"][device.type].numpy().tobytes()
            damaged[original.index(stream)] ^= 1
            resume.write_bytes(damaged)
            with self.assertRaises(PipelineError) as failure:
                train("same")
            self.assertIs(failure.exception.reason, Reason.INVALID_RESUME)
            resume.write_bytes(original)
            self.assertIsNone(state["best"])
            key = next(iter(state["model"]))
            optimizer = state["optimizer"]
            (group,) = optimizer["param_groups"]
            buffers = optimizer["state"]
            for moments in buffers.values():
                self.assertTrue(all(t.device.type == "cpu" for t in moments.values()))
            for corrupt in (
                {"record": "invalid"},
                {"unexpected": True},
                {"selected_epoch": True},
                {"history": [[0.25, float("nan")]]},
                {"history": [[0.25, 0.9], [0.25, 0.2]], "selected_epoch": 1},
                {"best": state["model"] | {key: state["model"][key] + 1}},
                {"model": state["model"] | {key: state["model"][key].double()}},
                {"schedule": state["schedule"] | {"last_epoch": True}},
                {"schedule": state["schedule"] | {"T_max": float(cfg.epochs)}},
                {"optimizer": optimizer | {"unknown": True}},
                {"optimizer": optimizer | {"state": {float(k): v for k, v in buffers.items()}}},
                {"optimizer": optimizer | {"param_groups": [group | {"lr": 0.0}]}},
                {"optimizer": optimizer | {"param_groups": [group | {"weight_decay": 1.0}]}},
                {
                    "optimizer": optimizer
                    | {"state": buffers | {0: buffers[0] | {"step": torch.tensor(0.0)}}}
                },
                {"rng": state["rng"] | {device.type: state["rng"][device.type][:8]}},
                {"rng": state["rng"] | {"cpu": torch.Generator().manual_seed(9999).get_state()}},
                {"rng": state["rng"]["cpu"]},
            ):
                with (
                    patch("checkpoint.torch.load", return_value=state | corrupt),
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

    def test_interrupted_save_preserves_the_earlier_best_and_a_resumable_epoch(self) -> None:
        cfg = replace(fit.CONFIG, epochs=5, batch=2, threads=1)
        device = training_device()
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "tiny.pt"
            resume = destination.with_suffix(".resume.pt")

            def train(*, stop: bool = False) -> checkpoint.Result:
                plan = checkpoint.Plan({"tiny": "tiny"}, "name", cfg, {})
                with plan.begin(destination.parent, "tiny", device) as trial:
                    net = torch.nn.Linear(1, 1, device=device)
                    batch = (torch.ones(2, 1, device=device), torch.zeros(2, 1, device=device))
                    return fit.optimize(
                        net,
                        batch,
                        batch,
                        trial,
                        transform=lambda x, y: (x, y),
                        criterion=lambda output, target: (output - target).square().mean(),
                        # Force a tie so a later checkpoint has to preserve the first model.
                        metric=lambda output, _: output.new_zeros(()),
                        on_checkpoint=interrupt if stop else None,
                    )

            def interrupt(_: fit.CheckpointProgress) -> None:
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                train(stop=True)
            original = resume.read_bytes()
            first = torch.load(resume, weights_only=True)["model"]
            with (
                patch.object(torch.serialization, "get_crc32_options", return_value=False),
                self.assertRaises(PipelineError) as failure,
            ):
                train()
            self.assertIs(failure.exception.reason, Reason.CHECKPOINT_CHECKSUMS)
            self.assertEqual(resume.read_bytes(), original)
            trained = train()
            self.assertEqual(trained.selected, 1)
            self.assertNotEqual(resume.read_bytes(), original)
            restored = train()
            self.assertEqual(restored.history, trained.history)
            self.assertTrue(all(torch.equal(v, restored.weights[k]) for k, v in first.items()))


class Inference(unittest.TestCase):
    def test_single_image_inference_owns_its_gradient_context(self) -> None:
        replace(fit.CONFIG, threads=1).configure_cpu()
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

        replace(fit.CONFIG, threads=1).configure_cpu()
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

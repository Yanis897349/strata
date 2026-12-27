"""Exercise backend policy on every host. The generated fits use the requested test device."""

import os
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import execution
import fit
from errors import PipelineError, Reason


def training_device() -> torch.device:
    """The CPU suite is portable. A requested hardware check must actually run there."""
    match os.environ.get("STRATA_TEST_DEVICE", "cpu"):
        case ("cpu" | "mps" | "cuda") as device:
            return execution.select(device)
        case _:
            raise ValueError("Unsupported test device")


class Devices(unittest.TestCase):
    config = replace(fit.CONFIG, threads=1)

    def test_auto_selects_supported_hardware_and_explicit_requests_never_switch(self) -> None:
        with (
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
            patch.object(torch.backends.mps, "is_available", return_value=True) as mps,
            patch.object(torch.version, "cuda", None),
            patch.object(torch.cuda, "is_available", return_value=True) as cuda,
        ):
            self.assertEqual(execution.select("auto"), torch.device("mps:0"))
            with self.assertRaises(PipelineError) as failure:
                execution.select("cuda")
            self.assertIs(failure.exception.reason, Reason.CUDA_UNAVAILABLE)
            mps.return_value = False
            # An available ROCm runtime may also expose torch.cuda.is_available().
            with self.assertRaises(PipelineError) as failure:
                execution.select("auto")
            self.assertIs(failure.exception.reason, Reason.NO_GPU)
            with patch.object(torch.version, "cuda", "13.2"):
                self.assertEqual(execution.select("auto"), torch.device("cuda:0"))
                with self.assertRaises(PipelineError) as failure:
                    execution.select("mps")
                self.assertIs(failure.exception.reason, Reason.MPS_UNAVAILABLE)
                cuda.return_value = False
                with self.assertRaises(PipelineError) as failure:
                    execution.select("cuda")
                self.assertIs(failure.exception.reason, Reason.CUDA_UNAVAILABLE)

    def test_cpu_fitting_and_reference_setup_do_not_touch_accelerators(self) -> None:
        with (
            patch.object(torch.cuda, "is_available", side_effect=AssertionError),
            patch.object(torch.backends.mps, "is_available", side_effect=AssertionError),
        ):
            device = execution.select("cpu")
        with (
            patch.object(torch.cuda, "manual_seed", side_effect=AssertionError),
            patch.object(torch.cuda, "manual_seed_all", side_effect=AssertionError),
            patch.object(torch.mps, "manual_seed", side_effect=AssertionError),
        ):
            with execution.training(device, self.config) as record:
                self.assertEqual(record["device"], "cpu")
            self.assertEqual(set(execution.rng_state(device)), {"cpu"})
            first = torch.rand(16)
            self.config.configure_cpu()
            self.assertTrue(torch.equal(torch.rand(16), first))
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_unsafe_environment_is_rejected_before_any_device_work(self) -> None:
        for backend, option, reason in (
            ("mps", "PYTORCH_ENABLE_MPS_FALLBACK", Reason.MPS_OPTIONS),
            ("mps", "PYTORCH_MPS_FAST_MATH", Reason.MPS_OPTIONS),
            ("mps", "PYTORCH_MPS_PREFER_METAL", Reason.MPS_OPTIONS),
            ("cuda", "CUBLAS_WORKSPACE_CONFIG", Reason.CUDA_OPTIONS),
            ("cuda", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", Reason.CUDA_OPTIONS),
        ):
            with (
                self.subTest(option=option),
                patch.dict(os.environ, {option: "1"}),
                self.assertRaises(PipelineError) as failure,
                execution.training(torch.device(backend, 0), self.config),
            ):
                self.fail("Started training with unsafe settings")
            self.assertIs(failure.exception.reason, reason)

    def test_metal_dispatch_override_must_be_absent_even_if_zero(self) -> None:
        for value in ("0", ""):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, PYTORCH_MPS_PREFER_METAL=value),
                patch.object(
                    torch.mps, "manual_seed", side_effect=AssertionError("initialized MPS")
                ),
                self.assertRaises(PipelineError) as failure,
                execution.training(execution.MPS, self.config),
            ):
                self.fail("Accepted a dispatch override")
            self.assertIs(failure.exception.reason, Reason.MPS_OPTIONS)

    def test_training_cannot_claim_fp32_with_autocast_or_other_defaults(self) -> None:
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            self.assertRaises(PipelineError) as failure,
            execution.training(execution.CPU, self.config),
        ):
            self.fail("Accepted an autocast context")
        self.assertIs(failure.exception.reason, Reason.TRAINING_PRECISION)
        with (
            patch.object(torch, "get_default_dtype", return_value=torch.float64),
            self.assertRaises(PipelineError) as failure,
            execution.training(execution.CPU, self.config),
        ):
            self.fail("Accepted double precision")
        self.assertIs(failure.exception.reason, Reason.TRAINING_PRECISION)

    def test_unresolved_or_unrecordable_device_cannot_start_a_fit(self) -> None:
        for name in ("mps", "cuda", "cuda:1", "cpu:0", "meta"):
            with (
                self.subTest(device=name),
                self.assertRaises(PipelineError) as failure,
                execution.training(torch.device(name), self.config),
            ):
                self.fail("Accepted a device the verifier cannot recognize")
            self.assertIs(failure.exception.reason, Reason.TRAINING_CONFIG)

    def test_cuda_rejects_an_existing_incompatible_workspace_or_precision(self) -> None:
        with (
            patch.dict(os.environ),
            patch.object(torch.backends.cuda, "cublas_workspace_size", return_value=0),
        ):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
            with (
                self.assertRaises(PipelineError) as failure,
                execution.training(execution.CUDA, self.config),
            ):
                self.fail("Accepted wrong workspace")
            self.assertIs(failure.exception.reason, Reason.CUDA_OPTIONS)
            self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
            with (
                patch.object(torch.backends.cudnn, "conv", fp32_precision="tf32"),
                self.assertRaises(PipelineError) as failure,
                execution.training(execution.CUDA, self.config),
            ):
                self.fail("Accepted a TF32 convolution override")
            self.assertIs(failure.exception.reason, Reason.TRAINING_PRECISION)
            self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)

    def test_mps_fallback_is_rejected_even_after_a_previous_warning(self) -> None:
        previous = torch.is_warn_always_enabled()
        device = training_device()
        for _ in range(2):
            with (
                patch.dict(
                    os.environ,
                    PYTORCH_ENABLE_MPS_FALLBACK="0",
                    PYTORCH_MPS_FAST_MATH="0",
                ),
                self.assertRaises(PipelineError) as failure,
                execution._mps_policy(),
            ):
                self.assertTrue(torch.is_warn_always_enabled())
                if device == execution.MPS:
                    # PyTorch 2.16 registers embedding_renorm_ for CPU fallback
                    # even with PYTORCH_ENABLE_MPS_FALLBACK disabled.
                    torch.nn.functional.embedding(
                        torch.tensor([0, 1], device=device),
                        torch.ones(2, 2, device=device),
                        max_norm=1.0,
                    )
                else:
                    warnings.warn("An MPS kernel will fall back to run on the CPU.", stacklevel=1)
            self.assertIs(failure.exception.reason, Reason.MPS_FALLBACK)
            self.assertEqual(torch.is_warn_always_enabled(), previous)

    def test_cuda_policy_is_set_before_the_first_device_query(self) -> None:
        def capability(device: torch.device) -> tuple[int, int]:
            self.assertEqual(device, torch.device("cuda:0"))
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertFalse(torch.backends.cudnn.benchmark)
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "ieee")
            self.assertEqual(torch.backends.cudnn.fp32_precision, "ieee")
            return 9, 0

        with (
            patch.dict(os.environ),
            patch.object(torch.backends.cuda, "cublas_workspace_size", return_value=32 << 20),
            patch.object(torch.cuda, "device") as select,
            patch.object(torch.cuda, "manual_seed") as seed,
            patch.object(torch.cuda, "manual_seed_all", side_effect=AssertionError),
            patch.object(torch.cuda, "get_device_capability", side_effect=capability),
            patch.object(torch.cuda, "get_device_name", return_value="generated GPU"),
            patch.object(torch.backends.cudnn, "version", return_value=90000),
            patch.object(torch.version, "cuda", "13.2"),
        ):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
            previous = torch.backends.cudnn.fp32_precision
            with (
                self.assertRaises(KeyboardInterrupt),
                execution.training(torch.device("cuda:0"), self.config) as record,
            ):
                raise KeyboardInterrupt
            self.assertEqual(torch.backends.cudnn.fp32_precision, previous)
            self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
            select.assert_called_once_with(torch.device("cuda:0"))
            select.return_value.__exit__.assert_called_once()
            seed.assert_called_once_with(self.config.seed)
            self.assertEqual(record["device"], "cuda:0")
            self.assertIn("CUDA 13.2", record["hardware"])

    def test_pinned_wheels_accept_only_cpu_and_cuda_build_tags(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "requirements.txt"
            path.write_text("torch==2.16.0\n")
            for version in ("2.16.0", "2.16.0+cpu", "2.16.0+cu132"):
                with patch.object(fit, "version", return_value=version):
                    fit.check_versions(path)
            for version in ("2.16.1+cu132", "2.16.0+rocm", "2.16.0+cu132.local", "2.16.0+cu"):
                with (
                    patch.object(fit, "version", return_value=version),
                    self.assertRaises(PipelineError) as failure,
                ):
                    fit.check_versions(path)
                self.assertIs(failure.exception.reason, Reason.DEPENDENCY_VERSION)

    def test_resume_requires_both_random_streams_for_the_selected_device(self) -> None:
        device = torch.device("cuda:0")
        cpu = torch.get_rng_state()
        accelerator = cpu.clone()
        with (
            patch.object(torch.cuda, "get_rng_state", return_value=accelerator),
            patch.object(torch.cuda, "set_rng_state") as restore,
        ):
            for invalid in (
                {"cpu": cpu},
                {"cpu": cpu, "mps": accelerator},
                {"cpu": cpu, "cuda": accelerator[:-1]},
                {"cpu": cpu, "cuda": accelerator.int()},
                {"cpu": cpu, "cuda": accelerator, "mps": accelerator},
            ):
                with self.assertRaises(PipelineError) as failure:
                    execution.restore_rng(device, invalid)
                self.assertIs(failure.exception.reason, Reason.INVALID_RESUME)
            restore.assert_not_called()
            # Stand in for the unavailable CUDA generator with a real CPU stream.
            with patch.object(torch, "Generator", return_value=torch.Generator()) as generator:
                execution.restore_rng(device, {"cpu": cpu, "cuda": accelerator})
            generator.assert_called_with(device=device)
            restore.assert_called_once_with(accelerator, device)

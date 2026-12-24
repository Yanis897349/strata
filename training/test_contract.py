"""Reject ambiguous or malformed release rules before any model can run."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import contract
from errors import PipelineError, Reason


class ReleaseRules(unittest.TestCase):
    def test_image_rules_require_bounded_dimensions_and_unambiguous_profile_names(self) -> None:
        rules = json.loads((contract.SPEC.parent / contract.IMAGE_RULES_FILE).read_bytes())
        for key, value in (
            ("max_bytes", 2**32),
            ("max_side", True),
            ("max_pixels", 0),
            ("unsupported_png_profiles", ["exif", "exif"]),
            ("unsupported_png_profiles", ["xmp\0data"]),
            ("unsupported_png_profiles", [1]),
        ):
            source = json.dumps(rules | {key: value}).encode()
            with self.subTest(key=key), patch.object(Path, "read_bytes", return_value=source):
                with self.assertRaises(PipelineError) as failure:
                    contract.image_rules()
                self.assertIs(failure.exception.reason, Reason.INVALID_CONTRACT)

    def test_contract_rejects_invalid_types_and_collapsed_fp32_bounds(self) -> None:
        spec = json.loads(contract.SPEC.read_bytes())
        for key, value in (
            ("filename", "../export.onnx"),
            ("side", 512.0),
            ("min_stddev", True),
            ("max_aspect", [4, 3, 1]),
            ("max_aspect", [2**32, 1]),
            ("rib_energy", [0.1, 0.10000000001]),
            ("rotation_cutoff", 1e-100),
        ):
            source = json.dumps(spec | {key: value}).encode()
            with self.subTest(key=key), patch.object(Path, "read_bytes", return_value=source):
                with self.assertRaises(PipelineError) as failure:
                    contract.load()
                self.assertIs(failure.exception.reason, Reason.INVALID_CONTRACT)

    def test_invalid_json_and_duplicate_keys_have_one_safe_failure(self) -> None:
        spec = contract.SPEC.read_bytes()
        for source in (b"{}", b"invalid", b"[]", b'{"side": 512,' + spec[1:]):
            with patch.object(Path, "read_bytes", return_value=source):
                with self.assertRaises(PipelineError) as failure:
                    contract.load()
                self.assertIs(failure.exception.reason, Reason.INVALID_CONTRACT)

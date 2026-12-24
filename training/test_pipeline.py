"""Check preprocessing and cross-language parity with generated inputs."""

import json
import struct
import unittest
import zlib
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import measurements
import network
import preprocess
import probe
from contract import IMAGE_RULES_FILE, SPEC
from errors import PipelineError, Reason

CASES = json.loads(Path(__file__).with_name("quality-v1-cases.json").read_bytes())


class Preprocessing(unittest.TestCase):
    def test_odd_sized_pattern_matches_the_reference_tensor(self) -> None:
        pixels = probe.pattern(*CASES["pattern_size"])
        buf = BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        image = preprocess.normalize(preprocess.decode(buf.getvalue(), "generated"))
        self.assertEqual(image.shape, (preprocess.SIDE, preprocess.SIDE))
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(sha256(image.astype("<f4").tobytes()).hexdigest(), CASES["tensor_sha256"])

    def test_rejects_unsupported_png_metadata_and_incomplete_files(self) -> None:
        image = Image.fromarray(probe.pattern(512, 512))
        exif = Image.Exif()
        exif[274] = 6
        for options in ({"exif": exif}, {"dpi": (120, 80)}, {"transparency": 23}):
            buf = BytesIO()
            image.save(buf, format="PNG", **options)
            with self.subTest(option=next(iter(options))), self.assertRaises(ValueError):
                preprocess.decode(buf.getvalue(), "train")
        buf = BytesIO()
        image.save(buf, format="PNG")
        blob = buf.getvalue()

        def chunk(kind: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(kind + payload).to_bytes(4, "big")
            return len(payload).to_bytes(4, "big") + kind + payload + crc

        def after_header(chunks: bytes) -> bytes:
            return blob[:33] + chunks + blob[33:]

        # The desktop routes an ambiguous Part 10 preamble to the DICOM decoder.
        ambiguous = after_header(chunk(b"tEXt", b"comment\0" + b"." * 79 + b"DICM"))
        self.assertEqual(ambiguous[128:132], b"DICM")
        density = chunk(b"pHYs", struct.pack(">IIB", 100_000_001, 100_000_000, 0))
        square = chunk(b"pHYs", struct.pack(">IIB", 72, 72, 1))
        orientation = chunk(b"eXIf", exif.tobytes()[6:])
        exif[274] = 1
        identity = chunk(b"eXIf", exif.tobytes()[6:])
        preprocess.decode(after_header(identity), "test")
        preprocess.decode(after_header(chunk(b"tEXt", b"Comment\0ordinary text")), "test")
        # Some readers honor only the first orientation in the primary directory.
        little = struct.pack("<2sHIH", b"II", 42, 8, 2)
        conflict = (
            little + b"".join(struct.pack("<HHIH2x", 274, 3, 1, v) for v in (1, 6)) + bytes(4)
        )
        xmp = b"XML:com.adobe.xmp\0\0\0\0\0<tiff:Orientation>6</tiff:Orientation>"
        # APNG can advertise a single frame. Pillow reports is_animated=False.
        single_frame = after_header(
            chunk(b"acTL", struct.pack(">II", 1, 0))
            + chunk(b"fcTL", struct.pack(">IIIIIHHBB", 0, *image.size, 0, 0, 1, 30, 0, 0))
        )
        damaged = bytearray(blob)
        damaged[-13] ^= 1
        for invalid in (
            ambiguous,
            after_header(density),
            after_header(density + square),
            after_header(chunk(b"pHYs", bytes(8))),
            after_header(chunk(b"pHYs", struct.pack(">IIB", 1, 2, 3))),
            after_header(orientation + identity),
            blob[:-12] + identity + blob[-12:],
            after_header(chunk(b"eXIf", b"II*")),
            after_header(chunk(b"eXIf", conflict)),
            after_header(chunk(b"eXIf", conflict[:-9])),
            after_header(chunk(b"eXIf", little[:8])),
            after_header(chunk(b"tEXt", b"Raw profile type exif\0")),
            blob[:-12] + chunk(b"iTXt", xmp) + blob[-12:],
            blob[:-12] + density + blob[-12:],
            blob[:-12] + chunk(b"tRNS", bytes(2)) + blob[-12:],
            single_frame,
            bytes(damaged),
            blob + blob,
            blob + b"extra",
            blob[:-4],
            blob[:-1] + b"\x00",
        ):
            with self.subTest(size=len(invalid)), self.assertRaises(PipelineError):
                preprocess.decode(invalid, "test")

    def test_reduced_contrast_threshold_includes_exactly_eight_gray_levels(self) -> None:
        pixels = np.full((preprocess.SIDE, preprocess.SIDE), 120, np.uint8)
        pixels[: preprocess.SIDE // 2] = 136
        preprocess.check_contrast(pixels)
        pixels[0, 0] = 135
        with self.assertRaisesRegex(ValueError, "contrast"):
            preprocess.check_contrast(pixels)

    def test_normalization_requires_one_reduced_byte_raster(self) -> None:
        pixels = probe.pattern(preprocess.SIDE, preprocess.SIDE)
        for invalid in (pixels.ravel(), pixels[1:], pixels[None]):
            with self.subTest(shape=invalid.shape), self.assertRaises(PipelineError):
                preprocess.normalize(invalid)
        with self.assertRaises(PipelineError):
            preprocess.normalize(pixels.astype(np.int16))

    def test_pixel_contract_and_only_lossless_training_channel_repair(self) -> None:
        image = np.zeros((513, 513), np.uint8)
        image[-2:, -2:] = [[0, 1], [0, 1]]
        result = preprocess.reduce_pixels(image)
        self.assertEqual(int(result.sum()), 1)
        self.assertEqual(result[-1, -1], 1)
        for dimensions in [(511, 512), (513, 700)]:
            with self.assertRaises(ValueError):
                preprocess.reduce_pixels(np.zeros(dimensions, np.uint8))
        buffer = BytesIO()
        Image.fromarray(image).convert("RGBA").save(buffer, format="PNG")
        with self.assertRaises(ValueError):
            preprocess.decode(buffer.getvalue(), "test")
        np.testing.assert_array_equal(preprocess.decode(buffer.getvalue(), "train"), result)
        rgba = Image.fromarray(image).convert("RGBA")
        rgba.putpixel((1, 1), (0, 0, 1, 255))
        buffer = BytesIO()
        rgba.save(buffer, format="PNG")
        with self.assertRaises(ValueError):
            preprocess.decode(buffer.getvalue(), "train")


class Parity(unittest.TestCase):
    def test_parity_rejects_extra_rows_and_wrong_precision_before_comparison(self) -> None:
        pixels = probe.pattern(preprocess.SIDE, preprocess.SIDE)
        row = torch.tensor([0.5, 0.3, 0.06, 0.2, 0.12, 0.5])
        net = network.Quality(network.Masks(), network.Landmarks(), 0.5).eval()
        for output in (row[None].double(), torch.stack([row, torch.full_like(row, torch.nan)])):
            pipe = probe.Pipe(BytesIO(), BytesIO())
            with (
                self.subTest(shape=output.shape, dtype=output.dtype),
                patch.object(probe, "generated", return_value=[pixels]),
                patch.object(net, "forward", return_value=output),
            ):
                with self.assertRaises(PipelineError) as failure:
                    probe.check(net, pipe)
                self.assertIs(failure.exception.reason, Reason.INVALID_MEASUREMENTS)
                self.assertEqual(pipe.stdin.tell(), 0)

    def test_probe_refuses_stale_rules_before_sending_an_image(self) -> None:
        current = (
            sha256(SPEC.read_bytes()).digest()
            + sha256((SPEC.parent / IMAGE_RULES_FILE).read_bytes()).digest()
        )
        probe.handshake(probe.Pipe(BytesIO(), BytesIO(current)))
        # Either embedded file can be stale even when the numeric bounds match.
        replies = [b"", current[:-1]]
        for start in (0, 32):
            changed = bytearray(current)
            changed[start] ^= 1
            replies.append(bytes(changed))
        for stale in replies:
            request = BytesIO()
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                probe.handshake(probe.Pipe(request, BytesIO(stale)))
            self.assertEqual(request.getvalue(), b"SQA3")

    def test_parity_requires_matching_input_values_and_decisions(self) -> None:
        image = preprocess.normalize(probe.pattern(preprocess.SIDE, preprocess.SIDE))
        output = np.array([0.5, 0.3, 0.06, 0.2, 0.12, 0.5], dtype="<f4")
        digest = sha256(image.tobytes()).digest()

        def check(
            header: bytes = digest,
            values: preprocess.FloatImage = output,
            decisions: bytes = b"\x01\x01",
        ) -> tuple[preprocess.FloatImage, float]:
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

    def test_invalid_reference_data_never_enters_the_pipe(self) -> None:
        image = preprocess.normalize(probe.pattern(preprocess.SIDE, preprocess.SIDE))
        row = np.full(6, 0.25, dtype=np.float32)
        pipe = probe.Pipe(BytesIO(), BytesIO())
        for invalid in (row[None], np.full_like(row, np.nan)):
            with self.assertRaises(PipelineError):
                probe.compare(pipe, b"generated", image, invalid)
        with self.assertRaises(PipelineError):
            probe.compare(pipe, b"generated", image.ravel(), row)
        with self.assertRaises(PipelineError):
            probe.compare(pipe, b"generated", image.astype(np.float64), row)
        with self.assertRaises(PipelineError):
            probe.compare(pipe, b"generated", image, row.astype(np.float64))
        self.assertEqual(pipe.stdin.tell(), 0)

    def test_inclusive_thresholds_and_independent_abstention(self) -> None:
        cases = CASES["decisions"]
        values = np.array([case["measurements"] for case in cases], dtype=np.float32)
        expected = np.array([case["expected"] for case in cases], dtype=np.int8)
        np.testing.assert_array_equal(measurements.signals(values), expected, strict=True)
        # Promoting the FP32 lower bounds in the first row would change both decisions.
        with self.assertRaises(PipelineError):
            measurements.signals(values.astype(np.float64))


if __name__ == "__main__":
    unittest.main()

"""No real images, headers or names are used by these source checks."""

import json
import logging
import unittest
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.misc import warn_and_log
from pydicom.uid import (
    ComputedRadiographyImageStorage,
    DigitalXRayImageStorageForPresentation,
    ExplicitVRLittleEndian,
)

import artifact
import preprocess
import probe
from errors import PipelineError, Reason
from view import cohort, contract, model, raster
from view.sources import Case, Label, Part
from view.testing import Engine
from view2 import (
    bedside,
    development,
    dicom,
    external,
    outpatient,
    releases,
    shanghai,
    study,
    testing,
)


class DevelopmentSources(unittest.TestCase):
    def test_bedside_exclusions_use_the_verified_aachen_stream_including_rejected_cases(
        self,
    ) -> None:
        # A reader rejection is still a held-out subject. A matching local
        # key from another hospital belongs to a different group.
        pixels = np.zeros((512, 512), np.uint8)
        reserved = Case("aachen", "reserved", Label.AP, Part.TEST)
        other = Case("nih", "different", Label.AP, Part.TEST)
        originals = [raster.from_pixels(case, pixels) for case in (reserved, other)]
        with (
            TemporaryDirectory() as folder,
            patch.object(cohort, "baseline", return_value=originals),
            patch.object(outpatient, "examples", return_value=[]),
            patch.object(bedside, "examples", return_value=[]) as read,
        ):
            root = Path(folder)
            self.assertEqual(list(development.examples(root, [])), originals)
            read.assert_called_once_with(root, {"reserved"})

    def test_cap_across_shards_keep_all_validation_and_reject_test_overlap(self) -> None:
        def ap(subject: str, part: Part) -> Case:
            return Case("aachen", subject, Label.AP, part)

        low, high = sorted((b"first", b"second"), key=lambda x: sha256(x).digest())
        entries = [
            (ap("train", Part.TRAIN), high),
            (ap("select", Part.SELECT), b"exam1"),
            (ap("train", Part.TRAIN), low),
            (ap("select", Part.SELECT), b"exam2"),
        ]
        with (
            TemporaryDirectory() as folder,
            patch.object(bedside, "records", return_value=entries),
            patch.object(raster, "decode", side_effect=lambda pair: pair[1]),
        ):
            self.assertEqual(
                list(bedside.examples(Path(folder), {"reserved"})), [b"exam1", low, b"exam2"]
            )
            with self.assertRaises(PipelineError) as failure:
                list(bedside.examples(Path(folder), {"select"}))
            self.assertIs(failure.exception.reason, Reason.TEST_SUBJECT_OVERLAP)
            with self.assertRaises(PipelineError) as failure:
                list(bedside.examples(Path(folder), set()))
            self.assertIs(failure.exception.reason, Reason.INCOMPLETE_AUDIT)

    def test_adult_eligibility_never_uses_numbers_elsewhere_in_a_report(self) -> None:
        self.assertTrue(outpatient.adult(b"  male 18yrs\r\n"))
        self.assertTrue(outpatient.adult(b"Female 39 years."))
        for raw in (b"", b"female 17yrs", b"male 20 months", b"female ?\nmale 44yrs", b"male 120"):
            self.assertFalse(outpatient.adult(raw))

    def test_display_palette_controls_polarity_before_resizing(self) -> None:
        codes = np.broadcast_to(np.arange(256, dtype=np.uint8).repeat(2), (512, 512)).copy()
        palette = np.arange(256, dtype=np.uint8).repeat(3)

        def encode(levels: bytes) -> bytes:
            image = Image.fromarray(codes)
            image.putpalette(levels)
            out = BytesIO()
            image.save(out, format="PNG")
            return out.getvalue()

        for table, wanted in ((palette, codes), (palette[::-1], 255 - codes)):
            result = outpatient.convert(encode(table.tobytes()))
            np.testing.assert_array_equal(result, wanted, strict=True)
        palette[0] = 127
        with self.assertRaises(PipelineError):
            outpatient.convert(encode(palette.tobytes()))


def synthetic_dicom() -> Dataset:
    ds = Dataset()
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta = meta
    ds.Rows, ds.Columns = 512, 512
    ds.Modality = "DX"
    ds.SOPClassUID = DigitalXRayImageStorageForPresentation
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.SamplesPerPixel = 1
    ds.WindowCenter, ds.WindowWidth = [128, 1024], [256, 2048]
    ds.PixelData = np.arange(512, dtype="<u2").repeat(512).tobytes()
    return ds


class IndependentSources(unittest.TestCase):
    def test_converter_diagnostics_cannot_reach_application_logs(self) -> None:
        item = releases.Series("site", "generated", "CHEST", "unused", "prefix", 1)
        logger = logging.getLogger("pydicom")
        level = logger.level
        with TemporaryDirectory() as folder:
            path = Path(folder) / "generated"
            path.write_bytes(b"generated")
            instance = releases.Instance(item, path, sha256(b"generated").digest())
            with (
                patch.object(releases, "instances", return_value=[instance]),
                patch.object(
                    dicom, "dcmread", side_effect=lambda _: warn_and_log("private-marker")
                ),
                self.assertNoLogs(level="WARNING"),
                self.assertRaises(PipelineError) as failure,
            ):
                next(dicom.examples(path.parent, "site"))
            self.assertIs(failure.exception.reason, Reason.INVALID_SUBJECT_OR_IMAGE)
            self.assertEqual(logger.level, level)

    def test_window_pairs_must_be_complete_and_finite_even_when_only_the_first_is_used(
        self,
    ) -> None:
        for field, value in (
            ("WindowWidth", None),
            ("WindowCenter", []),
            ("WindowCenter", 128),
            ("WindowWidth", [0, 1]),
            ("WindowWidth", [256, 0]),
            ("WindowCenter", [128, float("nan")]),
            ("WindowWidth", [256, float("inf")]),
        ):
            ds = synthetic_dicom()
            setattr(ds, field, value)
            with self.subTest(field=field, value=value), self.assertRaises(PipelineError):
                dicom.render(ds)

    def test_first_window_clipping_and_inverse_polarity_exactly_once(self) -> None:
        ds = synthetic_dicom()
        expected = np.arange(512).clip(max=255).astype(np.uint8)
        np.testing.assert_array_equal(dicom.render(ds)[:, 0], expected, strict=True)
        ds.PhotometricInterpretation = "MONOCHROME1"
        ds.PresentationLUTShape = "INVERSE"
        np.testing.assert_array_equal(dicom.render(ds)[:, 0], 255 - expected, strict=True)
        ds.PresentationLUTShape = "IDENTITY"
        with self.assertRaises(PipelineError):
            dicom.render(ds)

    def test_lut_fallback_clips_before_indexing_packed_and_word_entries(self) -> None:
        ds = synthetic_dicom()
        ds.Modality = "CR"
        ds.SOPClassUID = ComputedRadiographyImageStorage
        del ds.WindowWidth, ds.WindowCenter
        with self.assertRaises(PipelineError):
            dicom.render(ds)
        lut = Dataset()
        lut.LUTDescriptor = [4, 1, 8]
        ds.VOILUTSequence = [lut]
        # Indices beyond 255 still saturate, even with an 8-bit output.
        expected = np.full(512, 216, np.uint8)
        expected[:4] = [3, 3, 50, 120]
        table = [3, 50, 120, 216]
        for data in (table, bytes(table), np.array(table, "<u2").tobytes()):
            lut.LUTData = data
            np.testing.assert_array_equal(dicom.render(ds)[:, 0], expected, strict=True)
        for values in ([3, 50, 120], [3, 50, 120, 216, 255], [3, 50, 120, 256], None):
            lut.LUTData = values
            with self.subTest(values=values), self.assertRaises(PipelineError):
                dicom.render(ds)
        lut.LUTDescriptor = [3, 1, 8]
        lut.LUTData = bytes((3, 50, 120, 0))
        expected[4:] = 120
        np.testing.assert_array_equal(dicom.render(ds)[:, 0], expected, strict=True)
        for data in (bytes((3, 50, 120)), bytes(table)):
            lut.LUTData = data
            with self.assertRaises(PipelineError):
                dicom.render(ds)

    def test_dx_lut_word_scaling_and_unsupported_depths(self) -> None:
        ds = synthetic_dicom()
        del ds.WindowWidth, ds.WindowCenter
        lut = Dataset()
        ds.VOILUTSequence = [lut]
        lut.LUTDescriptor = [3, 0, 12]
        lut.LUTData = np.array([0, 2048, 4095], "<u2").tobytes()
        np.testing.assert_array_equal(dicom.render(ds)[:4, 0], [0, 128, 255, 255])
        lut.LUTData = [0, 127, 255]
        for depth in (8, 9, 17):
            lut.LUTDescriptor = [3, 0, depth]
            with self.subTest(depth=depth), self.assertRaises(PipelineError):
                dicom.render(ds)

    def test_unsupported_transforms_fail_closed(self) -> None:
        for field, value in (
            ("SOPClassUID", ComputedRadiographyImageStorage),
            ("NumberOfFrames", 2),
            ("RescaleIntercept", 12),
            ("ImageHorizontalFlip", "Y"),
            ("ImageRotation", 90),
            ("PixelPaddingValue", 0),
            ("HighBit", 7),
            ("PresentationIntentType", "FOR PROCESSING"),
        ):
            with self.subTest(field=field), self.assertRaises(PipelineError):
                unsupported = synthetic_dicom()
                setattr(unsupported, field, value)
                dicom.render(unsupported)

    def test_reference_requires_chest_and_an_explicit_projection(self) -> None:
        for position in ("LL", "RL", "LATERAL"):
            self.assertIs(dicom.reference("CHEST", position), Label.LATERAL)
        for position in ("AP", "PA"):
            self.assertIs(dicom.reference("CHEST", position), Label[position])
            self.assertIs(dicom.reference("ABDOMEN", position), Label.OTHER)
            self.assertIsNone(dicom.reference("", position))
        for position in ("", "AP OBLIQUE", "FRONTAL"):
            self.assertIs(dicom.reference("CHEST", position), Label.CHEST)

    def test_normalized_region_and_raw_region_cannot_explicitly_disagree(self) -> None:
        item = releases.Series("site", "generated", "CHEST", "1.2.3", "prefix", 1)
        ds = Dataset()
        ds.PatientID, ds.SeriesInstanceUID, ds.ViewPosition = "generated", "1.2.3", "AP"
        ds.BodyPartExamined = "THORAX"
        self.assertIs(dicom.checked_reference(item, ds), Label.AP)
        ds.BodyPartExamined = "ABDOMEN"
        self.assertIsNone(dicom.checked_reference(replace(item, region=None), ds))
        with self.assertRaises(PipelineError):
            dicom.checked_reference(item, ds)
        ds.BodyPartExamined = "CHEST"
        for other in (replace(item, uid="1.2.4"), replace(item, subject="another")):
            with self.assertRaises(PipelineError):
                dicom.checked_reference(other, ds)

    def test_no_instance_is_exposed_before_the_last_bundle_checksum(self) -> None:
        item = releases.Series("site", "generated", "CHEST", "unused", "prefix", 2)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            directory = artifact.private_directory(root / "site")
            for i in range(2):
                (directory / f"00000-{i}.dcm").write_bytes(b"synthetic")
            seal = sha256(sha256(b"synthetic").digest() * 2).hexdigest()
            with (
                patch.object(releases, "series", return_value=[item]),
                patch.dict(releases.BUNDLES, {"site": (2, seal)}),
            ):
                verified = releases.instances(root, "site")
                self.assertEqual([x.read() for x in verified], [b"synthetic"] * 2)
                (directory / "00000-1.dcm").write_bytes(b"tampered")
                with self.assertRaises(PipelineError) as failure:
                    verified[1].read()
                self.assertIs(failure.exception.reason, Reason.ARCHIVE_DIGEST)
                with self.assertRaises(PipelineError) as failure:
                    releases.instances(root, "site")
                self.assertIs(failure.exception.reason, Reason.ARCHIVE_DIGEST)

    def test_oversize_is_a_reader_rejection_and_never_a_model_prediction(self) -> None:
        image = Image.new("L", (preprocess.IMAGE_RULES.max_side + 1, 2))
        out = BytesIO()
        image.save(out, format="PNG")
        case = Case("shanghai", "generated", Label.PA, Part.TEST)
        example = shanghai.decode((case, out.getvalue()))
        self.assertIsInstance(example, shanghai.Oversize)
        self.assertIsNone(external.fingerprint(example).thumbnail)
        digest = sha256(external.identity(example)).hexdigest()
        index = np.zeros(1, np.int64), digest
        pin = contract.load(contract.RESEARCH_SPEC)
        screen = model.Screen(model.Classifier(64), [1.0] * 3)
        for status in (b"", b"\x00", b"\x01", b"\x02"):
            engine = Engine(probe.Pipe(BytesIO(), BytesIO(status)), pin, screen)
            with (
                patch("view.testing.compare", side_effect=AssertionError("attempted inference")),
                patch("view2.comparison.report") as report,
            ):
                if status == b"\x02":
                    testing.compare([example], index, {"v2": engine})
                    self.assertEqual(report.call_args.args[2:4], ([None], [False]))
                else:
                    with self.assertRaises(PipelineError):
                        testing.compare([example], index, {"v2": engine})
                    report.assert_not_called()
        with self.assertRaises(PipelineError):
            shanghai.decode((case, b"not a PNG"))

    def test_group_table_requires_header_unique_literal_cells_and_valid_shared_indices(
        self,
    ) -> None:
        header = '<row r="1"><c r="I1" t="s"><v>0</v></c><c r="M1" t="s"><v>1</v></c></row>'
        row = '<row r="2"><c r="I2"><v>1</v></c><c r="M2" t="s"><v>2</v></c></row>'
        text = '<sst xmlns="urn:generated"><si><t>folder</t></si><si><t>new_id</t></si><si><t>key</t></si></sst>'
        with TemporaryDirectory() as folder:
            table = Path(folder) / "generated.xlsx"

            def read(rows: str) -> dict[str, int]:
                with ZipFile(table, "w") as archive:
                    archive.writestr("xl/sharedStrings.xml", text)
                    archive.writestr(
                        "xl/worksheets/sheet1.xml", f'<sheet xmlns="urn:generated">{rows}</sheet>'
                    )
                with ZipFile(table) as archive:
                    return shanghai.groups(archive)

            self.assertEqual(read(header + row), {"key": 1})
            for invalid in (
                row,
                header,
                header + row.replace(">2<", ">-1<"),
                header + row.replace(">2<", ">3<"),
                header + row.replace("</row>", '<c r="I2"><v>2</v></c></row>'),
                header + row.replace("<v>1", "<f>SUM()</f><v>1"),
                header + row.replace("I2", "J2"),
            ):
                with self.assertRaises(PipelineError):
                    read(invalid)

    def test_shanghai_join_requires_a_unique_image_key_and_known_group(self) -> None:
        with ZipFile(BytesIO(), "w") as images:
            for folder in ("a", "b"):
                images.writestr(f"{folder}/test.png", b"generated")
            with self.assertRaises(PipelineError):
                shanghai.members(images, {})
            with self.assertRaises(PipelineError):
                shanghai.members(images, {"test": 1})


class Separation(unittest.TestCase):
    def test_cross_stream_copy_or_correlated_variant_aborts_instead_of_removing_it(self) -> None:
        row = Case("site", "generated", Label.AP, Part.TEST)
        thumb = np.arange(256, dtype=np.float32)
        saved = external.Fingerprint(b"old", thumb)
        for duplicate in (saved, external.Fingerprint(b"new", 3 * thumb + 10)):
            with self.assertRaises(PipelineError) as error:
                external.isolate([row], [duplicate], [saved])
            self.assertIs(error.exception.reason, Reason.TEST_SUBJECT_OVERLAP)
        a = external.Fingerprint(b"a", thumb[::-1])
        b = external.Fingerprint(b"b", np.roll(thumb, 90))
        groups, near = external.isolate(
            [row, row, replace(row, subject="other")], [a, b, b], [saved]
        )
        self.assertEqual(len(set(groups)), 1)
        self.assertEqual(near, 1)

    def test_preinference_audit_binds_group_indices_both_graphs_and_reporting_code(self) -> None:
        case = Case("generated", "one", Label.PA, Part.TEST)
        ramp = np.arange(256, dtype=np.uint8).repeat(2)
        pixels = np.broadcast_to(ramp, (512, 512))
        example = raster.Example(case, pixels, None, usable=True)
        previous = external.Fingerprint(b"different", np.arange(256, dtype=np.float32)[::-1])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch.object(external, "examples", return_value=[example]),
                patch.object(external, "prior", return_value=[previous]),
                patch.object(cohort, "audit_bytes", return_value=b"generated"),
                patch.object(cohort, "checked_audit"),
                patch.object(study, "PIN", root / "reviewed.json"),
                patch.object(contract, "RESEARCH_SPEC", root / "view-v2.json"),
            ):
                with (
                    patch.object(cohort, "audit_bytes", side_effect=[b"original", b"replaced"]),
                    self.assertRaises(PipelineError) as changed,
                ):
                    external.audit(root)
                self.assertIs(changed.exception.reason, Reason.SOURCES_CHANGED)
                self.assertFalse((root / study.INDEX).exists())
                report = external.audit(root)
                candidate = json.loads(Path(study.__file__).with_name("view-v2.json").read_bytes())
                candidate["published_audit_sha256"] = sha256(b"generated").hexdigest()
                contract.RESEARCH_SPEC.write_bytes(artifact.json_bytes(candidate))
                pin = {
                    "audit_sha256": report["audit_sha256"],
                    "baseline_contract_sha256": sha256(contract.SPEC.read_bytes()).hexdigest(),
                    "candidate_contract_sha256": sha256(
                        contract.RESEARCH_SPEC.read_bytes()
                    ).hexdigest(),
                    "report_sha256": None,
                }
                study.PIN.write_bytes(artifact.json_bytes(pin))
                groups, _ = external.checked(root, study.reviewed())
                self.assertEqual(groups.tolist(), [0])
                with self.assertRaises(PipelineError):
                    study.verify_report(root)
                for broken in (
                    {"baseline_contract_sha256": pin["candidate_contract_sha256"]},
                    {"report_sha256": True},
                ):
                    study.PIN.write_bytes(artifact.json_bytes(pin | broken))
                    with self.assertRaises(PipelineError):
                        study.reviewed()
                study.PIN.write_bytes(artifact.json_bytes(pin))
                with patch.object(external, "SOURCES", ()), self.assertRaises(PipelineError):
                    external.checked(root, study.reviewed())
                result = {
                    "audit_sha256": report["audit_sha256"],
                    "generated": {
                        "v1": {"sha256": contract.load().export.sha256},
                        "v2": {"sha256": candidate["sha256"]},
                    },
                }
                sealed = artifact.json_bytes(result)
                (root / study.REPORT).write_bytes(sealed)
                study.PIN.write_bytes(
                    artifact.json_bytes(pin | {"report_sha256": sha256(sealed).hexdigest()})
                )
                with self.assertRaises(PipelineError) as failure:
                    external.checked(root, study.reviewed())
                self.assertIs(failure.exception.reason, Reason.ARCHIVED_EVALUATION)
                study.verify_report(root)
                for path, reason in (
                    (root / study.REPORT, Reason.FROZEN_RUN_CHANGED),
                    (root / study.AUDIT, Reason.INVALID_COHORT),
                    (root / study.INDEX, Reason.INVALID_GROUPS),
                ):
                    saved = path.read_bytes()
                    path.write_bytes(saved + b"changed")
                    with self.assertRaises(PipelineError) as failure:
                        study.verify_report(root)
                    self.assertIs(failure.exception.reason, reason)
                    path.write_bytes(saved)

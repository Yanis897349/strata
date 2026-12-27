"""Generated source labels, grouping and desktop eligibility."""

import importlib
import struct
import tarfile
import unittest
import zlib
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import acquire
import data
import probe
from errors import PipelineError, Reason
from test_cohorts import generated_releases, pinned
from view import cohort, raster, sources
from view.sources import Case, Label, Part


def nih(root: Path, *, overlap: bool) -> None:
    train = next(str(i) for i in range(100) if sources.bucket("nih", str(i)) >= 2)
    test = train if overlap else "held"
    with ZipFile(root / "nih.zip", "w") as z:
        z.writestr("train_val_list.txt", "a.png\nb.png\nc.png\n")
        z.writestr("test_list.txt", "d.png\ne.png\n")
        records = ["Image Index,Patient ID,View Position,Patient Gender,Patient Age"]
        for i, name in enumerate("abcde"):
            label = "AP" if i == 2 else "PA"
            age = (26, 26, 26, 17, 18)[i]
            records.append(f"{name}.png,{train if i < 3 else test},{label},F,{age}")
            z.writestr(f"nested/{name}.png", name.encode())
        z.writestr("Data_Entry_2017.csv", "\n".join(records))


class Labels(unittest.TestCase):
    def test_taix_excludes_mismatched_partitions_before_reading_the_image(self) -> None:
        arrow = importlib.import_module("pyarrow")
        parquet = importlib.import_module("pyarrow.parquet")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "generated.parquet"
            for split in ("train", None):
                parquet.write_table(arrow.table({"Split": [split]}), path)
                with path.open("rb") as stream, self.assertRaises(PipelineError) as error:
                    next(sources.taix(stream, split="test"))
                self.assertIs(error.exception.reason, Reason.INVALID_PARTITIONS)

    def test_source_fields_cannot_cross_enum_or_boolean_domains(self) -> None:
        row = Case("generated", "a", Label.PA, Part.TRAIN)
        for invalid in (
            {"subject": " "},
            {"part": False},
            {"part": Label.PA},
            {"label": 1},
            {"sex": "private"},
            {"age_band": "private"},
        ):
            with self.subTest(case=invalid), self.assertRaises(PipelineError):
                replace(row, **invalid)

    def test_ambiguous_presentation_cannot_be_converted_or_dropped_from_test(self) -> None:
        info = PngInfo()
        info.add_text("Raw profile type exif", "generated")
        bad = BytesIO()
        image = Image.fromarray(probe.pattern(512, 512))
        image.save(bad, format="PNG", pnginfo=info)
        good = BytesIO()
        image.save(good, format="PNG")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for part in Part:
                case = Case("nih", "a", Label.AP, part)
                rejected: list[Case] = []
                with patch.object(sources, "read", return_value=iter([(case, bad.getvalue())])):
                    samples = raster.examples(root, testing=part == Part.TEST, excluded=rejected)
                    if part == Part.TRAIN:
                        self.assertEqual(list(samples), [])
                        self.assertEqual(rejected, [case])
                    else:
                        with self.assertRaises(PipelineError) as failure:
                            list(samples)
                        self.assertIs(failure.exception.reason, Reason.PNG_PROFILE)
            rows = [
                (
                    data.Sample("rotation", "a", "shared", "train", positive=False, sex=""),
                    bad.getvalue(),
                ),
                (
                    data.Sample("rotation", "b", "shared", "train", positive=False, sex=""),
                    good.getvalue(),
                ),
            ]
            for source in data.RELEASES.values():
                with ZipFile(root / source.name, "w"):
                    pass
            with (
                patch.dict(data.RELEASES, generated_releases(root)),
                patch.object(data, "originals", return_value=rows),
            ):
                audit = data.audit(root)
                self.assertEqual(audit.cohorts["rotation"], [])
                self.assertEqual(audit.profile_exclusions, 2)
                self.assertEqual(list(sources.quality_transfer(root)), [])
                for split in ("validation", "test", "excluded"):
                    rows[0][0].split = data.split_name(split)
                    with self.assertRaises(PipelineError) as failure:
                        data.audit(root)
                    self.assertIs(failure.exception.reason, Reason.PNG_PROFILE)
                rows[0][0].split = "train"
                rows[0][0].task = "inspiration"
                with self.assertRaises(PipelineError):
                    data.audit(root)

    def test_transfer_uses_paired_projections_and_only_audited_quality_development(self) -> None:
        arrow = importlib.import_module("pyarrow")
        parquet = importlib.import_module("pyarrow.parquet")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with ZipFile(root / "anatomy.zip", "w") as z:
                z.writestr("release/chest/a.jpg", b"c")
                z.writestr("release/hand/b.jpg", b"h")
            parquet.write_table(
                arrow.table(
                    {
                        "PatientID": ["one", "one"],
                        "Split": ["test", "test"],
                        "Image": [{"bytes": b"a"}, {"bytes": b"b"}],
                        "Unused": ["private-marker"] * 2,
                    }
                ),
                root / "aachen.parquet",
            )
            series = acquire.Series("pairs.zip", "https://example.org", 1, "unused")
            with ZipFile(root / series.name, "w") as z:
                z.writestr("1_pa.png", b"p")
                z.writestr("1_lat.png", b"l")
            with ZipFile(root / data.RELEASES["rotation"].name, "w") as z:
                z.writestr("allowed", b"v")
            audit = data.Audit(
                {
                    "rotation": [
                        data.Sample(
                            "rotation",
                            "allowed",
                            "x",
                            "validation",
                            positive=False,
                            sex="",
                            cluster=4,
                        ),
                        data.Sample(
                            "rotation", "held", "y", "test", positive=True, sex="", cluster=5
                        ),
                    ]
                },
                0,
                0,
                0,
            )
            with (
                patch.object(sources, "TOMSK", (pinned(root, series),)),
                patch.object(sources, "TAIX_TEST", pinned(root, sources.TAIX_TEST)),
                patch.object(sources, "ANATOMY", pinned(root, sources.ANATOMY)),
                patch.dict(data.RELEASES, generated_releases(root)),
                patch.object(data, "audit", return_value=audit),
            ):
                items = list(sources.external(root))
            self.assertEqual(
                [blob for _, blob in items], [b"c", b"h", b"a", b"b", b"p", b"l", b"v"]
            )
            cases = [row for row, _ in items]
            self.assertTrue(all(row.part == Part.TEST for row in cases))
            self.assertEqual(
                [row.label for row in cases],
                [
                    Label.CHEST,
                    Label.OTHER,
                    Label.AP,
                    Label.AP,
                    Label.PA,
                    Label.LATERAL,
                    Label.PA,
                ],
            )
            self.assertEqual(cases[2].group, cases[3].group)
            self.assertEqual(cases[4].group, cases[5].group)

    def test_provider_split_precedes_development_hash_and_only_training_is_capped(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            nih(root, overlap=False)
            with patch.object(sources, "NIH", pinned(root, sources.NIH)):
                cases = list(sources.nih(root, testing=False))
                self.assertEqual(cases[2:], list(sources.nih(root, testing=True)))
            self.assertEqual([row.age_band for row, _ in cases[2:]], ["under_18", "adult"])
            self.assertEqual(sources.age_band("372"), "unknown")
            self.assertEqual(
                [(c.part, c.label) for c, _ in cases],
                [
                    (Part.TRAIN, Label.PA),
                    (Part.TRAIN, Label.AP),
                    (Part.TEST, Label.PA),
                    (Part.TEST, Label.PA),
                ],
            )
            nih(root, overlap=True)
            with (
                patch.object(sources, "NIH", pinned(root, sources.NIH)),
                self.assertRaises(PipelineError) as failure,
            ):
                list(sources.nih(root, testing=True))
            self.assertIs(failure.exception.reason, Reason.TEST_SUBJECT_OVERLAP)

    def test_conflicting_and_unlabeled_images_can_link_studies_but_supply_no_labels(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            keys = ["a_IM-1-0", "a_IM-2-0", "b_IM-2-1", "b_IM-3-0", "c_IM-3-0", "unlabeled"]
            (root / "frontal.csv").write_text("\n".join(keys[:2]))
            (root / "lateral.csv").write_text("\n".join([keys[1], keys[2], keys[4]]))
            with tarfile.open(root / "openi.tgz", "w:gz") as archive:
                for key in keys:
                    member = tarfile.TarInfo(f"folder/CXR{key}.png")
                    member.size = 1
                    archive.addfile(member, BytesIO(b"x"))
            with patch.multiple(
                sources,
                OPENI=pinned(root, sources.OPENI),
                FRONTAL=pinned(root, sources.FRONTAL),
                LATERAL=pinned(root, sources.LATERAL),
            ):
                cases = [c for c, _ in sources.indiana(root, testing=False)]
            self.assertEqual(
                [c.label for c in cases], [Label.FRONTAL, Label.LATERAL, Label.LATERAL]
            )
            self.assertEqual(len({c.group for c in cases}), 1)
            self.assertEqual(len({c.part for c in cases}), 1)

    def test_linked_groups_reserve_the_whole_component_and_keep_the_test_denominator(self) -> None:
        rows = [
            Case("a", "1", Label.PA, Part.TRAIN),
            Case("a", "1", Label.AP, Part.TRAIN),
            Case("b", "2", Label.PA, Part.SELECT),
            Case("b", "3", Label.AP, Part.CALIBRATE),
            Case("c", "4", Label.FRONTAL, Part.TEST),
            Case("c", "5", Label.LATERAL, Part.TEST),
            Case("c", "1", Label.OTHER, Part.TRAIN),
            Case("a", "6", Label.PA, Part.SELECT),
            Case("a", "7", Label.AP, Part.SELECT),
        ]
        groups, keep = cohort.group(
            rows, [bytes([i]) for i in (0, 1, 1, 3, 4, 4, 6, 7, 7)], [(2, 3), (3, 4)]
        )
        self.assertEqual(keep, [False, False, False, False, True, True, True, False, False])
        self.assertEqual(len(set(groups[:6])), 1)
        self.assertNotEqual(groups[0], groups[6])
        self.assertEqual(
            Case("rotation", "1", Label.PA, Part.TEST).group,
            Case("inspiration", "1", Label.PA, Part.TEST).group,
        )

    def test_correlations_link_scaled_copies_without_matching_flat_images(self) -> None:
        x = np.arange(256, dtype=np.float32)
        vectors = np.stack([x, 1 + x * 2, -x, np.ones_like(x), np.zeros_like(x)])
        self.assertEqual(list(data.similar_pairs(vectors, allow_flat=True)), [(0, 1)])
        vectors[0, 0] = np.nan
        with self.assertRaises(PipelineError):
            list(data.similar_pairs(vectors, allow_flat=True))

    def test_research_conversions_never_count_as_original_or_rescue_a_flat_image(self) -> None:
        row = Case("synthetic", "x", Label.PA, Part.TEST)
        original = Image.fromarray(probe.pattern(512, 512))
        for sample, encoding, native in [
            (original, "PNG", True),
            (original.convert("RGB"), "PNG", False),
            (original, "JPEG", False),
            (original.resize((224, 224)), "PNG", False),
            (original.convert("I;16"), "PNG", False),
        ]:
            encoded = BytesIO()
            sample.save(encoded, format=encoding)
            item = raster.decode((row, encoded.getvalue()))
            self.assertEqual(item.original is not None, native)
            self.assertTrue(item.usable)
            # Every comparison, including converted studies, uses an accepted PNG.
            restored = raster.decode((row, item.png()))
            self.assertIsNotNone(restored.original)
            np.testing.assert_array_equal(item.pixels, restored.pixels, strict=True)
        flat = BytesIO()
        Image.new("L", (512, 512), 128).save(flat, format="PNG")
        self.assertFalse(raster.decode((row, flat.getvalue())).usable)

    def test_conversion_cannot_override_presentation_or_file_integrity(self) -> None:
        row = Case("generated", "x", Label.OTHER, Part.TEST)
        original = Image.fromarray(probe.pattern(511, 511))
        buf = BytesIO()
        original.save(buf, format="PNG")
        png = buf.getvalue()

        def chunk(kind: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(kind + payload).to_bytes(4, "big")
            return len(payload).to_bytes(4, "big") + kind + payload + crc

        def inject(chunks: bytes) -> bytes:
            return png[:33] + chunks + png[33:]

        density = chunk(b"pHYs", struct.pack(">IIB", 77, 88, 1))
        nonsquare = inject(density)
        self.assertIsNone(raster.decode((row, nonsquare)).original)
        profile = chunk(b"tEXt", b"Raw profile type exif\0private")
        ambiguous = inject(chunk(b"tEXt", b"comment\0" + b"." * 79 + b"DICM"))
        self.assertEqual(ambiguous[128:132], b"DICM")
        corrupt = bytearray(png)
        corrupt[-13] ^= 1
        rgba = BytesIO()
        original.convert("RGBA").save(rgba, format="PNG")
        transparent = original.convert("RGBA")
        transparent.putpixel((0, 0), (1, 2, 3, 0))
        alpha = BytesIO()
        transparent.save(alpha, format="PNG")
        exif = Image.Exif()
        exif[274] = 6
        jpg = BytesIO()
        original.save(jpg, format="JPEG", exif=exif)
        normal = BytesIO()
        original.save(normal, format="JPEG")
        self.assertIsNone(raster.decode((row, rgba.getvalue())).original)
        for invalid in (
            inject(density + profile),
            inject(density + density),
            inject(chunk(b"pHYs", struct.pack(">IIB", 0, 77, 1))),
            nonsquare + b"extra",
            nonsquare[:-4],
            bytes(corrupt),
            ambiguous,
            alpha.getvalue(),
            jpg.getvalue(),
            normal.getvalue() + normal.getvalue(),
        ):
            with self.subTest(size=len(invalid)), self.assertRaises(PipelineError):
                raster.decode((row, invalid))

    def test_only_training_negatives_can_supply_a_trailing_duplicate_for_grouping(self) -> None:
        buf = BytesIO()
        image = Image.fromarray(probe.pattern(512, 512))
        image.save(buf, format="JPEG")
        original = buf.getvalue()
        # FF D9 in an APP segment is payload. Only the actual EOI ends the frame.
        jpeg = original[:2] + b"\xff\xe3\0\x04\xff\xd9" + original[2:]
        good = Case("frac", "clean", Label.OTHER, Part.TRAIN)
        copy = Case("frac", "copy", Label.OTHER, Part.TRAIN)
        clean = raster.decode((good, jpeg))
        duplicate = raster.decode((copy, jpeg + b"trailing\xff\xd9"))
        self.assertFalse(clean.grouping_only)
        self.assertTrue(duplicate.grouping_only)
        np.testing.assert_array_equal(duplicate.pixels, clean.pixels, strict=True)
        with (
            TemporaryDirectory() as folder,
            patch.object(raster, "examples", return_value=[duplicate]),
            self.assertRaises(PipelineError) as failure,
        ):
            cohort.prepare(Path(folder))
        self.assertIs(failure.exception.reason, Reason.INVALID_COHORT)
        with (
            TemporaryDirectory() as folder,
            patch.object(raster, "examples", return_value=[duplicate, duplicate]),
            self.assertRaises(PipelineError) as failure,
        ):
            cohort.prepare(Path(folder))
        self.assertIs(failure.exception.reason, Reason.INVALID_COHORT)
        oriented = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        image.save(oriented, format="JPEG", exif=exif)
        # Only the non-chest label is used. No view training or scoring may ignore orientation.
        self.assertFalse(raster.decode((good, oriented.getvalue())).grouping_only)
        for row in (
            Case("frac", "a", Label.PA, Part.TRAIN),
            Case("frac", "a", Label.OTHER, Part.TEST),
            Case("generated", "a", Label.OTHER, Part.TRAIN),
        ):
            with self.assertRaises(PipelineError):
                raster.decode((row, oriented.getvalue()))

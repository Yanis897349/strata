"""Exercise the shared archive downloader with generated responses and no network."""

import json
import unittest
from hashlib import file_digest, sha256
from io import BufferedReader, BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

import acquire
import artifact
from errors import PipelineError, Reason


class Range(BytesIO):
    def __init__(self, data: bytes, header: str, status: int = 206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": header}


class Acquisition(unittest.TestCase):
    def test_decoder_reads_the_file_that_passed_authentication(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path, other = root / "a.zip", root / "b.zip"
            for item, content in ((path, b"expected"), (other, b"replaced")):
                with ZipFile(item, "w") as archive:
                    archive.writestr("example", content)
            original = path.read_bytes()
            spec = acquire.Archive(
                path.name, "https://example.org", len(original), sha256(original).hexdigest()
            )

            def swap(stream: BufferedReader, algorithm: str) -> object:
                result = file_digest(stream, algorithm)
                other.replace(path)
                return result

            with patch.object(artifact, "file_digest", side_effect=swap), spec.open_zip(root) as z:
                self.assertEqual(z.read("example"), b"expected")
            with self.assertRaises(PipelineError) as failure, spec.open_zip(root):
                self.fail("decoded an unverified replacement")
            self.assertIs(failure.exception.reason, Reason.ARCHIVE_DIGEST)

    def test_reader_fails_if_an_archive_changes_in_place_or_is_a_link(self) -> None:
        raw = b"generated"
        release = acquire.Archive(
            "sample", "https://example.org", len(raw), sha256(raw).hexdigest()
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / release.name
            path.write_bytes(raw)
            with self.assertRaises(PipelineError) as error, release.open(root) as stream:
                self.assertEqual(stream.read(), raw)
                path.write_bytes(b"short")
            self.assertIs(error.exception.reason, Reason.ARCHIVE_DIGEST)
            target = root / "other"
            target.write_bytes(raw)
            path.unlink()
            path.symlink_to(target)
            with self.assertRaises(PipelineError) as error, release.open(root):
                self.fail("followed an archive link")
            self.assertIs(error.exception.reason, Reason.INVALID_FILE)

    def test_verified_acquisition_cleans_up_mismatches_and_reuses_valid_file(self) -> None:
        payload = b"synthetic"
        release = acquire.Archive(
            "sample.zip", "https://example.org", len(payload), sha256(payload).hexdigest()
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for bad in [b"", b"incorrect", b"out of bounds"]:
                with (
                    patch.object(acquire, "urlopen", return_value=BytesIO(bad)),
                    self.assertRaises(PipelineError),
                ):
                    release.fetch(root)
                self.assertFalse(list(root.iterdir()))
            with patch.object(acquire, "urlopen", return_value=BytesIO(payload)) as request:
                release.fetch(root)
                release.fetch(root)
                request.assert_called_once()

    def test_failed_complete_transfer_does_not_poison_subsequent_resume(self) -> None:
        payload = b"correct"
        spec = acquire.Resumable(
            "large", "https://example.org", len(payload), sha256(payload).hexdigest()
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch.object(acquire, "urlopen", return_value=Range(b"corrupt", "bytes 0-6/7")),
                self.assertRaises(PipelineError) as error,
            ):
                spec.fetch(root)
            self.assertIs(error.exception.reason, Reason.ARCHIVE_DIGEST)
            self.assertFalse((root / spec.name).exists())
            with patch.object(acquire, "urlopen", return_value=Range(payload, "bytes 0-6/7")):
                spec.fetch(root)
            self.assertEqual((root / spec.name).read_bytes(), payload)

    def test_resume_checks_the_offset_length_and_digest_before_publication(self) -> None:
        raw = b"generated"
        spec = acquire.Resumable("large", "https://example.org", len(raw), sha256(raw).hexdigest())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            part = root / "large.part"
            part.write_bytes(raw[:4])
            for reply in (
                Range(raw, "bytes 0-8/9"),
                Range(raw[4:], "bytes 4-8/9", 200),
                Range(raw, "bytes 4-8/9"),
            ):
                with (
                    patch.object(acquire, "urlopen", return_value=reply),
                    self.assertRaises(PipelineError),
                ):
                    spec.fetch(root)
                self.assertEqual(part.read_bytes(), raw[:4])
                self.assertFalse((root / spec.name).exists())
            response = Range(raw[4:], "bytes 4-8/9")
            with patch.object(acquire, "urlopen", return_value=response) as request:
                spec.fetch(root)
                spec.fetch(root)
                request.assert_called_once()
                self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=4-8")
            self.assertEqual((root / spec.name).read_bytes(), raw)
            self.assertFalse(part.exists())

    def test_resume_never_appends_to_an_alias_of_another_file(self) -> None:
        raw = b"generated"
        spec = acquire.Resumable("large", "https://example.org", len(raw), sha256(raw).hexdigest())
        with TemporaryDirectory() as folder, patch.object(acquire, "urlopen") as request:
            root = Path(folder)
            other, part = root / "other", root / "large.part"
            other.write_bytes(raw[:4])
            for link in (part.hardlink_to, part.symlink_to):
                link(other)
                with self.assertRaises((PipelineError, OSError)):
                    spec.fetch(root)
                part.unlink()
            request.assert_not_called()
            self.assertEqual(other.read_bytes(), raw[:4])
            self.assertFalse((root / spec.name).exists())

    def test_loose_files_form_a_deterministic_zip_and_never_choose_a_url(self) -> None:
        names = ["9_pa.png", "9_lat.png"]
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            for key in reversed(names):
                z.writestr(ZipInfo(key), b"abc")
        raw = buf.getvalue()
        spec = acquire.Series("pairs", "https://example.org", len(raw), sha256(raw).hexdigest())

        def manifest(keys: list[str]) -> BytesIO:
            return BytesIO(json.dumps({"files": [{"key": k, "size": 3} for k in keys]}).encode())

        for bad in (["../9_lat.png"], ["9_pa.png"] * 2, ["https://example.org"], []):
            with (
                patch.object(acquire, "urlopen", return_value=manifest(bad)),
                self.assertRaises(PipelineError),
            ):
                spec.manifest()
        with (
            TemporaryDirectory() as folder,
            patch.object(
                acquire,
                "urlopen",
                side_effect=[
                    manifest(names),
                    ConnectionResetError(),
                    BytesIO(b"abc"),
                    BytesIO(b"abc"),
                ],
            ) as request,
        ):
            spec.fetch(Path(folder))
            self.assertEqual(request.call_count, 4)
            self.assertEqual(
                request.call_args_list[1].args[0].full_url,
                "https://example.org/files/9_lat.png/content",
            )
            self.assertEqual((Path(folder) / spec.name).read_bytes(), raw)

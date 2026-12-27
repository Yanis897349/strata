"""Versioned external releases. Network access is exclusive to explicit fetch commands."""

import importlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import artifact
from acquire import Archive, download
from errors import PipelineError, Reason

MAX_INSTANCE_BYTES = 64 << 20
UUID = r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}"
INDEX = Archive(
    "idc-index-26.whl",
    "https://files.pythonhosted.org/packages/87/c0/3497737ffba903abd2759ff9c10bf384f684eb571084e12ea8231f81d6d2/idc_index_data-26.0.0-py3-none-any.whl",
    83690469,
    "f568ec171cd3a07fdaa4c86a74f2e6c0250810399e9f16b83b41e3b36e2cffde",
)
RICORD = "midrc_ricord_1c"
ARKANSAS = "covid_19_ar"
STONY_BROOK = "covid_19_ny_sbu"
ABDOMEN = "sbu-abdomen"
# SHA-256 of the ordered sequence of binary instance SHA-256 digests. Neither
# public object names nor patient/series keys belong in the source tree.
BUNDLES = {
    ARKANSAS: (262, "e48e9a1cfd7eaf4c3a2fa7d81aef562dafbadaa7ab900b99592041acba56de34"),
    RICORD: (1257, "1cc3d0f5c6a91190c9688eeae79465fc1d45fe45e62109aa0b9cd905e8136c59"),
    STONY_BROOK: (1365, "82233d55b7aaeb85f3e024468f7a0746963fbf1729dd16a823211840968ae85b"),
    ABDOMEN: (393, "627a1b461fa91e497a69da62738f7d13735f152c75540c387b2bf88dd1bcccd2"),
}


@dataclass(frozen=True, repr=False)
class Series:
    site: str
    subject: str
    region: str | None
    uid: str
    prefix: str
    instances: int


def bucket(site: str) -> str:
    return "idc-open-data-cr" if site == RICORD else "idc-open-data"


def series(root: Path, collection: str) -> list[Series]:
    """Choose one chest series per Stony Brook patient before reading projection."""
    if collection not in BUNDLES:
        raise PipelineError(Reason.INVALID_COHORT)
    site = STONY_BROOK if collection == ABDOMEN else collection
    restricted = site == RICORD
    parquet = importlib.import_module("pyarrow.parquet")
    with INDEX.open_zip(root) as index:
        # Read data only. Never install or import code from this archive.
        rows = parquet.read_table(
            BytesIO(index.read("idc_index_data/idc_index.parquet")),
            columns=[
                "PatientID",
                "BodyPartExamined",
                "SeriesInstanceUID",
                "crdc_series_uuid",
                "instanceCount",
                "aws_bucket",
                "license_short_name",
            ],
            filters=[("collection_id", "=", site), ("Modality", "in", ["CR", "DX"])],
        ).to_pylist()
    selected: list[Series] = []
    for row in rows:
        key, prefix = row["PatientID"], row["crdc_series_uuid"]
        region, uid, count = row["BodyPartExamined"], row["SeriesInstanceUID"], row["instanceCount"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(prefix, str)
            or not re.fullmatch(UUID, prefix)
            or not isinstance(uid, str)
            or not re.fullmatch(r"[0-9]+(?:[.][0-9]+)+", uid)
            or (region is not None and not isinstance(region, str))
            or type(count) is not int
            or not 1 <= count <= 3
            or row["aws_bucket"] != bucket(site)
            or row["license_short_name"] != ("CC BY-NC 4.0" if restricted else "CC BY 4.0")
        ):
            raise PipelineError(Reason.INVALID_COHORT)
        if (collection == STONY_BROOK and region != "CHEST") or (
            collection == ABDOMEN and region != "ABDOMEN"
        ):
            continue
        selected.append(Series(site, key, region, uid, prefix, count))
    if collection == STONY_BROOK:
        chosen: dict[str, Series] = {}
        for item in sorted(selected, key=lambda s: sha256(s.prefix.encode()).digest()):
            chosen.setdefault(item.subject, item)
        selected = list(chosen.values())
    if sum(s.instances for s in selected) != BUNDLES[collection][0]:
        raise PipelineError(Reason.INCOMPLETE_AUDIT)
    return sorted(selected, key=lambda s: s.prefix)


def _instance(folder: Path, index: int, number: int) -> Path:
    return folder / f"{index:05d}-{number}.dcm"


def _fetch(folder: Path, index: int, item: Series) -> None:
    if all(
        _instance(folder, index, i).is_file(follow_symlinks=False) for i in range(item.instances)
    ):
        return
    base = f"https://{bucket(item.site)}.s3.amazonaws.com/"
    directory = download(f"{base}?list-type=2&prefix={item.prefix}/", 128 << 10)
    if b"<!DOCTYPE" in directory:
        raise PipelineError(Reason.INVALID_FILE)
    entries = ElementTree.fromstring(directory).findall("{*}Contents")
    if len(entries) != item.instances:
        raise PipelineError(Reason.INCOMPLETE_AUDIT)
    for number, entry in enumerate(entries):
        path = _instance(folder, index, number)
        if path.is_file(follow_symlinks=False):
            continue
        key = entry.findtext("{*}Key", "")
        size = int(entry.findtext("{*}Size", "0"))
        if (
            not re.fullmatch(f"{item.prefix}/{UUID}[.]dcm", key)
            or not 0 < size <= MAX_INSTANCE_BYTES
        ):
            raise PipelineError(Reason.INVALID_FILE)
        blob = download(base + key, size)
        if len(blob) != size or blob[128:132] != b"DICM":
            raise PipelineError(Reason.FILE_LENGTH)
        artifact.publish(path, blob)


@dataclass(frozen=True, slots=True, repr=False)
class Instance:
    series: Series
    path: Path
    digest: bytes

    def read(self) -> bytes:
        # The collection can take minutes to verify. Bind the exact buffer
        # passed to the decoder to the earlier collection-wide check.
        blob = artifact.read_file(self.path, MAX_INSTANCE_BYTES)
        if sha256(blob).digest() != self.digest:
            raise PipelineError(Reason.ARCHIVE_DIGEST)
        return blob


def instances(root: Path, collection: str) -> list[Instance]:
    """Authenticate the complete ordered bundle before passing any bytes to a decoder."""
    selected = series(root, collection)
    folder = artifact.private_directory(root / collection)
    items = []
    digest = sha256()
    for i, item in enumerate(selected):
        for j in range(item.instances):
            path = _instance(folder, i, j)
            identity = sha256(artifact.read_file(path, MAX_INSTANCE_BYTES)).digest()
            digest.update(identity)
            items.append(Instance(item, path, identity))
    if (len(items), digest.hexdigest()) != BUNDLES[collection]:
        raise PipelineError(Reason.ARCHIVE_DIGEST)
    return items


def fetch(root: Path) -> None:
    INDEX.fetch(root)
    for collection in BUNDLES:
        directory = artifact.private_directory(root / collection)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(
                lambda task, folder=directory: _fetch(folder, *task),
                enumerate(series(root, collection)),
                buffersize=12,
            ):
                pass
        instances(root, collection)

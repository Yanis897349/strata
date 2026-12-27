"""The CRADI test ZIP and table disagree. Join by key, exclude provider group zero."""

from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from zipfile import ZipFile

import preprocess
from acquire import Archive, Resumable
from errors import PipelineError, Reason
from view import raster
from view.sources import Case, Label, Part

_RELEASE = "https://zenodo.org/api/records/5493595/files"
TABLE = Archive(
    "CHARDI_label.xlsx",
    f"{_RELEASE}/CHARDI_label.xlsx/content",
    7188486,
    "02e3a3351ae5109e3e79e6bad82be04a387045654701e5f20f9adb07dda6a183",
)
IMAGES = Resumable(
    "CHARDI_test.zip",
    f"{_RELEASE}/CHARDI_test.zip/content",
    14597200308,
    "1e8e246b7d92f7cb8db8fcabb24647f693a4f5eabb660291e41d9936c6e60913",
)


def columns(row: ElementTree.Element, number: int, strings: list[str]) -> tuple[str, str]:
    """Read exactly one literal value from each of the two reference columns."""
    if row.get("r") != str(number):
        raise PipelineError(Reason.INVALID_COHORT)
    values: dict[str, str] = {}
    for cell in row:
        ref = cell.get("r", "")
        if ref not in (f"I{number}", f"M{number}"):
            continue
        column = ref[0]
        if column in values or cell.find("{*}f") is not None:
            raise PipelineError(Reason.INVALID_COHORT)
        text = cell.findtext("{*}v", "")
        match cell.get("t", "n"):
            case "s":
                if (
                    not text.isascii()
                    or not text.isdecimal()
                    or len(text) > 9
                    or int(text) >= len(strings)
                ):
                    raise PipelineError(Reason.INVALID_COHORT)
                text = strings[int(text)]
            case "n":
                pass
            case _:
                raise PipelineError(Reason.INVALID_COHORT)
        if not text.strip():
            raise PipelineError(Reason.INVALID_COHORT)
        values[column] = text
    if values.keys() != {"I", "M"}:
        raise PipelineError(Reason.INVALID_COHORT)
    return values["I"], values["M"]


def groups(table: ZipFile) -> dict[str, int]:
    # Avoid an Excel runtime, formula evaluation and opening external workbook links.
    result: dict[str, int] = {}
    strings = [
        node.findtext("{*}t", "")
        for node in ElementTree.fromstring(table.read("xl/sharedStrings.xml"))
    ]
    with table.open("xl/worksheets/sheet1.xml") as sheet:
        number = 0
        for _, row in ElementTree.iterparse(sheet):
            if not row.tag.endswith("}row"):
                continue
            number += 1
            folder, key = columns(row, number, strings)
            row.clear()
            if number == 1:
                if (folder, key) != ("folder", "new_id"):
                    raise PipelineError(Reason.INVALID_COHORT)
                continue
            if key in result or folder not in ("0", "1", "2", "3"):
                raise PipelineError(Reason.INVALID_COHORT)
            result[key] = int(folder)
    if not result:
        raise PipelineError(Reason.INVALID_COHORT)
    return result


def members(images: ZipFile, mapping: dict[str, int]) -> list[tuple[str, str]]:
    entries = []
    observed: Counter[int] = Counter()
    found: set[str] = set()
    for member in images.infolist():
        if member.is_dir():
            continue
        name = PurePosixPath(member.filename)
        key = name.stem
        if (
            name.suffix.lower() != ".png"
            or key not in mapping
            or key in found
            or not 0 < member.file_size <= preprocess.IMAGE_RULES.max_bytes
        ):
            raise PipelineError(Reason.INVALID_COHORT)
        found.add(key)
        observed[mapping[key]] += 1
        if mapping[key] in (1, 2):
            entries.append((member.filename, key))
    if observed != {0: 2299, 1: 2136, 2: 6005}:
        raise PipelineError(Reason.INVALID_COHORT)
    return entries


@dataclass(frozen=True, repr=False)
class Oversize:
    case: Case
    blob: bytes


def decode(pair: tuple[Case, bytes]) -> raster.Example | Oversize:
    # Keep images above the hard dimension limit in the denominator. The
    # probe must independently reject the original without running a graph.
    try:
        return raster.decode(pair)
    except PipelineError as error:
        if error.reason is not Reason.UNSUPPORTED_DIMENSIONS:
            raise
        return Oversize(*pair)


def examples(root: Path) -> Iterator[raster.Example | Oversize]:
    with TABLE.open_zip(root) as table:
        mapping = groups(table)
    with IMAGES.open_zip(root) as images:
        selected = members(images, mapping)
        with ThreadPoolExecutor(max_workers=3) as pool:
            files = (
                (Case("shanghai", key, Label.PA, Part.TEST), images.read(name))
                for name, key in selected
            )
            yield from pool.map(decode, files, buffersize=6)

"""Restricted, offline IDC research conversions. No desktop DICOM inference."""

import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import ComputedRadiographyImageStorage, DigitalXRayImageStorageForPresentation

import preprocess
from errors import PipelineError, Reason
from view import raster
from view.sources import Case, Label, Part
from view2 import releases

STORAGE = {"CR": ComputedRadiographyImageStorage, "DX": DigitalXRayImageStorageForPresentation}
VIEWS = {
    "AP": Label.AP,
    "PA": Label.PA,
    "LL": Label.LATERAL,
    "RL": Label.LATERAL,
    "LATERAL": Label.LATERAL,
}


def reference(region: str | None, position: str) -> Label | None:
    # A projection tag on an abdominal film is not a chest projection label.
    if region in ("ABDOMEN", "PELVIS"):
        return Label.OTHER
    if region == "CHEST":
        return VIEWS.get(position, Label.CHEST)
    return None


def checked_reference(item: releases.Series, ds: Dataset) -> Label | None:
    if ds.get("PatientID") != item.subject or ds.get("SeriesInstanceUID") != item.uid:
        raise PipelineError(Reason.INVALID_COHORT)
    position = ds.get("ViewPosition", "")
    label = reference(item.region, position)
    # The index normalizes region names. A missing or unfamiliar free-text
    # value cannot supply a new label. Reject explicit disagreements.
    raw = reference(ds.get("BodyPartExamined"), position)
    if label is not None and raw is not None and raw != label:
        raise PipelineError(Reason.INVALID_COHORT)
    return label


def _window(ds: Dataset, values: NDArray[np.int32]) -> NDArray[np.float64]:
    """Validate every LINEAR pair before mapping with the first one."""
    centers = np.atleast_1d(ds.get("WindowCenter"))
    widths = np.atleast_1d(ds.get("WindowWidth"))
    if (
        ds.get("VOILUTFunction") not in (None, "", "LINEAR")
        or centers.ndim != 1
        or not centers.size
        or centers.shape != widths.shape
        or any(
            a.dtype.kind not in "iuf" or not np.isfinite(a).all() or (np.abs(a) > 1e9).any()
            for a in (centers, widths)
        )
        or (widths < 1).any()
    ):
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    center, span = float(centers[0]) - 0.5, float(widths[0]) - 1
    if span == 0:
        return (values > center).astype(np.float64)
    return np.clip((values - center) / span + 0.5, 0, 1)


def _lut(ds: Dataset, values: NDArray[np.int32]) -> NDArray[np.float64]:
    """Clip indices in the input domain, including for 8-bit output tables."""
    item = ds.VOILUTSequence[0]
    descriptor = np.asarray(item.get("LUTDescriptor"))
    if descriptor.shape != (3,) or descriptor.dtype.kind not in "iu":
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    count, first, bits = map(int, descriptor)
    # DX specializes the generic 8/16-bit rule. Retain the explicit 12-bit
    # CR exception used for the authenticated research conversions.
    supported = 10 <= bits <= 16 if ds.Modality == "DX" else bits in (8, 12, 16)
    if not 0 <= count <= 65535 or not 0 <= first <= 65535 or not supported:
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    count = count or 65536
    data = item.get("LUTData")
    if isinstance(data, bytes):
        little = ds.file_meta.TransferSyntaxUID.is_little_endian
        if bits == 8 and little and len(data) == count + count % 2:
            # Packed 8-bit entries use a single pad byte for odd lengths.
            if count % 2 and data[-1] != 0:
                raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
            entries = np.frombuffer(data, dtype=np.uint8, count=count)
        elif len(data) == 2 * count:
            # Includes legacy 8-bit tables with zero-padded high bytes.
            entries = np.frombuffer(data, dtype="<u2" if little else ">u2")
        else:
            raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    else:
        entries = np.atleast_1d(data)
    if (
        entries.shape != (count,)
        or entries.dtype.kind not in "iu"
        or (entries < 0).any()
        or (entries >= 1 << bits).any()
    ):
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    indices = np.clip(values - first, 0, count - 1)
    return entries[indices].astype(np.float64) * (255 / ((1 << bits) - 1))


def display_table(ds: Dataset) -> preprocess.Pixels:
    """First linear window if available, else first VOI LUT. Invert at most once."""
    bits = int(ds.BitsStored)
    mono = ds.PhotometricInterpretation
    polarity = "INVERSE" if mono == "MONOCHROME1" else "IDENTITY"
    if (
        not 8 <= bits <= 16
        or ds.BitsAllocated not in (8, 16)
        or ds.BitsAllocated < bits
        or ds.HighBit != bits - 1
        or ds.PixelRepresentation != 0
        or ds.SamplesPerPixel != 1
        or mono not in ("MONOCHROME1", "MONOCHROME2")
        or ds.get("PresentationLUTShape", polarity) != polarity
        or ds.get("PresentationIntentType") not in (None, "", "FOR PRESENTATION")
        or ds.get("ImageRotation", 0) != 0
        or ds.get("ImageHorizontalFlip", "N") != "N"
        or float(ds.get("RescaleSlope", 1)) != 1
        or float(ds.get("RescaleIntercept", 0)) != 0
        or any(
            tag in ds
            for tag in (
                "ModalityLUTSequence",
                "PresentationLUTSequence",
                "PixelPaddingValue",
                "PixelPaddingRangeLimit",
            )
        )
    ):
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    values = np.arange(1 << bits, dtype=np.int32)
    if "WindowCenter" in ds or "WindowWidth" in ds:
        # Preserve the reviewed two-step FP64 scale through the stored range.
        maximum = (1 << bits) - 1
        mapped = _window(ds, values) * maximum * (255 / maximum)
    elif ds.get("VOILUTSequence"):
        mapped = _lut(ds, values)
    else:
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    levels = np.rint(mapped).astype(np.uint8)
    if mono == "MONOCHROME1":
        levels = 255 - levels
    return levels


def render(ds: Dataset) -> preprocess.Pixels:
    preprocess.check_size(int(ds.Columns), int(ds.Rows))
    storage = STORAGE.get(ds.get("Modality"))
    if storage is None or ds.get("SOPClassUID") != storage or int(ds.get("NumberOfFrames", 1)) != 1:
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    lookup = display_table(ds)
    pixels = ds.pixel_array
    if (
        pixels.shape != (ds.Rows, ds.Columns)
        or pixels.dtype.kind != "u"
        or pixels.max() >= len(lookup)
    ):
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE)
    gray = Image.fromarray(lookup[pixels])
    size = (preprocess.SIDE, preprocess.SIDE)
    return np.asarray(gray.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)


def source_map(items: list[releases.Instance]) -> dict[str, str]:
    # RICORD reports four contributing sites, but the public keys separate only
    # three groups. Report anonymous strata, never infer hospital identities.
    keys = sorted(
        {i.series.subject.rpartition("-")[0] for i in items if i.series.site == releases.RICORD}
    )
    if keys and (len(keys) != 3 or not keys[0]):
        raise PipelineError(Reason.INVALID_GROUPS)
    return dict(zip(keys, ("ricord_a", "ricord_b", "ricord_c"), strict=True)) if keys else {}


@contextmanager
def _private_decode() -> Iterator[None]:
    # pydicom logs a message before raising its warning. The research reader
    # runs serially. Restore the logger before yielding anything to callers.
    logger = logging.getLogger("pydicom")
    level = logger.level
    try:
        logger.setLevel(logging.CRITICAL + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            yield
    except Warning:
        raise PipelineError(Reason.INVALID_SUBJECT_OR_IMAGE) from None
    finally:
        logger.setLevel(level)


def examples(root: Path, collection: str) -> Iterator[raster.Example]:
    items = releases.instances(root, collection)
    strata = source_map(items)
    for instance in items:
        item = instance.series
        site = strata[item.subject.rpartition("-")[0]] if strata else item.site
        with _private_decode():
            ds = dcmread(BytesIO(instance.read()))
            label = checked_reference(item, ds)
            if label is None:
                # The index does not specify a supported body part.
                continue
            pixels = render(ds)
        case = Case(site, item.subject, label, Part.TEST)
        yield raster.from_pixels(case, pixels)

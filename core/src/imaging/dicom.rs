mod reader;

use std::sync::atomic::AtomicBool;
use vyna_dcm_core::{Tag, Vr, sop_class, tags::*};

use super::{
    BLOCK, Curve, Dimensions, Encoding, Error, Radiograph, Result, Source, WindowLevel,
    check_cancel,
};
use reader::Fields;

pub(super) fn decode(bytes: &[u8], cancel: &AtomicBool) -> Result<Radiograph> {
    let fields = reader::read(bytes, cancel)?;
    let source = match (fields.uid(SOP_CLASS_UID)?, fields.text(MODALITY)?) {
        (sop_class::CR_IMAGE, None | Some("CR")) => Source::Cr,
        (sop_class::DX_PRESENTATION, None | Some("DX")) => Source::Dx,
        _ => return Err(Error::Object),
    };
    if !matches!(
        fields.text(PRESENTATION_INTENT_TYPE)?,
        None | Some("FOR PRESENTATION")
    ) {
        return Err(Error::Object);
    }
    if [
        MODALITY_LUT_SEQUENCE,
        PRESENTATION_LUT_SEQUENCE,
        SHUTTER_SHAPE,
    ]
    .into_iter()
    .any(|tag| fields.get(tag).is_some())
    {
        return Err(Error::Presentation);
    }
    if [
        FLOAT_PIXEL_DATA,
        DOUBLE_FLOAT_PIXEL_DATA,
        PIXEL_DATA_PROVIDER_URL,
    ]
    .into_iter()
    .any(|tag| fields.get(tag).is_some())
    {
        return Err(Error::Grayscale);
    }
    if let Some(frames) = fields.text(NUMBER_OF_FRAMES)?
        && positive_integer(frames)? != 1
    {
        return Err(Error::Frames);
    }
    let width = u32::from(fields.us(COLUMNS)?);
    let height = u32::from(fields.us(ROWS)?);
    let size = Dimensions::new(width, height)?;
    let count = size.pixels();
    let allocated = fields.us(BITS_ALLOCATED)?;
    let encoding = encoding(&fields, source, allocated)?;
    let preset = preset(&fields, source)?;
    let aspect = pixel_aspect(&fields, size)?;

    let (vr, bytes) = fields.get(PIXEL_DATA).ok_or(Error::Invalid)?;
    if vr != Vr::Ow && !(allocated == 8 && vr == Vr::Ob) {
        return Err(Error::Invalid);
    }
    let len = count * usize::from(allocated / 8);
    if bytes.len() != len.next_multiple_of(2) {
        return Err(Error::Invalid);
    }

    // PS3.5 §8.1.1. High bits outside Bits Stored are unspecified. The
    // even-length pad byte on an odd number of 8-bit pixels is not a sample.
    let mask = u16::MAX >> (16 - encoding.bits);
    let mut samples = Vec::with_capacity(count);
    for block in bytes[..len].chunks(BLOCK) {
        check_cancel(cancel)?;
        if allocated == 8 {
            samples.extend(block.iter().map(|&v| u16::from(v) & mask));
        } else {
            samples.extend(
                block
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&v| u16::from_le_bytes(v) & mask),
            );
        }
    }
    Radiograph::from_samples(source, size, aspect, encoding, samples, preset, cancel)
}

fn encoding(fields: &Fields, source: Source, allocated: u16) -> Result<Encoding> {
    let bits = fields.us(BITS_STORED)?;
    if fields.us(SAMPLES_PER_PIXEL)? != 1 || !matches!(allocated, 8 | 16) {
        return Err(Error::Grayscale);
    }
    if !(1..=allocated).contains(&bits) || fields.us(HIGH_BIT)? != bits - 1 {
        return Err(Error::Invalid);
    }
    let signed = match fields.us(PIXEL_REPRESENTATION)? {
        0 => false,
        1 => true,
        _ => return Err(Error::Invalid),
    };
    let mono1 = match fields.text(PHOTOMETRIC_INTERPRETATION)? {
        Some("MONOCHROME1") => true,
        Some("MONOCHROME2") => false,
        _ => return Err(Error::Grayscale),
    };
    // DX encodes the same polarity twice. Applying both would invert twice.
    let shape = if mono1 { "INVERSE" } else { "IDENTITY" };
    if fields
        .text(PRESENTATION_LUT_SHAPE)?
        .is_some_and(|value| value != shape)
    {
        return Err(Error::Presentation);
    }
    let (slope, intercept) = match (fields.text(RESCALE_SLOPE)?, fields.text(RESCALE_INTERCEPT)?) {
        (None, None) => (1., 0.),
        (Some(m), Some(b)) => (decimal(m)?, decimal(b)?),
        _ => return Err(Error::Invalid),
    };
    if slope == 0.
        || (source == Source::Dx && (signed || bits < 6 || slope != 1. || intercept != 0.))
    {
        return Err(Error::Invalid);
    }

    let mut encoding = Encoding {
        bits,
        signed,
        mono1,
        slope,
        intercept,
        padding: None,
    };
    let (min, max) = encoding.stored_bounds();

    // PS3.3 C.7.5.1.1.2 constrains padding to the stored domain, with
    // endpoints ordered from the background toward the foreground.
    let padding = |tag: Tag| -> Result<Option<i32>> {
        let value = match fields.get(tag) {
            None => return Ok(None),
            Some((Vr::Us, [a, b])) if !signed => i32::from(u16::from_le_bytes([*a, *b])),
            Some((Vr::Ss, [a, b])) if signed => i32::from(i16::from_le_bytes([*a, *b])),
            _ => return Err(Error::Invalid),
        };
        if !(min..=max).contains(&value) {
            return Err(Error::Invalid);
        }
        Ok(Some(value))
    };
    encoding.padding = match (
        padding(PIXEL_PADDING_VALUE)?,
        padding(PIXEL_PADDING_RANGE_LIMIT)?,
    ) {
        (None, None) => None,
        (Some(value), limit) => {
            let limit = limit.unwrap_or(value);
            let (low, high) = if mono1 {
                (limit, value)
            } else {
                (value, limit)
            };
            if low > high {
                return Err(Error::Invalid);
            }
            Some((low, high))
        }
        _ => return Err(Error::Invalid),
    };
    Ok(encoding)
}

fn decimal(value: &str) -> Result<f64> {
    let value = value.trim_matches(' ');
    let number: f64 = value.parse().map_err(|_| Error::Invalid)?;
    // Restrict the research viewer to a finite, numerically usable range.
    if value.len() > 16 || !number.is_finite() || number.abs() > 1e9 {
        return Err(Error::Invalid);
    }
    Ok(number)
}

fn positive_integer(value: &str) -> Result<i32> {
    let value = value.trim_matches(' ');
    let number: i32 = value.parse().map_err(|_| Error::Invalid)?;
    if value.len() > 12 || number <= 0 {
        return Err(Error::Invalid);
    }
    Ok(number)
}

fn preset(fields: &Fields, source: Source) -> Result<Option<WindowLevel>> {
    // An empty type 3 element has the same meaning as absence (PS3.5 §7.4.5).
    let function = fields.text(VOILUT_FUNCTION)?.filter(|v| !v.is_empty());
    let windows = (fields.text(WINDOW_CENTER)?, fields.text(WINDOW_WIDTH)?);
    let (centers, widths) = match windows {
        (Some(c), Some(w)) => (c, w),
        // DX for presentation requires VOI. A LUT alone isn't usable here.
        (None, None)
            if source == Source::Dx
                || fields.get(VOILUT_SEQUENCE).is_some()
                || function.is_some() =>
        {
            return Err(Error::Presentation);
        }
        (None, None) => return Ok(None),
        _ => return Err(Error::Invalid),
    };
    let curve = match function {
        None | Some("LINEAR") => Curve::Linear,
        Some("LINEAR_EXACT") => Curve::LinearExact,
        Some("SIGMOID") => Curve::Sigmoid,
        _ => return Err(Error::Presentation),
    };
    let mut first = None;
    let mut widths = widths.split('\\');
    for center in centers.split('\\') {
        let center = decimal(center)?;
        let width = decimal(widths.next().ok_or(Error::Invalid)?)?;
        first.get_or_insert(WindowLevel::new(center, width, curve)?);
    }
    if widths.next().is_some() {
        return Err(Error::Invalid);
    }
    Ok(first)
}

fn pixel_aspect(fields: &Fields, size: Dimensions) -> Result<f64> {
    for tag in [
        PIXEL_SPACING,
        IMAGER_PIXEL_SPACING,
        NOMINAL_SCANNED_PIXEL_SPACING,
        PIXEL_ASPECT_RATIO,
    ] {
        if let Some(value) = fields.text(tag)?.filter(|v| !v.is_empty()) {
            let (row, col) = value.split_once('\\').ok_or(Error::Invalid)?;
            let (row, col) = if tag == PIXEL_ASPECT_RATIO {
                (
                    f64::from(positive_integer(row)?),
                    f64::from(positive_integer(col)?),
                )
            } else {
                (decimal(row)?, decimal(col)?)
            };
            // A singleton axis may have zero spacing (PS3.3 10.7.1.3).
            // Try the next source when no ratio can be inferred.
            if (row == 0. || col == 0.)
                && (row > 0. || (size.height == 1 && row == 0.))
                && (col > 0. || (size.width == 1 && col == 0.))
            {
                continue;
            }
            return super::row_aspect(row, col);
        }
    }
    Ok(1.)
}

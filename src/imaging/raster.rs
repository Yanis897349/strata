use std::{io::Cursor, sync::atomic::AtomicBool};

use image::{ImageFormat, metadata::Orientation};
use png::{BitDepth, ColorType, DecodeOptions, Decoder, DecodingError, Transformations};
use zune_jpeg::{
    JpegDecoder,
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
};

use super::{Dimensions, Encoding, Error, Radiograph, Result, Source, check_cancel, row_aspect};

pub(super) fn decode(bytes: &[u8], cancel: &AtomicBool) -> Result<Radiograph> {
    match image::guess_format(bytes) {
        Ok(ImageFormat::Png) => png(bytes, cancel),
        Ok(ImageFormat::Jpeg) => jpeg(bytes, cancel),
        _ => Err(Error::Format),
    }
}

fn check_orientation(exif: Option<&[u8]>) -> Result<()> {
    match exif.and_then(Orientation::from_exif_chunk) {
        None | Some(Orientation::NoTransforms) => Ok(()),
        _ => Err(Error::Presentation),
    }
}

fn png(bytes: &[u8], cancel: &AtomicBool) -> Result<Radiograph> {
    let failure = |error| match error {
        DecodingError::LimitsExceeded => Error::TooLarge,
        _ => Error::Invalid,
    };
    let mut options = DecodeOptions::default();
    options.set_ignore_text_chunk(true);
    options.set_ignore_iccp_chunk(true);
    options.set_ignore_checksums(false);
    options.set_skip_ancillary_crc_failures(false);
    let mut input = Cursor::new(bytes);
    let mut decoder = Decoder::new_with_options(&mut input, options);
    let header = decoder.read_header_info().map_err(failure)?;
    let size = Dimensions::new(header.width, header.height)?;
    let encoded_depth = header.bit_depth;
    decoder.set_transformations(Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(failure)?;
    if reader.info().animation_control.is_some() {
        return Err(Error::Frames);
    }
    let depth = match reader.output_color_type() {
        (ColorType::Grayscale, depth @ (BitDepth::Eight | BitDepth::Sixteen)) => depth,
        _ => return Err(Error::Grayscale),
    };
    // Density is the reciprocal of pitch. pHYs stores pixels per unit.
    let aspect = match reader.info().pixel_dims {
        Some(dims) => row_aspect(f64::from(dims.xppu), f64::from(dims.yppu))?,
        None => 1.,
    };
    check_cancel(cancel)?;
    let mut data = vec![0; reader.output_buffer_size().ok_or(Error::TooLarge)?];
    reader.next_frame(&mut data).map_err(failure)?;
    // next_frame stops before checking IEND and any trailing metadata.
    reader.finish().map_err(failure)?;
    check_orientation(reader.info().exif_metadata.as_deref())?;
    if input.position() != bytes.len() as u64 {
        return Err(Error::Invalid);
    }
    check_cancel(cancel)?;
    let samples = if depth == BitDepth::Sixteen {
        data.as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_be_bytes)
            .collect()
    } else {
        data.into_iter().map(u16::from).collect()
    };
    Radiograph::from_samples(
        Source::Png {
            depth: encoded_depth,
        },
        size,
        aspect,
        Encoding::unsigned(depth as u16),
        samples,
        None,
        cancel,
    )
}

// zune-jpeg skips JFIF density. Only a JFIF APP0 immediately following
// SOI defines this field. Do not search for markers in compressed data.
fn jfif_aspect(bytes: &[u8]) -> Result<f64> {
    if !bytes.starts_with(&[0xff, 0xd8, 0xff, 0xe0]) || bytes.get(6..11) != Some(b"JFIF\0") {
        return Ok(1.);
    }
    let Some([a, b, .., units, x1, x2, y1, y2]) = bytes.get(4..18) else {
        return Err(Error::Invalid);
    };
    if u16::from_be_bytes([*a, *b]) < 16 || *units > 2 {
        return Err(Error::Invalid);
    }
    let x = u16::from_be_bytes([*x1, *x2]);
    let y = u16::from_be_bytes([*y1, *y2]);
    row_aspect(f64::from(x), f64::from(y))
}

fn jpeg(bytes: &[u8], cancel: &AtomicBool) -> Result<Radiograph> {
    // Allow all u16 dimensions in the header, then apply our shared limits
    // before decoding. The codec otherwise reports an oversized side as corruption.
    if !bytes.ends_with(&[0xff, 0xd9]) {
        return Err(Error::Invalid);
    }
    let options = DecoderOptions::default()
        .set_strict_mode(true)
        .set_max_width(u16::MAX.into())
        .set_max_height(u16::MAX.into())
        .jpeg_set_out_colorspace(ColorSpace::Luma);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(|_| Error::Invalid)?;
    let (width, height) = decoder.dimensions().ok_or(Error::Invalid)?;
    let size = Dimensions::new(width as u32, height as u32)?;
    if decoder.input_colorspace() != Some(ColorSpace::Luma) {
        return Err(Error::Grayscale);
    }
    let aspect = jfif_aspect(bytes)?;
    check_orientation(decoder.exif().map(Vec::as_slice))?;
    check_cancel(cancel)?;
    let pixels = decoder.decode().map_err(|_| Error::Invalid)?;
    if !decoder.inner_reader().eof().map_err(|_| Error::Invalid)? {
        return Err(Error::Invalid);
    }
    check_cancel(cancel)?;
    let samples = pixels.into_iter().map(u16::from).collect();
    Radiograph::from_samples(
        Source::Jpeg,
        size,
        aspect,
        Encoding::unsigned(8),
        samples,
        None,
        cancel,
    )
}

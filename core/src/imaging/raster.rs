use std::{io::Cursor, sync::atomic::AtomicBool};

use image::ImageFormat;
use png::{BitDepth, ColorType, DecodeOptions, Decoder, DecodingError, Transformations};
use zune_jpeg::{
    JpegDecoder, Marker,
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
};

use super::{
    BLOCK, Dimensions, Encoding, Error, IMAGE_RULES, Radiograph, Result, Source, check_cancel,
    row_aspect,
};

pub(super) fn decode(bytes: &[u8], cancel: &AtomicBool) -> Result<Radiograph> {
    match image::guess_format(bytes) {
        Ok(ImageFormat::Png) => png(bytes, cancel),
        Ok(ImageFormat::Jpeg) => jpeg(bytes, cancel),
        _ => Err(Error::Format),
    }
}

// TIFF 6.0 §2. A generic orientation lookup cannot distinguish a missing
// tag from a malformed one and can stop at the first of two conflicting tags.
// Read only IFD0. Never follow pointers to thumbnails or other metadata.
fn check_orientation(exif: &[u8]) -> Result<()> {
    let (magic, rest) = exif.split_first_chunk::<4>().ok_or(Error::Presentation)?;
    let little = match magic {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return Err(Error::Presentation),
    };
    let short = if little {
        u16::from_le_bytes
    } else {
        u16::from_be_bytes
    };
    let long = if little {
        u32::from_le_bytes
    } else {
        u32::from_be_bytes
    };
    let start = long(*rest.first_chunk().ok_or(Error::Presentation)?) as usize;
    if start < 8 {
        return Err(Error::Presentation);
    }
    let (count, fields) = exif
        .get(start..)
        .and_then(|ifd| ifd.split_first_chunk::<2>())
        .ok_or(Error::Presentation)?;
    let len = usize::from(short(*count)) * 12;
    if fields.len() < len + 4 {
        // The directory ends with a next-IFD offset.
        return Err(Error::Presentation);
    }
    let mut seen = false;
    for field in fields[..len].as_chunks::<12>().0 {
        if short([field[0], field[1]]) != 0x0112 {
            continue;
        }
        // Orientation is exactly one SHORT. Only the stored orientation is supported.
        if seen
            || short([field[2], field[3]]) != 3
            || long([field[4], field[5], field[6], field[7]]) != 1
            || short([field[8], field[9]]) != 1
        {
            return Err(Error::Presentation);
        }
        seen = true;
    }
    Ok(())
}

// The PNG reader can silently discard malformed ancillary chunks. In particular,
// it keeps the first density or orientation while Pillow can keep the last.
// Inspect presentation metadata without copying pixels.
// The decoder below still owns checksums, sample decoding and the end marker.
fn check_png_presentation(bytes: &[u8], cancel: &AtomicBool) -> Result<()> {
    let mut chunks = bytes.get(8..).ok_or(Error::Invalid)?;
    let (mut seen_idat, mut density, mut exif) = (false, false, false);
    while !chunks.is_empty() {
        check_cancel(cancel)?;
        let (len, rest) = chunks.split_first_chunk::<4>().ok_or(Error::Invalid)?;
        let (kind, rest) = rest.split_first_chunk::<4>().ok_or(Error::Invalid)?;
        let (data, rest) = rest
            .split_at_checked(u32::from_be_bytes(*len) as usize)
            .ok_or(Error::Invalid)?;
        chunks = rest.get(4..).ok_or(Error::Invalid)?; // CRC
        match kind {
            b"IDAT" => seen_idat = true,
            b"IEND" => break,
            b"acTL" | b"fcTL" | b"fdAT" => return Err(Error::Frames),
            b"tRNS" => return Err(Error::Grayscale),
            b"pHYs" => {
                if seen_idat || density || data.len() != 9 || data[8] > 1 {
                    return Err(Error::Presentation);
                }
                density = true;
            }
            b"eXIf" => {
                if seen_idat || exif {
                    return Err(Error::Presentation);
                }
                check_orientation(data)?;
                exif = true;
            }
            b"iTXt" | b"tEXt" | b"zTXt" => {
                // Pillow can also source orientation from text. Check only the
                // keyword, without expanding a compressed profile or parsing XML.
                let keyword = data[..data.len().min(80)]
                    .split(|&b| b == 0)
                    .next()
                    .unwrap_or_default();
                if IMAGE_RULES
                    .unsupported_png_profiles
                    .iter()
                    .any(|key| key.as_bytes() == keyword)
                {
                    return Err(Error::Presentation);
                }
            }
            _ => {}
        }
    }
    Ok(())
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
    check_png_presentation(bytes, cancel)?;
    let encoded_depth = header.bit_depth;
    decoder.set_transformations(Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(failure)?;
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

// T.81 B.1.1. Skip complete length-delimited segments, including any
// thumbnails. Within a scan, FF 00 is a literal FF and FF FF is fill.
// zune-jpeg skips JFIF density and retains only the last EXIF block.
fn jpeg_presentation(bytes: &[u8], cancel: &AtomicBool) -> Result<f64> {
    let mut rest = bytes.strip_prefix(b"\xff\xd8").ok_or(Error::Invalid)?;
    let mut aspect = 1.;
    let (mut first, mut seen_scan, mut exif) = (true, false, false);
    while !rest.is_empty() {
        check_cancel(cancel)?;
        let block = &rest[..rest.len().min(BLOCK)];
        let Some(start) = block.iter().position(|&b| b == 0xff) else {
            rest = &rest[block.len()..];
            continue;
        };
        rest = &rest[start + 1..];
        let (&code, tail) = rest.split_first().ok_or(Error::Invalid)?;
        if code == 0xff {
            continue;
        }
        rest = tail;
        let marker = Marker::from_u8(code).ok_or(Error::Invalid)?;
        match marker {
            Marker::UNKNOWN(0 | 1) | Marker::RST(_) => continue,
            Marker::EOI if rest.is_empty() => return Ok(aspect),
            Marker::SOI | Marker::EOI => return Err(Error::Invalid),
            _ => {}
        }
        // The declared length includes its own two bytes.
        let length = u16::from_be_bytes(*rest.first_chunk().ok_or(Error::Invalid)?);
        let (segment, tail) = rest
            .split_at_checked(usize::from(length))
            .ok_or(Error::Invalid)?;
        let data = segment.get(2..).ok_or(Error::Invalid)?;
        rest = tail;
        match marker {
            Marker::SOS => seen_scan = true,
            Marker::APP(0) if data.starts_with(b"JFIF\0") => {
                if !first {
                    return Err(Error::Presentation);
                }
                let Some([_, _, units, x1, x2, y1, y2, _, _]) = data.get(5..14) else {
                    return Err(Error::Invalid);
                };
                if *units > 2 {
                    return Err(Error::Invalid);
                }
                let x = u16::from_be_bytes([*x1, *x2]);
                let y = u16::from_be_bytes([*y1, *y2]);
                aspect = row_aspect(f64::from(x), f64::from(y))?;
            }
            Marker::APP(1) if data.starts_with(b"Exif\0\0") => {
                if seen_scan || exif {
                    return Err(Error::Presentation);
                }
                check_orientation(&data[6..])?;
                exif = true;
            }
            _ => {}
        }
        first = false;
    }
    Err(Error::Invalid)
}

fn jpeg(bytes: &[u8], cancel: &AtomicBool) -> Result<Radiograph> {
    // Allow all u16 dimensions in the header, then apply our shared limits
    // before decoding. The codec otherwise reports an oversized side as corruption.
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
    let aspect = jpeg_presentation(bytes, cancel)?;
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

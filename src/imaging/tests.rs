use std::{collections::BTreeMap, io::Write};

use image::{
    ExtendedColorType, ImageEncoder,
    codecs::{jpeg::JpegEncoder, png::PngEncoder},
};
use tempfile::NamedTempFile;
use vyna_dcm_core::{Tag, TransferSyntax, Vr, sop_class, tags::*};

use super::*;

static ACTIVE: AtomicBool = AtomicBool::new(false);

struct Fixture {
    syntax: TransferSyntax,
    class: &'static str,
    fields: BTreeMap<Tag, (Vr, Vec<u8>)>,
}

impl Fixture {
    fn new() -> Self {
        let mut file = Self {
            syntax: TransferSyntax::ExplicitVrLittleEndian,
            class: sop_class::CR_IMAGE,
            fields: BTreeMap::new(),
        };
        file.text(SOP_INSTANCE_UID, Vr::Ui, "2.25.123");
        file.text(PHOTOMETRIC_INTERPRETATION, Vr::Cs, "MONOCHROME2");
        for (tag, value) in [
            (ROWS, 1),
            (COLUMNS, 3),
            (SAMPLES_PER_PIXEL, 1),
            (BITS_ALLOCATED, 8),
            (BITS_STORED, 8),
            (HIGH_BIT, 7),
            (PIXEL_REPRESENTATION, 0),
        ] {
            file.us(tag, value);
        }
        file.fields
            .insert(PIXEL_DATA, (Vr::Ob, vec![0, 127, 255, 42]));
        file
    }

    fn text(&mut self, tag: Tag, vr: Vr, value: &str) {
        self.fields.insert(tag, (vr, value.as_bytes().to_vec()));
    }

    fn us(&mut self, tag: Tag, value: u16) {
        self.fields
            .insert(tag, (Vr::Us, value.to_le_bytes().to_vec()));
    }

    fn encode(mut self) -> Vec<u8> {
        let mut meta = Vec::new();
        for (tag, uid) in [
            (MEDIA_STORAGE_SOP_CLASS_UID, self.class),
            (MEDIA_STORAGE_SOP_INSTANCE_UID, "2.25.123"),
            (TRANSFER_SYNTAX_UID, self.syntax.uid()),
        ] {
            element(&mut meta, true, tag, Vr::Ui, uid.as_bytes());
        }
        let mut bytes = Vec::new();
        element(
            &mut bytes,
            true,
            FILE_META_INFORMATION_GROUP_LENGTH,
            Vr::Ul,
            &(meta.len() as u32).to_le_bytes(),
        );
        bytes.extend(meta);
        self.text(SOP_CLASS_UID, Vr::Ui, self.class);
        for (tag, (vr, data)) in self.fields {
            element(&mut bytes, self.syntax.is_explicit_vr(), tag, vr, &data);
        }
        bytes
    }

    fn decode(self) -> Result<Radiograph> {
        dicom::decode(&self.encode(), &ACTIVE)
    }
}

fn element(out: &mut Vec<u8>, explicit: bool, tag: Tag, vr: Vr, bytes: &[u8]) {
    out.extend(tag.0.to_le_bytes());
    out.extend(tag.1.to_le_bytes());
    let len = bytes.len().next_multiple_of(2);
    if explicit {
        out.extend(vr.code());
        if vr.uses_long_form() {
            out.extend([0, 0]);
            out.extend((len as u32).to_le_bytes());
        } else {
            out.extend((len as u16).to_le_bytes());
        }
    } else {
        out.extend((len as u32).to_le_bytes());
    }
    out.extend_from_slice(bytes);
    if bytes.len() != len {
        out.push(if vr == Vr::Ui { 0 } else { b' ' });
    }
}

fn gray(image: &Radiograph, display: Display) -> Vec<u8> {
    image
        .render(display, &ACTIVE)
        .expect("frame")
        .pixels()
        .map(|p| {
            let [r, g, b, a] = p.0;
            assert_eq!([g, b, a], [r, r, 255]);
            r
        })
        .collect()
}

#[test]
fn voi_functions_follow_the_dicom_threshold_and_fractional_offsets() {
    for (curve, width, expected) in [
        (Curve::Linear, 4., [0, 85, 170, 255, 255]),
        (Curve::Linear, 1., [0, 0, 255, 255, 255]),
        (Curve::LinearExact, 4., [0, 64, 128, 191, 255]),
        (Curve::Sigmoid, 4., [30, 69, 128, 186, 225]),
    ] {
        let wl = WindowLevel::new(2., width, curve).expect("valid window");
        assert_eq!([0., 1., 2., 3., 4.].map(|x| wl.map(x)), expected);
    }
}

#[test]
fn linear_windows_round_half_gray_steps_consistently() {
    for window in [
        WindowLevel::range(0., 10.),
        WindowLevel::new(5., 10., Curve::LinearExact).expect("exact"),
    ] {
        // 1/10 of 255 is exactly 25.5. Converting through a rounded
        // fraction first used to give 25 for this sample.
        assert_eq!(
            [1., 3., 5., 7., 9.].map(|v| window.map(v)),
            [26, 77, 128, 179, 230]
        );
    }
}

#[test]
fn extensionless_part10_ignores_preamble_icon_and_odd_padding_and_inverts_once() {
    let mut file = Fixture::new();
    file.class = sop_class::DX_PRESENTATION;
    file.text(MODALITY, Vr::Cs, "DX");
    file.text(PRESENTATION_INTENT_TYPE, Vr::Cs, "FOR PRESENTATION");
    file.text(WINDOW_CENTER, Vr::Ds, "128");
    file.text(WINDOW_WIDTH, Vr::Ds, "256");
    file.text(PHOTOMETRIC_INTERPRETATION, Vr::Cs, "MONOCHROME1");
    file.text(PRESENTATION_LUT_SHAPE, Vr::Cs, "INVERSE");
    file.text(PIXEL_SPACING, Vr::Ds, "0.3\\0.15");
    file.text(IMAGER_PIXEL_SPACING, Vr::Ds, "1\\1");
    let mut icon = Vec::new();
    element(&mut icon, true, ROWS, Vr::Us, &99u16.to_le_bytes());
    element(&mut icon, true, PIXEL_DATA, Vr::Ob, &[1, 2]);
    let mut sequence = Vec::new();
    element(&mut sequence, false, ITEM, Vr::Un, &icon);
    file.fields.insert(ICON_IMAGE_SEQUENCE, (Vr::Sq, sequence));
    let mut bytes = vec![0x77; 128];
    bytes.extend(b"DICM");
    bytes.extend(file.encode());
    let mut local = NamedTempFile::new().expect("scratch");
    local.write_all(&bytes).expect("fixture");
    let image = open(local.path(), &ACTIVE).expect("DX");
    assert_eq!(image.row_aspect, 2.);
    assert_eq!(gray(&image, image.original), [255, 128, 0]);
    assert_eq!(
        gray(
            &image,
            Display {
                inverted: true,
                ..image.original
            }
        ),
        [0, 127, 255]
    );
    assert_eq!(image.samples, [0, 127, 255]);
}

#[test]
fn implicit_signed_samples_mask_high_bits_then_exclude_padding_before_rescale() {
    let mut file = Fixture::new();
    file.syntax = TransferSyntax::ImplicitVrLittleEndian;
    file.us(COLUMNS, 4);
    file.us(BITS_ALLOCATED, 16);
    file.us(BITS_STORED, 12);
    file.us(HIGH_BIT, 11);
    file.us(PIXEL_REPRESENTATION, 1);
    file.us(PIXEL_PADDING_VALUE, (-2048i16) as u16);
    file.us(PIXEL_PADDING_RANGE_LIMIT, (-2i16) as u16);
    file.text(RESCALE_SLOPE, Vr::Ds, "-2");
    file.text(RESCALE_INTERCEPT, Vr::Ds, "100");
    file.fields
        .insert(PIXEL_DATA, (Vr::Ow, vec![0, 0xa8, 255, 15, 0, 240, 255, 7]));
    let image = file.decode().expect("CR");
    assert_eq!(
        image
            .samples
            .iter()
            .map(|&v| image.encoding.stored(v))
            .collect::<Vec<_>>(),
        [-2048, -1, 0, 2047]
    );
    assert_eq!(image.full_range, WindowLevel::range(-3994., 102.));
    assert_eq!(image.original.window, WindowLevel::range(-3994., 4196.));
    assert_eq!(gray(&image, image.original), [0, 128, 127, 0]);
    assert_eq!(
        gray(
            &image,
            Display {
                inverted: true,
                window: image.full_range
            }
        ),
        [0, 0, 0, 255]
    );
}

#[test]
fn padding_limits_are_valid_stored_values_ordered_by_polarity() {
    for (photo, value, limit) in [
        ("MONOCHROME2", 256, 256),
        ("MONOCHROME2", 0, 256),
        ("MONOCHROME2", 10, 0),
        ("MONOCHROME1", 126, 255),
    ] {
        let mut file = Fixture::new();
        file.text(PHOTOMETRIC_INTERPRETATION, Vr::Cs, photo);
        file.us(PIXEL_PADDING_VALUE, value);
        file.us(PIXEL_PADDING_RANGE_LIMIT, limit);
        assert_eq!(file.decode().err(), Some(Error::Invalid));
    }
    let mut file = Fixture::new();
    file.text(PHOTOMETRIC_INTERPRETATION, Vr::Cs, "MONOCHROME1");
    file.us(PIXEL_PADDING_VALUE, 255);
    file.us(PIXEL_PADDING_RANGE_LIMIT, 127);
    let image = file.decode().expect("only one non-padding value");
    assert_eq!(gray(&image, image.original), [255, 0, 0]);
    assert_eq!(
        gray(
            &image,
            Display {
                window: image.full_range,
                inverted: false
            }
        ),
        [127, 0, 0]
    );
}

#[test]
fn first_paired_window_takes_precedence_over_an_alternative_lut() {
    let mut file = Fixture::new();
    file.text(WINDOW_CENTER, Vr::Ds, "127.5\\255");
    file.text(WINDOW_WIDTH, Vr::Ds, "100\\60");
    file.text(VOILUT_FUNCTION, Vr::Cs, "LINEAR_EXACT");
    file.fields.insert(VOILUT_SEQUENCE, (Vr::Sq, vec![]));
    let image = file.decode().expect("window");
    assert_eq!(
        image.original.window,
        WindowLevel::new(127.5, 100., Curve::LinearExact).expect("valid window")
    );
    assert_eq!(image.full_range, WindowLevel::range(0., 255.));
    assert_eq!(gray(&image, image.original), [0, 126, 255]);
}

#[test]
fn empty_optional_voi_function_has_the_same_meaning_as_absence() {
    for window in [false, true] {
        let mut file = Fixture::new();
        file.text(VOILUT_FUNCTION, Vr::Cs, "");
        if window {
            file.text(WINDOW_CENTER, Vr::Ds, "128");
            file.text(WINDOW_WIDTH, Vr::Ds, "256");
        }
        let image = file.decode().expect("default linear VOI");
        assert_eq!(gray(&image, image.original), [0, 127, 255]);
    }
}

#[test]
fn uses_scanned_pitch_before_integer_aspect_ratio() {
    let mut file = Fixture::new();
    file.text(PIXEL_ASPECT_RATIO, Vr::Is, "3\\2");
    assert_eq!(file.decode().expect("ratio").row_aspect, 1.5);

    let mut file = Fixture::new();
    file.text(NOMINAL_SCANNED_PIXEL_SPACING, Vr::Ds, "0.1\\0.2");
    file.text(PIXEL_ASPECT_RATIO, Vr::Is, "3\\2");
    assert_eq!(file.decode().expect("pitch").row_aspect, 0.5);
}

#[test]
fn rejects_unusable_or_unsupported_studies_before_decoding_pixels() {
    for (tag, value, error) in [
        (ROWS, 0, Error::Invalid),
        (COLUMNS, 8193, Error::TooLarge),
        (ROWS, 2, Error::Invalid),
        (SAMPLES_PER_PIXEL, 3, Error::Grayscale),
        (BITS_ALLOCATED, 32, Error::Grayscale),
        (HIGH_BIT, 15, Error::Invalid),
        (BITS_STORED, 0, Error::Invalid),
        (BITS_STORED, 10, Error::Invalid),
        (PIXEL_REPRESENTATION, 2, Error::Invalid),
    ] {
        let mut file = Fixture::new();
        file.us(tag, value);
        assert_eq!(file.decode().err(), Some(error));
    }
    for (tag, vr, value, error) in [
        (SOP_INSTANCE_UID, Vr::Ui, "2.25.456", Error::Invalid),
        (
            PRESENTATION_INTENT_TYPE,
            Vr::Cs,
            "FOR PROCESSING",
            Error::Object,
        ),
        (NUMBER_OF_FRAMES, Vr::Is, "2", Error::Frames),
        (NUMBER_OF_FRAMES, Vr::Is, "0", Error::Invalid),
        (PIXEL_ASPECT_RATIO, Vr::Is, "1.5\\1", Error::Invalid),
        (PHOTOMETRIC_INTERPRETATION, Vr::Cs, "RGB", Error::Grayscale),
        (
            PRESENTATION_LUT_SHAPE,
            Vr::Cs,
            "INVERSE",
            Error::Presentation,
        ),
        (VOILUT_SEQUENCE, Vr::Sq, "", Error::Presentation),
        (VOILUT_FUNCTION, Vr::Cs, "SIGMOID", Error::Presentation),
        (MODALITY_LUT_SEQUENCE, Vr::Sq, "", Error::Presentation),
        (PIXEL_SPACING, Vr::Ds, "1\\0", Error::Invalid),
        (WINDOW_WIDTH, Vr::Ds, "1", Error::Invalid),
    ] {
        let mut file = Fixture::new();
        file.text(tag, vr, value);
        assert_eq!(file.decode().err(), Some(error));
    }
    let mut file = Fixture::new();
    file.syntax = TransferSyntax::Jpeg2000Lossless;
    assert_eq!(file.decode().err(), Some(Error::TransferSyntax));
    let mut file = Fixture::new();
    file.class = sop_class::DX_PROCESSING;
    assert_eq!(file.decode().err(), Some(Error::Object));
    let mut file = Fixture::new();
    file.us(PIXEL_PADDING_VALUE, 0);
    file.us(PIXEL_PADDING_RANGE_LIMIT, 255);
    assert_eq!(file.decode().err(), Some(Error::AllPadding));
    for width in ["0", "NaN", "inf", "1e99", "1\\2"] {
        let mut file = Fixture::new();
        file.text(WINDOW_CENTER, Vr::Ds, "2");
        file.text(WINDOW_WIDTH, Vr::Ds, width);
        assert_eq!(file.decode().err(), Some(Error::Invalid));
    }
}

#[test]
fn rejects_truncation_huge_declared_lengths_and_duplicate_pixels() {
    let mut bytes = Fixture::new().encode();
    for end in 0..bytes.len() {
        assert!(dicom::decode(&bytes[..end], &ACTIVE).is_err());
    }
    let start = bytes.len() - 8;
    let mut bad = bytes.clone();
    bad[start..start + 4].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
    assert_eq!(dicom::decode(&bad, &ACTIVE).err(), Some(Error::Invalid));
    bad[start..start + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        dicom::decode(&bad, &ACTIVE).err(),
        Some(Error::TransferSyntax)
    );
    bytes.extend_from_within(start - 8..);
    assert_eq!(dicom::decode(&bytes, &ACTIVE).err(), Some(Error::Invalid));
}

#[test]
fn undefined_length_icon_uses_balanced_delimiters_and_bounded_nesting() {
    let mut start = vec![];
    for tag in [ICON_IMAGE_SEQUENCE, ITEM] {
        element(&mut start, tag != ITEM, tag, Vr::Sq, &[]);
        let length = start.len() - 4;
        start[length..].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    let mut end = vec![];
    for tag in [ITEM_DELIMITATION_ITEM, SEQUENCE_DELIMITATION_ITEM] {
        element(&mut end, false, tag, Vr::Un, &[]);
    }
    let decode = |depth, end: &[u8]| {
        let mut bytes = Fixture::new().encode();
        let pixels = bytes.split_off(bytes.len() - 16);
        bytes.extend(start.repeat(depth));
        element(&mut bytes, true, PIXEL_DATA, Vr::Ob, &[99, 99]);
        bytes.extend(end.repeat(depth));
        bytes.extend(pixels);
        dicom::decode(&bytes, &ACTIVE)
    };
    assert_eq!(decode(2, &end).expect("CR").samples, [0, 127, 255]);
    assert_eq!(decode(1, &end[8..]).err(), Some(Error::Invalid));
    assert_eq!(decode(17, &end).err(), Some(Error::TooLarge));
}

#[test]
fn rendered_exports_preserve_their_range_and_reject_color() {
    let mut png = Vec::new();
    let pixels = [256u16, 1024, 4095].map(u16::to_ne_bytes).concat();
    PngEncoder::new(&mut png)
        .write_image(&pixels, 3, 1, ExtendedColorType::L16)
        .expect("PNG");
    let image = raster::decode(&png, &ACTIVE).expect("image");
    assert_eq!(image.samples, [256, 1024, 4095]);
    assert_eq!(gray(&image, image.original), [1, 4, 16]);
    assert_eq!(image.full_range, WindowLevel::range(256., 4095.));
    let mut jpeg = Vec::new();
    JpegEncoder::new(&mut jpeg)
        .encode(&[80; 64], 8, 8, ExtendedColorType::L8)
        .expect("JPEG");
    let image = raster::decode(&jpeg, &ACTIVE).expect("image");
    assert_eq!(gray(&image, image.original), [80; 64]);
    assert_eq!(
        raster::decode(&jpeg[..jpeg.len() - 2], &ACTIVE).err(),
        Some(Error::Invalid)
    );
    let mut rgb = Vec::new();
    PngEncoder::new(&mut rgb)
        .write_image(&[20, 30, 40], 1, 1, ExtendedColorType::Rgb8)
        .expect("color");
    assert_eq!(raster::decode(&rgb, &ACTIVE).err(), Some(Error::Grayscale));
}

#[test]
fn rejects_raster_exports_that_require_an_exif_flip() {
    // A little-endian TIFF header with a single horizontal mirror request.
    let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x02\0\0\0\0\0\0\0";
    let mut png = Vec::new();
    let mut writer = PngEncoder::new(&mut png);
    writer
        .set_exif_metadata(exif.to_vec())
        .expect("orientation");
    writer
        .write_image(&[0, 255], 2, 1, ExtendedColorType::L8)
        .expect("PNG");
    let mut jpeg = Vec::new();
    let mut writer = JpegEncoder::new(&mut jpeg);
    writer
        .set_exif_metadata(exif.to_vec())
        .expect("orientation");
    writer
        .encode(&[0, 255], 2, 1, ExtendedColorType::L8)
        .expect("JPEG");
    for bytes in [&png, &jpeg] {
        assert_eq!(
            raster::decode(bytes, &ACTIVE).err(),
            Some(Error::Presentation)
        );
    }
}

#[test]
fn rejects_jpeg_with_a_premature_end_of_image_marker() {
    let mut bytes = Vec::new();
    let gradient: Vec<_> = (0..4096).map(|n| (n % 256) as u8).collect();
    JpegEncoder::new(&mut bytes)
        .encode(&gradient, 64, 64, ExtendedColorType::L8)
        .expect("JPEG");
    let scan = bytes
        .windows(2)
        .position(|p| p == [0xff, 0xda])
        .expect("scan");
    bytes.truncate(scan + 16);
    bytes.extend([0xff, 0xd9]);
    assert_eq!(raster::decode(&bytes, &ACTIVE).err(), Some(Error::Invalid));
}

#[test]
fn limits_and_cancellation_apply_at_input_and_display_boundaries() {
    let local = NamedTempFile::new().expect("scratch");
    local.as_file().set_len(MAX_FILE + 1).expect("sparse file");
    assert_eq!(open(local.path(), &ACTIVE).err(), Some(Error::TooLarge));
    assert_eq!(Dimensions::new(4097, 4096).err(), Some(Error::TooLarge));
    let cancel = AtomicBool::new(true);
    assert_eq!(open(local.path(), &cancel).err(), Some(Error::Cancelled));
    let image = Fixture::new().decode().expect("CR");
    assert_eq!(
        image.render(image.original, &cancel).err(),
        Some(Error::Cancelled)
    );
}

#[test]
fn absent_cr_voi_preserves_the_modality_range_until_full_range_is_requested() {
    let mut file = Fixture::new();
    file.fields
        .insert(PIXEL_DATA, (Vr::Ob, vec![64, 128, 192, 0]));
    let image = file.decode().expect("no preset");
    assert_eq!(gray(&image, image.original), [64, 128, 192]);
    assert_eq!(
        gray(
            &image,
            Display {
                window: image.full_range,
                inverted: false
            }
        ),
        [0, 128, 255]
    );
}

#[test]
fn presentation_dx_requires_a_usable_voi() {
    let mut file = Fixture::new();
    file.class = sop_class::DX_PRESENTATION;
    file.text(MODALITY, Vr::Cs, "DX");
    file.text(PRESENTATION_INTENT_TYPE, Vr::Cs, "FOR PRESENTATION");
    assert_eq!(file.decode().err(), Some(Error::Presentation));
}

#[test]
fn unavailable_spacing_falls_back_but_invalid_padding_is_not_ignored() {
    for spacing in ["", "0\\1"] {
        // A single row may have zero vertical pitch (PS3.3 10.7.1.3).
        let mut file = Fixture::new();
        file.text(PIXEL_SPACING, Vr::Ds, spacing);
        file.text(IMAGER_PIXEL_SPACING, Vr::Ds, "2\\1");
        let image = file.decode().expect("fallback");
        assert_eq!(image.row_aspect, 2.);
    }
    for tag in [PIXEL_PADDING_VALUE, PIXEL_PADDING_RANGE_LIMIT] {
        let mut file = Fixture::new();
        file.text(tag, Vr::Us, "");
        assert_eq!(file.decode().err(), Some(Error::Invalid));
    }
}

#[test]
fn unusable_rescale_cannot_silently_collapse_distinct_stored_values() {
    let mut file = Fixture::new();
    file.text(RESCALE_INTERCEPT, Vr::Ds, "1000000000");
    file.text(RESCALE_SLOPE, Vr::Ds, "1e-100");
    assert_eq!(file.decode().err(), Some(Error::Invalid));
}

#[test]
fn png_requires_a_complete_verified_datastream() {
    let mut bytes = vec![];
    PngEncoder::new(&mut bytes)
        .write_image(&[0, 127, 255], 3, 1, ExtendedColorType::L8)
        .expect("PNG");
    for end in bytes.len() - 12..bytes.len() {
        assert_eq!(
            raster::decode(&bytes[..end], &ACTIVE).err(),
            Some(Error::Invalid),
            "truncated by {} bytes",
            bytes.len() - end
        );
    }
    *bytes.last_mut().expect("checksum") ^= 1;
    assert_eq!(raster::decode(&bytes, &ACTIVE).err(), Some(Error::Invalid));
}

#[test]
fn png_pixel_density_preserves_aspect_and_packed_grayscale() {
    let mut bytes = vec![];
    {
        let mut encoder = png::Encoder::new(&mut bytes, 4, 1);
        encoder.set_depth(png::BitDepth::Two);
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: 150,
            yppu: 100,
            unit: png::Unit::Meter,
        }));
        encoder
            .write_header()
            .expect("header")
            .write_image_data(&[0b00_01_10_11])
            .expect("pixels");
    }
    let image = raster::decode(&bytes, &ACTIVE).expect("PNG");
    assert_eq!(image.samples, [0, 85, 170, 255]);
    assert_eq!(image.row_aspect, 1.5);
}

#[test]
fn jpeg_jfif_density_preserves_pixel_aspect() {
    use image::codecs::jpeg::{PixelDensity, PixelDensityUnit};
    let mut bytes = vec![];
    let mut encoder = JpegEncoder::new(&mut bytes);
    encoder.set_pixel_density(PixelDensity {
        density: (1, 2),
        unit: PixelDensityUnit::PixelAspectRatio,
    });
    encoder
        .encode(&[80; 64], 8, 8, ExtendedColorType::L8)
        .expect("JPEG");
    let image = raster::decode(&bytes, &ACTIVE).expect("JPEG");
    assert_eq!(image.row_aspect, 0.5);
}

#[test]
fn a_horizontal_adjustment_preserves_an_off_center_preset() {
    let mut file = Fixture::new();
    file.text(WINDOW_CENTER, Vr::Ds, "-5000");
    file.text(WINDOW_WIDTH, Vr::Ds, "1");
    let image = file.decode().expect("CR");
    let original = image.original.window;
    let adjusted = image.adjust_window(original, 0.1, 0.);
    assert!(adjusted.width() > original.width());
    assert_eq!(adjusted.center(), original.center());
}

#[test]
fn histogram_positions_and_window_highlight_share_modality_coordinates() {
    let mut file = Fixture::new();
    file.text(RESCALE_SLOPE, Vr::Ds, "0.5");
    file.text(RESCALE_INTERCEPT, Vr::Ds, "0.25");
    file.text(WINDOW_CENTER, Vr::Ds, "0.75");
    file.text(WINDOW_WIDTH, Vr::Ds, "1");
    file.fields.insert(PIXEL_DATA, (Vr::Ob, vec![0, 1, 2, 0]));
    let image = file.decode().expect("fractional window");
    assert_eq!(image.histogram_window(image.full_range), (0., 1.));
    assert_eq!(image.histogram_window(image.original.window), (0., 0.));
    let exact = WindowLevel::new(0.75, 0.5, Curve::LinearExact).expect("window");
    assert_eq!(image.histogram_window(exact), (0.25, 0.75));
    assert_eq!(image.histogram[BINS / 2], 1.);
    assert_eq!(gray(&image, image.original), [0, 255, 255]);
}

#[test]
fn rejects_concatenated_rasters_and_animated_png() {
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&[64, 128], 2, 1, ExtendedColorType::L8)
        .expect("PNG");
    let mut jpeg = Vec::new();
    JpegEncoder::new(&mut jpeg)
        .encode(&[64, 128], 2, 1, ExtendedColorType::L8)
        .expect("JPEG");
    for bytes in [png, jpeg] {
        assert!(raster::decode(&bytes.repeat(2), &ACTIVE).is_err());
    }
    let mut apng = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut apng, 2, 1);
        encoder.set_animated(2, 0).expect("animation");
        let mut writer = encoder.write_header().expect("header");
        writer.write_image_data(&[0, 12]).expect("first");
        writer.write_image_data(&[200, 224]).expect("second");
    }
    assert_eq!(raster::decode(&apng, &ACTIVE).err(), Some(Error::Frames));
}

#[test]
fn narrow_display_adjustments_use_the_active_window() {
    let mut file = Fixture::new();
    file.us(BITS_ALLOCATED, 16);
    file.us(BITS_STORED, 16);
    file.us(HIGH_BIT, 15);
    file.fields
        .insert(PIXEL_DATA, (Vr::Ow, vec![0, 0, 127, 0, 255, 0]));
    let image = file.decode().expect("CR");
    let window = image.full_range;
    let adjusted = image.adjust_window(window, -0.01, 0.01);
    assert!((adjusted.width() - window.width() * 0.99).abs() < 1e-9);
    assert!((adjusted.center() - (window.center() + window.width() * 0.01)).abs() < 1e-9);
}

use std::io::Write;

use super::*;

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

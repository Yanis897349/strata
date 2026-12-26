use super::*;
use crate::imaging;
use png::{BitDepth, ColorType, Encoder};
use std::{
    fs::{self, File},
    path::Path,
};

static ACTIVE: AtomicBool = AtomicBool::new(false);

fn generated(width: u32, height: u32, depth: BitDepth, bytes: &[u8]) -> Radiograph {
    let mut file = Vec::new();
    let mut encoder = Encoder::new(&mut file, width, height);
    encoder.set_color(ColorType::Grayscale);
    encoder.set_depth(depth);
    encoder
        .write_header()
        .expect("header")
        .write_image_data(bytes)
        .expect("data");
    imaging::decode(&file, &ACTIVE).expect("generated frame")
}

#[test]
fn uses_original_codes_and_rounds_odd_edge_boxes_half_up() {
    let mut pixels = vec![0; 513 * 513];
    pixels[..256 * 513].fill(255);
    for i in [511 * 513 + 511, 512 * 513 + 511] {
        pixels[i] = 1;
    }
    let source = generated(513, 513, BitDepth::Eight, &pixels);
    let Input(reduced) = prepare(&source, &ACTIVE).expect("valid input");
    let side = CONTRACT.side;
    assert_eq!(reduced.len(), side * side);
    assert_eq!(reduced[0], 1.);
    assert_eq!(reduced[256 * side], 0.);
    assert_eq!(reduced[side * side - 1], 1. / 255.);
    assert_eq!(
        prepare(&source, &AtomicBool::new(true)).err(),
        Some(Error::Cancelled)
    );
}

#[test]
fn rejects_display_only_formats_dimensions_and_low_contrast_before_loading() {
    let packed = generated(512, 512, BitDepth::One, &vec![0xf0; 512 * 64]);
    assert_eq!(packed.bits(), 8);
    assert_eq!(assess(&packed, &ACTIVE), Err(Error::Unsupported));
    assert_eq!(view::screen(&packed, &ACTIVE), Err(Error::Unsupported));
    let small = generated(511, 512, BitDepth::Eight, &vec![0; 511 * 512]);
    assert!(!supports(&small));
    let wide = generated(683, 512, BitDepth::Eight, &vec![0; 683 * 512]);
    assert!(!supports(&wide));
    let flat = generated(512, 512, BitDepth::Eight, &vec![125; 512 * 512]);
    assert_eq!(assess(&flat, &ACTIVE), Err(Error::LowContrast));
    assert_eq!(view::screen(&flat, &ACTIVE), Err(Error::LowContrast));
    assert_eq!(
        view::screen(&flat, &AtomicBool::new(true)),
        Err(Error::Cancelled)
    );
    let deep = generated(512, 512, BitDepth::Sixteen, &vec![0; 512 * 512 * 2]);
    assert!(!supports(&deep));
    assert!(!supports(
        &Radiograph::test_pattern(&ACTIVE).expect("test pattern")
    ));
}

#[test]
fn contrast_gate_uses_the_reduced_field_and_includes_eight_gray_levels() {
    // Opposite stripes cancel inside each two-row box even though the
    // stored samples span the full range.
    let mut pixels = vec![0; 768 * 1024];
    for pair in pixels.as_chunks_mut::<{ 768 * 2 }>().0 {
        pair[..768].fill(255);
    }
    let image = generated(768, 1024, BitDepth::Eight, &pixels);
    assert_eq!(prepare(&image, &ACTIVE).err(), Some(Error::LowContrast));

    pixels[..768 * 512].fill(120);
    pixels[768 * 512..].fill(136);
    let image = generated(768, 1024, BitDepth::Eight, &pixels);
    assert!(prepare(&image, &ACTIVE).is_ok());
}

#[test]
fn png_density_is_checked_before_rounding_for_display() {
    let mut file = Vec::new();
    let mut encoder = Encoder::new(&mut file, 512, 512);
    encoder.set_color(ColorType::Grayscale);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_pixel_dims(Some(png::PixelDimensions {
        xppu: 100_000_001,
        yppu: 100_000_000,
        unit: png::Unit::Unspecified,
    }));
    encoder
        .write_header()
        .expect("header")
        .write_image_data(&vec![0; 512 * 512])
        .expect("pixels");
    let image = imaging::decode(&file, &ACTIVE).expect("valid for display");
    assert_eq!(prepare(&image, &ACTIVE).err(), Some(Error::Unsupported));
}

#[test]
fn loading_requires_a_regular_bounded_file_matching_the_reviewed_digest() {
    let dir = tempfile::tempdir().expect("test folder");
    for export in [&CONTRACT.export, &view::CONTRACT.export] {
        let path = dir.path().join(&export.filename);
        let error = |file: &Path| export.read(file, &ACTIVE).err();
        assert_eq!(error(Path::new("relative.onnx")), Some(Error::Incompatible));
        assert_eq!(error(&path), Some(Error::Missing));
        assert_eq!(error(dir.path()), Some(Error::Incompatible));
        fs::write(&path, b"unknown model").expect("fixture");
        assert_eq!(error(&path), Some(Error::Incompatible));
        assert_eq!(
            export.read(&path, &AtomicBool::new(true)).err(),
            Some(Error::Cancelled)
        );
        File::create(&path)
            .expect("sparse")
            .set_len(export.max_model_bytes + 1)
            .expect("length");
        assert_eq!(error(&path), Some(Error::Incompatible));
    }
}

#[test]
fn a_matching_file_can_be_read_only_as_a_regular_export() {
    let pin = r#"{
        "filename":"fixture.onnx","max_model_bytes":3,
        "sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    }"#;
    let export: Export = serde_json::from_str(pin).expect("valid digest");
    for invalid in ["", "ZZ", "BA", "é"] {
        assert!(serde_json::from_str::<Export>(&pin.replacen("ba", invalid, 1)).is_err());
    }
    let dir = tempfile::tempdir().expect("test folder");
    let file = dir.path().join(&export.filename);
    fs::write(&file, b"abc").expect("test file");
    assert_eq!(export.read(&file, &ACTIVE).expect("reviewed bytes"), b"abc");
    #[cfg(unix)]
    {
        let link = dir.path().join("alias");
        std::os::unix::fs::symlink(&file, &link).expect("symlink");
        assert_eq!(export.read(&link, &ACTIVE).err(), Some(Error::Incompatible));
    }
}

#[test]
fn each_measurement_can_abstain_and_cutoffs_are_inclusive() {
    #[derive(Deserialize)]
    struct Fixture {
        decisions: Vec<Case>,
    }
    #[derive(Deserialize)]
    struct Case {
        measurements: [f32; 6],
        expected: [i8; 2],
    }
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../training/quality-v1-cases.json"))
            .expect("generated decisions");
    assert!(!fixture.decisions.is_empty());
    for case in fixture.decisions {
        let result = Output::new(case.measurements)
            .expect("valid output")
            .assessment();
        let decisions =
            [result.inspiration, result.rotation].map(|m| m.map_or(-1, |m| i8::from(m.flagged())));
        assert_eq!(decisions, case.expected);
    }
}

#[test]
fn invalid_graph_values_fail_the_whole_check() {
    for i in 0..6 {
        for invalid in [f32::NAN, f32::NEG_INFINITY, 1.01] {
            let mut values = [0.25; 6];
            values[i] = invalid;
            assert_eq!(Output::new(values).err(), Some(Error::Failed));
        }
    }
}

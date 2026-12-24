use super::*;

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
fn limits_and_cancellation_apply_at_input_and_display_boundaries() {
    let local = NamedTempFile::new().expect("scratch");
    local
        .as_file()
        .set_len(IMAGE_RULES.max_bytes + 1)
        .expect("sparse file");
    assert_eq!(open(local.path(), &ACTIVE).err(), Some(Error::TooLarge));
    assert!(Dimensions::new(8192, 2048).is_ok());
    assert_eq!(Dimensions::new(8193, 1).err(), Some(Error::TooLarge));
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

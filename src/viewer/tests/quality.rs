use super::*;

fn flat_png() -> tempfile::NamedTempFile {
    let file = tempfile::NamedTempFile::new().expect("temporary file");
    image::GrayImage::from_pixel(512, 512, image::Luma([128]))
        .save_with_format(file.path(), image::ImageFormat::Png)
        .expect("generated image");
    file
}

#[cfg(debug_assertions)]
#[gpui::test]
fn closing_quality_keeps_its_contents_during_the_slide(cx: &mut TestAppContext) {
    let (mut window, _) = launch(cx);
    window.simulate_resize(size(px(400.), px(300.)));
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("m q");
    window.dispatch_action(Command::QualityDetails);
    window.simulate_keystrokes("m");
    assert!(window.debug_bounds("quality-details").is_some());
    window.simulate_keystrokes("escape");
    advance_frame(&mut window, cx, 50);
    assert!(window.debug_bounds("inspector").is_some());
    assert!(window.debug_bounds("quality-details").is_some());
    assert!(window.debug_bounds("Width").is_none());
    assert!(
        window
            .debug_bounds(Command::ConfirmQuality.label())
            .is_none()
    );
    window.simulate_keystrokes("m");
    assert!(window.debug_bounds("inspector").is_none());
}

#[cfg(debug_assertions)]
#[gpui::test]
fn quality_requires_confirmation_and_stays_accessible_at_minimum_size(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    window.simulate_resize(size(px(400.), px(300.)));
    use_client_decorations(&mut window, cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("m q");
    let status = tree(&mut window);
    assert!(status.contains(Command::ConfirmQuality.label()) && !status.contains("Full range"));
    assert!(status.contains("original orientation") && status.contains("Research only"));
    assert!(status.contains("can’t verify the anatomy or view"));
    assert!(status.contains("W 256") && status.contains("L 128"));
    assert!(viewer.read_with(cx, |v, _| !v.analysis.busy()));
    assert!(window.debug_bounds("quality-details").is_none());
    let panel = window.debug_bounds("inspector").expect("quality panel");
    let summary = window
        .debug_bounds("quality-panel")
        .expect("quality summary");
    assert!(
        summary.top() >= panel.top() && summary.bottom() <= panel.bottom(),
        "{panel:?} {summary:?}"
    );
    let button = window
        .debug_bounds(Command::ConfirmQuality.label())
        .expect("confirmation");
    assert!(
        button.top() >= panel.top() && button.bottom() <= panel.bottom(),
        "{panel:?} {button:?}"
    );
    let footer = window
        .debug_bounds(Command::Quality.label())
        .expect("quality");
    assert!(footer.left() >= px(0.) && footer.right() <= px(400.));
    let info = window
        .debug_bounds(Command::QualityDetails.label())
        .expect("quality details");
    window.simulate_click(info.center(), Modifiers::default());
    assert!(window.debug_bounds("quality-details").is_some());
    assert_eq!(
        window.debug_bounds(Command::QualityDetails.label()),
        Some(info)
    );
    assert!(viewer.read_with(cx, |v, _| !v.analysis.busy()));
    window.simulate_keystrokes("pagedown pagedown shift-tab shift-tab shift-tab");
    assert_eq!(
        window.debug_bounds(Command::ConfirmQuality.label()),
        Some(button)
    );
    press_enter(&mut window);
    let status = tree(&mut window);
    assert!(status.contains("Inconclusive") && !status.contains("Below cutoff"));
    window.simulate_keystrokes("? escape");
    assert!(tree(&mut window).contains("Image quality"));
    window.simulate_keystrokes("escape");
    assert!(!tree(&mut window).contains("Image quality"));
    assert_eq!(
        viewer.read_with(cx, |v, _| ready(v).viewport.get().bounds.size.width),
        px(400.)
    );
    window.simulate_keystrokes("q");
    assert!(window.debug_bounds("quality-details").is_none());
    window.simulate_keystrokes("d");
    assert!(tree(&mut window).contains("Full range"));
    assert!(cx.opened_url().is_none());
}

#[gpui::test]
fn cancelled_analysis_cannot_reach_a_replacement_or_consume_its_confirmation(
    cx: &mut TestAppContext,
) {
    use assessment::State;
    use strata_core::quality::{Assessment, Error, Measurement};

    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("m q");
    // Hold the first result at the worker/UI boundary while replacing the image.
    let (old, token) = viewer.update(cx, |v, cx| {
        let token = v.analysis.start();
        v.quality_action(Command::ConfirmQuality, cx);
        assert_eq!(ready(v).quality, State::Pending);
        (ready(v).frame.source.clone(), token)
    });
    assert!(tree(&mut window).contains("Cancel check"));
    drop_files(&mut window, vec![file.path().into()]);
    assert!(token.load(Ordering::Relaxed));
    window.simulate_keystrokes("q");
    viewer.update(cx, |v, cx| {
        // A retry from the previous image cannot confirm the replacement.
        v.quality_action(Command::RetryQuality, cx);
        assert_eq!(ready(v).quality, State::Unconfirmed);
        v.quality_action(Command::ConfirmQuality, cx);
        assert!(Arc::ptr_eq(
            v.analysis.token.as_ref().expect("original worker"),
            &token
        ));
        v.finish_analysis(
            &old,
            Ok(Assessment {
                inspiration: Some(Measurement::new(0.5, 0.2).expect("valid measurement")),
                rotation: Some(Measurement::new(0.5, 0.2).expect("valid measurement")),
            }),
            cx,
        );
        assert_eq!(ready(v).quality, State::Pending);
        assert!(!Arc::ptr_eq(
            v.analysis.token.as_ref().expect("next worker"),
            &token
        ));
    });
    let status = tree(&mut window);
    assert!(!status.contains("Flagged"));
    viewer.update(cx, |v, cx| {
        v.quality_action(Command::RetryQuality, cx);
        assert_eq!(ready(v).quality, State::Finished(Err(Error::LowContrast)));
        assert!(!v.analysis.busy());
    });
}

#[gpui::test]
fn closing_quality_cancels_even_if_the_same_image_is_reconfirmed(cx: &mut TestAppContext) {
    use assessment::State;
    use strata_core::quality::Error;

    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("m q");
    window.update(|win, cx| {
        viewer.update(cx, |v, cx| {
            let source = ready(v).frame.source.clone();
            let first = v.analysis.start();
            v.quality_action(Command::ConfirmQuality, cx);
            v.command(&Command::Inspector, win, cx);
            assert!(first.load(Ordering::Relaxed));
            assert_eq!(ready(v).quality, State::Finished(Err(Error::Cancelled)));
            v.quality_action(Command::RetryQuality, cx);
            assert!(ready(v).quality_panel.is_none());
            assert_eq!(ready(v).quality, State::Finished(Err(Error::Cancelled)));

            v.command(&Command::Quality, win, cx);
            v.quality_action(Command::RetryQuality, cx);
            v.finish_analysis(&source, Err(Error::Failed), cx);
            assert_eq!(ready(v).quality, State::Pending);
            assert!(v.analysis.busy());
        })
    });
    let status = tree(&mut window);
    assert!(status.contains("Inconclusive") && !status.contains("Quality check failed"));
}

#[cfg(debug_assertions)]
#[gpui::test]
fn quality_readings_are_available_by_hover_and_keyboard(cx: &mut TestAppContext) {
    use strata_core::quality::{Assessment, Measurement};

    let (mut window, viewer) = launch(cx);
    // The full toolbar and client decorations leave the least vertical space.
    window.simulate_resize(size(px(560.), px(300.)));
    use_client_decorations(&mut window, cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("m q");
    let source = viewer.update(cx, |v, cx| {
        v.analysis.start();
        v.quality_action(Command::ConfirmQuality, cx);
        ready(v).frame.source.clone()
    });
    window.run_until_parked();
    let show_tip = |window: &mut VisualTestContext, cx: &TestAppContext, name| {
        let target = window.debug_bounds(name).expect("tooltip target");
        window.simulate_mouse_move(target.center(), None, Modifiers::default());
        advance_frame(window, cx, 500); // GPUI's tooltip delay.
        let tip = window.debug_bounds("tooltip").expect("tooltip");
        assert!(tip.left() >= px(0.) && tip.right() <= px(560.));
        assert!(tip.top() >= px(0.) && tip.bottom() <= px(300.));
        assert!(
            !tip.intersects(&target),
            "tooltip {tip:?} covers its target {target:?}"
        );
        tip
    };
    // Focus the info button before the check finishes and the cancel action disappears.
    window.simulate_keystrokes("shift-tab shift-tab shift-tab shift-tab shift-tab");
    show_tip(&mut window, cx, Command::QualityDetails.label());
    viewer.update(cx, |v, cx| {
        v.finish_analysis(
            &source,
            Ok(Assessment {
                inspiration: None,
                rotation: Some(Measurement::new(0.16, 0.2).expect("valid measurement")),
            }),
            cx,
        );
    });
    let status = tree(&mut window);
    // A stationary pointer must not leave the pending hint over the result.
    assert!(window.debug_bounds("tooltip").is_none());
    assert!(status.contains("Index 0.160") && status.contains("Cutoff 0.200"));
    assert!(status.contains("Inconclusive") && status.contains("Below cutoff"));
    assert!(window.debug_bounds("quality-details").is_none());
    let panel = window.debug_bounds("inspector").expect("panel");
    let summary = window.debug_bounds("quality-panel").expect("summary");
    assert!(summary.bottom() <= panel.bottom());
    let rotation = window.debug_bounds("Rotation").expect("rotation row");
    let inspiration_tip = show_tip(&mut window, cx, "Low inspiration");
    assert!(!inspiration_tip.intersects(&rotation));
    show_tip(&mut window, cx, "Rotation");

    press_enter(&mut window);
    let status = tree(&mut window);
    assert!(window.debug_bounds("quality-details").is_some());
    assert!(window.debug_bounds("tooltip").is_none());
    assert!(status.contains("No reliable estimate") && status.contains("Index 0.160"));
    assert_eq!(status.matches("Cutoff 0.200").count(), 1);
    press_enter(&mut window);
    assert!(window.debug_bounds("quality-details").is_none());
    assert_eq!(window.debug_bounds("Rotation"), Some(rotation));
}

#[gpui::test]
fn quality_errors_and_cancellation_are_distinct_from_completed_checks(cx: &mut TestAppContext) {
    use strata_core::quality::{Assessment, Error, Measurement};

    let (mut window, viewer) = launch(cx);
    let small = png();
    drop_files(&mut window, vec![small.path().into()]);
    window.simulate_keystrokes("m q");
    let status = tree(&mut window);
    assert!(
        status.contains("Unsupported image") && !status.contains(Command::ConfirmQuality.label())
    );
    viewer.update(cx, |v, cx| {
        v.quality_action(Command::ConfirmQuality, cx);
        assert_eq!(
            ready(v).quality,
            assessment::State::Finished(Err(Error::Unsupported))
        );
        assert!(!v.analysis.busy());
    });
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("q");
    let source = viewer.read_with(cx, |v, _| ready(v).frame.source.clone());
    let mut command = Command::ConfirmQuality;
    for (error, expected) in [
        (Error::Missing, "Model unavailable"),
        (Error::Incompatible, "Model rejected"),
        (Error::Failed, "Quality check failed"),
        (Error::Cancelled, "Check cancelled"),
    ] {
        window.update(|win, cx| {
            viewer.update(cx, |v, cx| {
                v.analysis.start();
                v.quality_action(command, cx);
                if error == Error::Cancelled {
                    v.command(&Command::CancelQuality, win, cx);
                    v.finish_analysis(&source, Err(Error::Failed), cx);
                } else {
                    v.finish_analysis(&source, Err(error), cx);
                }
            })
        });
        let status = tree(&mut window);
        assert!(status.contains(expected) && status.contains(Command::RetryQuality.label()));
        assert!(!status.contains("Below cutoff") && !status.contains("Flagged"));
        command = Command::RetryQuality;
    }
    // A successful retry uses full precision even if both readings round to the cutoff.
    viewer.update(cx, |v, cx| {
        v.analysis.start();
        v.quality_action(Command::RetryQuality, cx);
        v.finish_analysis(
            &source,
            Ok(Assessment {
                inspiration: Some(Measurement::new(0.1999, 0.2).expect("valid measurement")),
                rotation: Some(Measurement::new(0.2, 0.2).expect("valid measurement")),
            }),
            cx,
        );
    });
    window.simulate_keystrokes("i p q q");
    let status = tree(&mut window);
    assert!(status.contains("Below cutoff") && status.contains("Flagged"));
    assert_eq!(status.matches("Index near cutoff of 0.200").count(), 2);
    assert!(!status.contains(Command::RetryQuality.label()));
    viewer.read_with(cx, |v, _| {
        assert!(ready(v).frame.display.inverted && ready(v).tool == Tool::Pan);
        assert!(Arc::ptr_eq(&source, &ready(v).frame.source));
    });
    window.simulate_keystrokes("escape escape");
    assert!(tree(&mut window).contains(crate::DESCRIPTION));
}

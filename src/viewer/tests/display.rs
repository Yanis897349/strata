use super::*;
use crate::viewer::interaction::WINDOW_STEP;

#[gpui::test]
fn gestures_and_keys_change_only_the_intended_display_state(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    let (original, view, first) = viewer.read_with(cx, |v, _| {
        let s = ready(v);
        (s.frame.display, s.viewport.get(), s.frame.texture.id)
    });
    let center = view.bounds.center();
    let end = center + point(px(30.), px(-30.));
    let modifiers = Modifiers::default();
    window.simulate_mouse_down(center, MouseButton::Left, modifiers);
    window.simulate_mouse_move(end, MouseButton::Left, modifiers);
    window.simulate_mouse_up(end, MouseButton::Left, modifiers);
    let (adjusted, second) = viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert!(s.drag.is_none());
        assert_eq!(s.camera, Camera::default());
        assert!(s.frame.display.window.width() > original.window.width());
        assert!(s.frame.display.window.center() > original.window.center());
        (s.frame.display, s.frame.texture.id)
    });
    assert_ne!(first, second);
    assert!(!window.update(|win, _| win.has_image_frame_atlas_entry(first, 0)));

    window.simulate_keystrokes("p");
    window.simulate_event(gpui::PinchEvent {
        position: center,
        delta: 0.25,
        ..Default::default()
    });
    let pinched = viewer.read_with(cx, |v, _| ready(v).camera.zoom.expect("pinch zoom"));
    window.simulate_event(ScrollEvent {
        position: center,
        delta: ScrollDelta::Lines(point(0., 1.)),
        ..Default::default()
    });
    window.simulate_mouse_down(center, MouseButton::Left, modifiers);
    window.simulate_mouse_move(end, MouseButton::Left, modifiers);
    window.simulate_mouse_up(end, MouseButton::Left, modifiers);
    viewer.read_with(cx, |v, _| {
        let s = ready(v);
        let bounds = s.camera.paint_bounds(view);
        assert!(s.camera.zoom.expect("scroll zoom") > pinched);
        assert!(bounds.size.width > Camera::default().paint_bounds(view).size.width);
        assert!((bounds.center().x - end.x).abs() <= px(0.5));
        assert!((bounds.center().y - end.y).abs() <= px(0.5));
        assert_eq!(s.frame.texture.id, second);
    });
    window.simulate_keystrokes("f");
    viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert_eq!(s.frame.display, adjusted);
        assert_eq!(s.camera, Camera::default());
    });
    window.simulate_resize(size(px(400.), px(300.)));
    window.run_until_parked();
    window.simulate_keystrokes("i 1");
    viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert!(s.frame.display.inverted);
        assert_eq!(s.camera.zoom, Some(1.));
        assert_eq!(s.viewport.get().bounds.size.width, px(400.));
    });
    window.simulate_keystrokes("r");
    viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert_eq!(s.frame.display, original);
        assert_eq!(s.camera, Camera::default());
        assert!(s.tool == Tool::WindowLevel);
    });
    window.simulate_keystrokes("escape");
    assert!(tree(&mut window).contains(crate::DESCRIPTION));
}

#[gpui::test]
fn superseded_polarity_never_flashes_during_a_pending_remap(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    window.update(|window, cx| {
        viewer.update(cx, |v, cx| {
            // Hold a remap between the worker completing and the UI receiving it.
            let Screen::Ready(study) = &mut v.screen else {
                panic!("ready")
            };
            let original_id = study.frame.texture.id;
            let source = study.frame.source.clone();
            study.requested.inverted = true;
            let token = v.display.start();
            let obsolete = Job::Adjust(source, study.requested).run(&token);
            v.command(&Command::FullRange, window, cx);
            v.command(&Command::Invert, window, cx);
            v.finish(obsolete, cx);
            assert_eq!(ready(v).frame.texture.id, original_id);
        })
    });
    window.run_until_parked();
    viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert_eq!(s.frame.display, s.requested);
        assert_eq!(s.requested.window, s.frame.source.full_range());
        assert!(!s.frame.display.inverted);
        assert!(!v.display.busy());
    });
}

#[gpui::test]
fn arrow_keys_move_the_active_tool_and_preserve_the_other_tool(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("right up");
    let (adjusted, center) = viewer.read_with(cx, |v, _| {
        let s = ready(v);
        let source = &s.frame.source;
        let wider = source.adjust_window(source.original().window, 0.01, 0.);
        assert_eq!(
            s.frame.display.window,
            source.adjust_window(wider, 0., 0.01)
        );
        assert_eq!(s.camera, Camera::default());
        (s.frame.display, s.viewport.get().bounds.center())
    });
    window.simulate_keystrokes("p 0");
    window.dispatch_action(Command::Adjust(WindowStep::Widen));
    window.dispatch_action(Command::Adjust(WindowStep::Raise));
    let contrast = viewer.read_with(cx, |v, _| {
        assert_eq!(ready(v).frame.display, adjusted);
        ready(v).frame.texture.id
    });
    window.simulate_keystrokes("left down");
    viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert_eq!(s.frame.texture.id, contrast);
        assert_eq!(
            s.camera.paint_bounds(s.viewport.get()).center(),
            center + point(px(-24.), px(24.))
        );
    });
}

#[gpui::test]
fn fractional_zoom_is_distinguishable_from_zero_and_actual_size(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    for (zoom, label) in [
        (0.0025, "0.25%"),
        (0.998, "99.8%"),
        (0.99999, "99.999%"),
        (1.00001, "100.001%"),
    ] {
        viewer.update(cx, |viewer, cx| {
            viewer.update_study(cx, |s| s.camera.zoom = Some(zoom));
        });
        assert!(tree(&mut window).contains(label));
    }
}

#[test]
fn narrow_fractional_windows_show_one_percent_steps() {
    for (width, wider, higher) in [
        (0.1, "0.101", "127.001"),
        (0.01, "0.0101", "127.0001"),
        (0.001, "1.01e-3", "127.00001"),
    ] {
        let step = width * WINDOW_STEP;
        assert_eq!(ui::number(width + step, step), wider);
        assert_eq!(ui::number(127. + step, step), higher);
    }
    assert_eq!(ui::number(-999999.12345, 0.00001), "-999999.12345");
}

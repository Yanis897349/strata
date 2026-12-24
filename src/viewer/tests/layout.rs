use super::*;

#[gpui::test]
fn a_hidden_stepper_cannot_adjust_the_image_after_switching_panels(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("m q");
    window.dispatch_action(Command::Adjust(WindowStep::Widen));
    viewer.read_with(cx, |v, _| {
        let study = ready(v);
        assert!(study.quality_panel.is_some());
        assert_eq!(study.requested, study.frame.source.original());
    });
}

#[gpui::test]
fn a_stale_panel_close_leaves_the_current_gesture_and_notice_alone(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    let center = viewer.read_with(cx, |v, _| ready(v).viewport.get().bounds.center());
    window.simulate_mouse_down(center, MouseButton::Left, Modifiers::default());
    window.dispatch_action(Command::ReduceMotion);
    window.dispatch_action(Command::CloseQuality);
    viewer.read_with(cx, |v, _| {
        assert!(ready(v).drag.is_some());
        assert_eq!(v.notice, Some(Notice::Motion));
    });
}

#[gpui::test]
fn shortcuts_survive_resizing_away_the_focused_inspector(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    // Step back past Quality and Shortcuts to Full range in the inspector.
    window.simulate_keystrokes("shift-tab shift-tab shift-tab");
    press_enter(&mut window);
    viewer.read_with(cx, |v, _| {
        let frame = &ready(v).frame;
        assert_eq!(frame.display.window, frame.source.full_range());
    });
    window.simulate_resize(size(px(500.), px(400.)));
    window.run_until_parked();
    window.simulate_keystrokes("0");
    viewer.read_with(cx, |v, _| {
        let frame = &ready(v).frame;
        assert_eq!(frame.display, frame.source.original());
    });
    window.simulate_keystrokes("escape");
    assert!(tree(&mut window).contains(crate::DESCRIPTION));
}

#[gpui::test]
fn window_controls_are_available_when_the_desktop_does_not_supply_them(cx: &mut TestAppContext) {
    let (mut window, _) = launch(cx);
    window.simulate_resize(size(px(400.), px(300.)));
    assert!(!tree(&mut window).contains("Close window"));
    use_client_decorations(&mut window, cx);
    let client = tree(&mut window);
    assert!(client.contains("Close window") && client.contains("Open image"));
    window.simulate_click(point(px(382.), px(16.)), Modifiers::default());
    window.run_until_parked();
    assert!(cx.read(App::windows).is_empty());
}

#[gpui::test]
fn shortcuts_and_reduced_motion_leave_the_study_untouched(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("p 1 i");
    let before = viewer.read_with(cx, |v, _| {
        let s = ready(v);
        (s.frame.texture.id, s.camera)
    });

    window.simulate_keystrokes("?");
    let guide = tree(&mut window);
    assert!(guide.contains("Close shortcuts") && guide.contains("Reduce motion"));
    assert!(!guide.contains("Grayscale image"));
    window.simulate_keystrokes("m right r i escape");
    assert!(cx.read(App::reduce_motion));
    let restored = tree(&mut window);
    assert!(restored.contains("Grayscale image") && restored.contains("Reduced motion on"));
    viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert_eq!((s.frame.texture.id, s.camera), before);
        assert!(s.tool == Tool::Pan);
    });
    window.simulate_keystrokes("m");
    assert!(!cx.read(App::reduce_motion));
    assert!(tree(&mut window).contains("Reduced motion off"));
}

#[cfg(debug_assertions)]
#[gpui::test]
fn film_sweep_replays_on_hover_without_moving_the_actions(cx: &mut TestAppContext) {
    let (mut window, _) = launch(cx);
    let film = window.debug_bounds("film").expect("opening illustration");
    let open = window.debug_bounds("Open image").expect("primary action");
    // Window setup can be slow. No part of the sweep should precede the first frame.
    advance_frame(&mut window, cx, 500);
    assert!(window.debug_bounds("film-light").is_none());
    advance_frame(&mut window, cx, 800);
    assert!(window.debug_bounds("film-light").is_some());
    assert_eq!(window.debug_bounds("Open image"), Some(open));
    advance_frame(&mut window, cx, 1000);
    assert!(window.debug_bounds("film-light").is_none());
    window.simulate_mouse_move(film.center(), None, Modifiers::default());
    advance_frame(&mut window, cx, 800);
    assert!(window.debug_bounds("film-light").is_some());
    window.simulate_keystrokes("m");
    assert!(window.debug_bounds("film-light").is_none());
    assert_eq!(window.debug_bounds("Open image"), Some(open));
    window.simulate_mouse_move(open.center(), None, Modifiers::default());
    window.simulate_mouse_move(film.center(), None, Modifiers::default());
    advance_frame(&mut window, cx, 800);
    assert!(window.debug_bounds("film-light").is_none());
    assert!(!cx.did_prompt_for_paths());
}

#[cfg(debug_assertions)]
#[gpui::test]
fn compact_controls_fit_and_adjust_each_axis_without_switching_tools(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    window.simulate_resize(size(px(400.), px(300.)));
    use_client_decorations(&mut window, cx);
    window.run_until_parked();
    let film = window.debug_bounds("film").expect("compact illustration");
    assert!(film.top() >= decorations::HEIGHT);
    assert!(film.bottom() <= window.debug_bounds("hint").expect("file hint").top());
    viewer.update(cx, |v, cx| {
        v.select(Screen::Failed(Problem::Image(imaging::Error::TooLarge)), cx)
    });
    window.run_until_parked();
    let hint = window.debug_bounds("hint").expect("recovery hint");
    assert!(
        hint.left() >= px(0.) && hint.right() <= px(400.),
        "{hint:?}"
    );

    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("p m");
    let mut right = px(0.);
    for cmd in [
        Command::Open,
        Command::WindowLevel,
        Command::Pan,
        Command::ZoomOut,
        Command::Fit,
        Command::ZoomIn,
        Command::Actual,
        Command::Invert,
        Command::Reset,
        Command::Inspector,
        Command::CloseImage,
    ] {
        let bounds = window
            .debug_bounds(cmd.label())
            .unwrap_or_else(|| panic!("missing {}", cmd.label()));
        assert!(
            bounds.left() >= right && bounds.right() <= px(400.),
            "{} {bounds:?}",
            cmd.label()
        );
        right = bounds.right();
    }
    let mut click = |command: Command| {
        let bounds = window
            .debug_bounds(command.label())
            .unwrap_or_else(|| panic!("missing {}", command.label()));
        assert!(
            bounds.top() >= decorations::HEIGHT
                && bounds.left() >= px(0.)
                && bounds.bottom() <= px(300.)
                && bounds.right() <= px(400.),
            "{} {bounds:?}",
            command.label()
        );
        window.simulate_click(bounds.center(), Modifiers::default());
    };
    click(Command::Actual);
    click(Command::Inspector);
    click(Command::Adjust(WindowStep::Widen));
    click(Command::Adjust(WindowStep::Lower));
    viewer.read_with(cx, |v, _| {
        let study = ready(v);
        let original = study.frame.source.original().window;
        let adjusted = study.frame.display.window;
        assert!(study.tool == Tool::Pan);
        assert_eq!(study.camera.zoom, Some(1.));
        assert!(adjusted.width() > original.width());
        assert!(adjusted.center() < original.center());
    });
    click(Command::Original);
    viewer.read_with(cx, |v, _| {
        let frame = &ready(v).frame;
        assert_eq!(frame.display, frame.source.original());
    });
    click(Command::Shortcuts);
    click(Command::ReduceMotion);
    assert!(!cx.read(App::reduce_motion));
}

#[cfg(debug_assertions)]
#[gpui::test]
fn keyboard_navigation_can_scroll_details_and_reveal_the_focused_button(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    window.simulate_resize(size(px(400.), px(300.)));
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("m d shift-tab shift-tab shift-tab");
    let panel = window.debug_bounds("inspector").expect("inspector");
    let preset = Command::FullRange.label();
    window.simulate_event(ScrollEvent {
        position: panel.center(),
        delta: ScrollDelta::Pixels(point(px(0.), px(-450.))),
        ..Default::default()
    });
    window.run_until_parked();
    let visible = |window: &mut VisualTestContext| {
        let bounds = window.debug_bounds(preset).expect("Full range");
        bounds.top() >= panel.top() && bounds.bottom() <= panel.bottom()
    };
    assert!(!visible(&mut window));
    press_enter(&mut window);
    viewer.read_with(cx, |v, _| {
        let frame = &ready(v).frame;
        assert_eq!(frame.display, frame.source.original());
    });
    window.simulate_keystrokes("pageup pageup");
    assert!(visible(&mut window));
    window.simulate_keystrokes("pagedown pagedown");
    assert!(!visible(&mut window));
    window.simulate_keystrokes("shift-tab shift-tab shift-tab");
    assert!(visible(&mut window));
}

#[gpui::test]
fn inspector_motion_can_be_interrupted_without_remapping_pixels(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    let width = || viewer.read_with(cx, |v, _| ready(v).viewport.get().bounds.size.width);
    let initial = width();
    let texture = viewer.read_with(cx, |v, _| ready(v).frame.texture.id);
    window.simulate_keystrokes("shift-tab shift-tab shift-tab d");
    advance_frame(&mut window, cx, 50);
    let intermediate = width();
    assert!(!tree(&mut window).contains("Increase width"));
    press_enter(&mut window);
    window.simulate_keystrokes("d");
    advance_frame(&mut window, cx, 50);
    assert!(!tree(&mut window).contains("Increase width"));
    window.simulate_keystrokes("m");
    assert!(tree(&mut window).contains("Increase width"));
    assert_eq!(width(), initial);
    window.simulate_keystrokes("d");
    assert!(
        initial < intermediate && intermediate < width(),
        "{initial:?} {intermediate:?} {:?}",
        width()
    );
    assert_eq!(
        viewer.read_with(cx, |v, _| ready(v).frame.texture.id),
        texture
    );
}

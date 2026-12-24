use super::*;
use gpui::{
    Entity, ExternalPaths, FileDropEvent, Modifiers, ScrollDelta, ScrollEvent, TestAppContext,
    VisualTestContext, size,
};

fn launch(cx: &mut TestAppContext) -> (VisualTestContext, Entity<Viewer>) {
    cx.update(crate::launch);
    cx.run_until_parked();
    let [handle] = cx.read(App::windows).try_into().expect("one window");
    let viewer = handle
        .downcast::<Viewer>()
        .expect("viewer")
        .root(cx)
        .expect("root");
    let mut window = VisualTestContext::from_window(handle, cx);
    window.simulate_accessibility_activation();
    (window, viewer)
}

fn use_client_decorations(window: &mut VisualTestContext, cx: &mut TestAppContext) {
    let handle = window.update(|win, _| win.window_handle());
    cx.simulate_window_decorations_change(
        handle,
        gpui::Decorations::Client {
            tiling: gpui::Tiling::default(),
        },
    );
}

fn tree(window: &mut VisualTestContext) -> String {
    window.run_until_parked();
    window
        .update(|win, _| win.debug_a11y_tree_json())
        .expect("accessibility")
}

fn drop_files(window: &mut VisualTestContext, files: Vec<PathBuf>) {
    let position = point(px(160.), px(150.));
    window.simulate_event(FileDropEvent::Entered {
        position,
        paths: ExternalPaths(files.into()),
    });
    window.simulate_event(FileDropEvent::Submit { position });
    window.simulate_event(FileDropEvent::Ended);
}

fn ready(viewer: &Viewer) -> &Study {
    let Screen::Ready(study) = &viewer.screen else {
        panic!("expected a displayed image")
    };
    study
}

fn png() -> tempfile::NamedTempFile {
    let file = tempfile::Builder::new()
        .prefix("private-marker")
        .tempfile()
        .expect("temporary file");
    image::GrayImage::from_fn(96, 48, |x, y| image::Luma([(x + y) as u8]))
        .save_with_format(file.path(), image::ImageFormat::Png)
        .expect("generated image");
    file
}

// Hold a generated result just before the worker's UI callback.
fn pending_open(viewer: &Entity<Viewer>, cx: &mut TestAppContext) -> Frame {
    let file = png();
    let token = Arc::new(AtomicBool::new(false));
    let frame = Job::Open(Input::File(file.path().into()))
        .run(&token)
        .expect("generated frame");
    viewer.update(cx, |v, cx| {
        assert!(!v.display.busy());
        v.select(Screen::Opening(None), cx);
        v.display.start();
    });
    frame
}

fn advance_frame(window: &mut VisualTestContext, cx: &TestAppContext, millis: u64) {
    cx.executor()
        .advance_clock(std::time::Duration::from_millis(millis));
    window.update(|win, cx| win.simulate_next_frame(cx));
    window.run_until_parked();
}

fn press_enter(window: &mut VisualTestContext) {
    window.simulate_keystrokes("enter");
    window.simulate_event(gpui::KeyUpEvent {
        keystroke: gpui::Keystroke::parse("enter").expect("enter"),
    });
}

#[gpui::test]
fn picking_cancelling_and_replacing_a_file_does_not_disclose_its_path(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    let open_key = if cfg!(target_os = "macos") {
        "cmd-o"
    } else {
        "ctrl-o"
    };
    window.simulate_keystrokes(open_key);
    assert!(cx.did_prompt_for_paths());
    cx.simulate_path_prompt_response(|opts| {
        assert!(opts.files && !opts.directories && !opts.multiple);
        Some(vec![file.path().to_owned()])
    });
    let contents = tree(&mut window);
    assert!(contents.contains("PNG") && contents.contains("96 × 48"));
    assert!(!contents.contains("private-marker"));
    assert_eq!(window.window_title().as_deref(), Some(crate::NAME));
    assert!(window.document_path().is_none());
    let id = viewer.read_with(cx, |viewer, _| ready(viewer).frame.texture.id);
    assert!(window.update(|win, _| win.has_image_frame_atlas_entry(id, 0)));

    window.simulate_keystrokes(open_key);
    cx.simulate_path_prompt_response(|_| None);
    assert!(tree(&mut window).contains("Open cancelled"));
    assert_eq!(viewer.read_with(cx, |v, _| ready(v).frame.texture.id), id);

    let bounds = viewer.read_with(cx, |v, _| ready(v).viewport.get().bounds);
    window.simulate_event(FileDropEvent::Entered {
        position: bounds.center(),
        paths: ExternalPaths(vec![file.path().into()].into()),
    });
    let dragging = tree(&mut window);
    assert!(dragging.contains("Drop to replace image") && !dragging.contains("private-marker"));
    assert_eq!(
        viewer.read_with(cx, |v, _| ready(v).viewport.get().bounds),
        bounds
    );
    window.simulate_event(FileDropEvent::Exited);
    assert!(!tree(&mut window).contains("Drop to replace image"));
    assert_eq!(viewer.read_with(cx, |v, _| ready(v).frame.texture.id), id);

    drop_files(&mut window, vec![file.path().into(), file.path().into()]);
    assert!(tree(&mut window).contains("Select one image"));
    assert!(!window.update(|win, _| win.has_image_frame_atlas_entry(id, 0)));
    let path = file.path().to_owned();
    file.close().expect("remove generated file");
    drop_files(&mut window, vec![path]);
    let error = tree(&mut window);
    assert!(error.contains("Couldn’t read the file"));
    assert!(!error.contains("private-marker") && !error.contains("Grayscale image"));
    assert!(cx.opened_url().is_none());
}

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
fn a_stale_completion_cannot_replace_a_new_selection_or_reopen_a_cancelled_image(
    cx: &mut TestAppContext,
) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    let old = pending_open(&viewer, cx);
    viewer.update(cx, |v, cx| {
        v.begin(Input::Pattern, cx);
        v.begin(Input::File(file.path().into()), cx);
        assert!(matches!(v.screen, Screen::Opening(Some(Input::File(_)))));
        v.finish(Ok(old), cx);
        assert!(matches!(v.screen, Screen::Opening(None)));
    });
    assert!(tree(&mut window).contains("PNG"));
    let previous = viewer.read_with(cx, |v, _| ready(v).frame.texture.id);
    viewer.update(cx, |v, cx| {
        v.display.start();
        v.begin(Input::Pattern, cx);
    });
    let pending = tree(&mut window);
    assert!(pending.contains("Opening image…"));
    assert!(pending.contains("Cancel opening") && pending.contains("Stop loading this image"));
    assert!(!pending.contains("Grayscale image") && !pending.contains("PNG"));
    assert!(!pending.contains("Increase width") && !pending.contains("Window / level"));
    assert!(!window.update(|win, _| win.has_image_frame_atlas_entry(previous, 0)));
    window.simulate_keystrokes("escape");
    viewer.update(cx, |v, cx| {
        v.finish(Err(imaging::Error::Read), cx);
        assert!(!v.display.busy());
        assert!(matches!(v.screen, Screen::Empty));
    });
    assert!(tree(&mut window).contains("Open cancelled"));
}

#[cfg(debug_assertions)]
#[gpui::test]
fn skeleton_reserves_the_viewport_and_inspector_until_the_first_frame(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    for (width, height, preference, visible) in [
        (1100., 760., None, true),
        (400., 300., None, false),
        (400., 300., Some(true), true),
        (1100., 760., Some(false), false),
    ] {
        viewer.update(cx, |v, _| v.inspector.visible = preference);
        let frame = pending_open(&viewer, cx);
        window.simulate_resize(size(px(width), px(height)));
        window.run_until_parked();
        let viewport = window.debug_bounds("loading-viewport").expect("skeleton");
        let panel = window.debug_bounds("loading-inspector");
        let fields = [
            "Width",
            "Level",
            "Curve",
            "Source",
            "Dimensions",
            "Bit depth",
            "Zoom",
        ];
        let rows = fields.map(|field| window.debug_bounds(field));
        assert_eq!(panel.is_some(), visible);
        assert!(rows.iter().all(|bounds| bounds.is_some() == visible));
        assert!(window.debug_bounds("viewport").is_none());
        assert!(window.debug_bounds("film").is_none());
        window.simulate_keystrokes("tab");
        viewer.update(cx, |v, cx| v.finish(Ok(frame), cx));
        window.run_until_parked();
        assert_eq!(window.debug_bounds("viewport"), Some(viewport));
        assert_eq!(window.debug_bounds("inspector"), panel);
        assert_eq!(fields.map(|field| window.debug_bounds(field)), rows);
        assert!(window.debug_bounds("loading-viewport").is_none());
        assert!(window.debug_bounds("Cancel").is_none());
        // A late activation from the removed skeleton cannot close the image.
        window.dispatch_action(Command::CancelOpen);
        window.simulate_keystrokes("p");
        viewer.read_with(cx, |v, _| assert!(ready(v).tool == Tool::Pan));
    }
}

#[cfg(debug_assertions)]
#[gpui::test]
fn cancel_on_the_compact_skeleton_ignores_a_late_success(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    window.simulate_resize(size(px(400.), px(300.)));
    let frame = pending_open(&viewer, cx);
    window.run_until_parked();
    let cancel = window
        .debug_bounds("Cancel")
        .expect("visible cancel action");
    window.simulate_keystrokes("m");
    assert!(cx.read(App::reduce_motion));
    assert_eq!(window.debug_bounds("Cancel"), Some(cancel));
    window.simulate_click(cancel.center(), Modifiers::default());
    viewer.update(cx, |v, cx| {
        assert!(
            v.display
                .token
                .as_ref()
                .expect("worker")
                .load(Ordering::Relaxed)
        );
        v.finish(Ok(frame), cx);
    });
    let after = tree(&mut window);
    assert!(after.contains("Open cancelled") && !after.contains("Grayscale image"));
    assert!(window.debug_bounds("loading-viewport").is_none());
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
fn test_pattern_is_available_by_keyboard_without_files(cx: &mut TestAppContext) {
    let (mut window, _) = launch(cx);
    window.simulate_keystrokes("tab tab");
    press_enter(&mut window);
    let contents = tree(&mut window);
    assert!(contents.contains("1024 × 1024"));
    assert!(contents.contains("12-bit"));
    assert!(!contents.contains("Research only") && !contents.contains("No automated analysis"));
    assert!(!cx.did_prompt_for_paths());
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
fn an_empty_picker_result_preserves_the_current_image(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    let before = viewer.read_with(cx, |v, _| ready(v).frame.texture.id);
    let center = viewer.read_with(cx, |v, _| ready(v).viewport.get().bounds.center());
    window.simulate_mouse_down(center, MouseButton::Left, Modifiers::default());
    assert!(viewer.read_with(cx, |v, _| ready(v).drag.is_some()));
    window.dispatch_action(Command::Open);
    cx.simulate_path_prompt_response(|_| Some(vec![]));
    window.run_until_parked();
    assert!(viewer.read_with(cx, |v, _| ready(v).drag.is_none()));
    assert_eq!(
        viewer.read_with(cx, |v, _| ready(v).frame.texture.id),
        before
    );
}

#[gpui::test]
fn dismissing_a_second_picker_does_not_report_the_first_load_as_cancelled(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    for finish_first in [false, true] {
        let frame = pending_open(&viewer, cx);
        window.dispatch_action(Command::Open);
        assert!(cx.did_prompt_for_paths());
        if finish_first {
            viewer.update(cx, |v, cx| v.finish(Ok(frame), cx));
            cx.simulate_path_prompt_response(|_| None);
        } else {
            cx.simulate_path_prompt_response(|_| None);
            let loading = tree(&mut window);
            assert!(loading.contains("Opening image…") && !loading.contains("Open cancelled"));
            viewer.update(cx, |v, cx| v.finish(Ok(frame), cx));
        }
        let image = tree(&mut window);
        assert!(image.contains("Grayscale image") && !image.contains("Open cancelled"));
    }
}

#[gpui::test]
fn a_failed_frame_does_not_discard_an_already_open_picker(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    let before = viewer.read_with(cx, |v, _| ready(v).frame.texture.id);
    window.dispatch_action(Command::Open);
    viewer.update(cx, |v, cx| v.upload_failed(before, cx));
    cx.simulate_path_prompt_response(|_| Some(vec![file.path().into()]));
    window.run_until_parked();
    let after = viewer.read_with(cx, |v, _| ready(v).frame.texture.id);
    assert_ne!(after, before);
    viewer.update(cx, |v, cx| v.upload_failed(before, cx));
    assert_eq!(
        viewer.read_with(cx, |v, _| ready(v).frame.texture.id),
        after
    );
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
    use strata::quality::{Assessment, Error, Measurement};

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
    use strata::quality::Error;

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
    use strata::quality::{Assessment, Measurement};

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
    use strata::quality::{Assessment, Error, Measurement};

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

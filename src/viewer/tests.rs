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
    assert!(tree(&mut window).contains("Open a radiograph"));
}

#[gpui::test]
fn a_stale_completion_cannot_replace_a_new_selection_or_reopen_a_cancelled_image(
    cx: &mut TestAppContext,
) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    // Hold a completed result just before its UI callback. No timing assumptions.
    let token = Arc::new(AtomicBool::new(false));
    let old = Job::Open(Input::File(file.path().into())).run(&token);
    assert!(old.is_ok());
    viewer.update(cx, |v, cx| {
        v.screen = Screen::Opening(None);
        v.active = Some(token.clone());
        v.begin(Input::Pattern, cx);
        v.begin(Input::File(file.path().into()), cx);
        assert!(token.load(Ordering::Relaxed));
        assert!(matches!(v.screen, Screen::Opening(Some(Input::File(_)))));
        v.finish(old, cx);
        assert!(matches!(v.screen, Screen::Opening(None)));
    });
    assert!(tree(&mut window).contains("PNG"));
    viewer.update(cx, |v, cx| {
        v.active = Some(Arc::new(AtomicBool::new(false)));
        v.begin(Input::Pattern, cx);
    });
    let pending = tree(&mut window);
    assert!(pending.contains("Cancel opening") && pending.contains("Stop loading this image"));
    window.simulate_keystrokes("escape");
    viewer.update(cx, |v, cx| {
        v.finish(Err(imaging::Error::Read), cx);
        assert!(v.active.is_none());
        assert!(matches!(v.screen, Screen::Empty));
    });
    assert!(tree(&mut window).contains("Open cancelled"));
}

#[gpui::test]
fn shortcuts_survive_resizing_away_the_focused_inspector(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    // The last tab stop is the full-range button in the inspector.
    window.simulate_keystrokes("shift-tab");
    window.simulate_keystrokes("enter");
    window.simulate_event(gpui::KeyUpEvent {
        keystroke: gpui::Keystroke::parse("enter").expect("enter"),
    });
    viewer.read_with(cx, |v, _| {
        let frame = &ready(v).frame;
        assert_eq!(frame.display.window, frame.source.full_range);
    });
    window.simulate_resize(size(px(500.), px(400.)));
    window.run_until_parked();
    window.simulate_keystrokes("0");
    viewer.read_with(cx, |v, _| {
        let frame = &ready(v).frame;
        assert_eq!(frame.display, frame.source.original);
    });
    window.simulate_keystrokes("escape");
    assert!(tree(&mut window).contains("Open a radiograph"));
}

#[gpui::test]
fn test_pattern_is_available_by_keyboard_without_files(cx: &mut TestAppContext) {
    let (mut window, _) = launch(cx);
    window.simulate_keystrokes("tab tab");
    window.simulate_keystrokes("enter");
    window.simulate_event(gpui::KeyUpEvent {
        keystroke: gpui::Keystroke::parse("enter").expect("enter"),
    });
    let contents = tree(&mut window);
    assert!(contents.contains("1024 × 1024"));
    assert!(contents.contains("12-bit"));
    assert!(contents.contains(crate::LIMITATION));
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
            let token = Arc::new(AtomicBool::new(false));
            let obsolete = Job::Adjust(source, study.requested).run(&token);
            v.active = Some(token);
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
        assert_eq!(s.requested.window, s.frame.source.full_range);
        assert!(!s.frame.display.inverted);
        assert!(v.active.is_none());
    });
}

#[gpui::test]
fn an_empty_picker_result_preserves_the_current_image(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = png();
    drop_files(&mut window, vec![file.path().into()]);
    let before = viewer.read_with(cx, |v, _| ready(v).frame.texture.id);
    window.dispatch_action(Command::Open);
    cx.simulate_path_prompt_response(|_| Some(vec![]));
    window.run_until_parked();
    assert_eq!(
        viewer.read_with(cx, |v, _| ready(v).frame.texture.id),
        before
    );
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
    let (contrast, center) = viewer.read_with(cx, |v, _| {
        let s = ready(v);
        assert!(s.frame.display.window.width() > s.frame.source.original.window.width());
        assert!(s.frame.display.window.center() > s.frame.source.original.window.center());
        assert_eq!(s.camera, Camera::default());
        (s.frame.texture.id, s.viewport.get().bounds.center())
    });
    window.simulate_keystrokes("p left down");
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
    for (zoom, label) in [(0.0025, "0.25%"), (0.998, "99.8%")] {
        viewer.update(cx, |viewer, cx| {
            viewer.update_study(cx, |s| s.camera.zoom = Some(zoom));
        });
        assert!(tree(&mut window).contains(label));
    }
}

#[gpui::test]
fn window_controls_are_available_when_the_desktop_does_not_supply_them(cx: &mut TestAppContext) {
    let (mut window, _) = launch(cx);
    let handle = window.update(|window, _| window.window_handle());
    window.simulate_resize(size(px(400.), px(300.)));
    assert!(!tree(&mut window).contains("Close window"));
    cx.simulate_window_decorations_change(
        handle,
        gpui::Decorations::Client {
            tiling: gpui::Tiling::default(),
        },
    );
    let client = tree(&mut window);
    assert!(client.contains("Close window") && client.contains("Open image"));
    window.simulate_click(point(px(382.), px(16.)), Modifiers::default());
    window.run_until_parked();
    assert!(cx.read(App::windows).is_empty());
}

use super::*;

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

#[gpui::test]
fn closing_with_a_pending_picker_releases_the_viewer_and_cancels_loading(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let token = viewer.update(cx, |viewer, cx| {
        viewer.select(Screen::Opening(None), cx);
        let token = viewer.display.start();
        viewer.choose(cx);
        token
    });
    cx.run_until_parked();
    assert!(cx.did_prompt_for_paths());
    assert!(!token.load(Ordering::Relaxed));
    let weak = viewer.downgrade();
    drop(viewer);
    window.simulate_keystrokes(if cfg!(target_os = "macos") {
        "cmd-w"
    } else {
        "ctrl-w"
    });
    cx.run_until_parked();
    assert!(weak.upgrade().is_none());
    assert!(token.load(Ordering::Relaxed));

    let file = png();
    cx.simulate_path_prompt_response(|_| Some(vec![file.path().into()]));
    cx.run_until_parked();
    assert!(cx.read(App::windows).is_empty());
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

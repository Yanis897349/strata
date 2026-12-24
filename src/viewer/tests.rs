mod display;
mod layout;
mod loading;
mod quality;

use super::interaction::WindowStep;
use super::*;
use gpui::{
    App, Entity, ExternalPaths, FileDropEvent, Modifiers, MouseButton, ScrollDelta, ScrollEvent,
    TestAppContext, VisualTestContext, point, px, size,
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

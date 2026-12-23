#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use gpui::{
    App, Context, FocusHandle, FontWeight, KeyBinding, Menu, MenuItem, QuitMode, Window,
    WindowBounds, WindowOptions, actions, div, prelude::*, px, rgb, size, text,
};

const NAME: &str = "Strata";
const DESCRIPTION: &str = "Offline chest X-ray research";
const LIMITATION: &str = "This build cannot open or analyze images.";

actions!(strata, [CloseWindow, Quit]);

#[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
fn main() {
    gpui_platform::application().run(launch);
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
fn main() {
    use gpui::{GraphicalEnvironment, WindowingRequest};
    use std::os::unix::fs::FileTypeExt;

    fn display_error() -> ! {
        eprintln!("Start {NAME} in a Wayland or X11 desktop session.");
        std::process::exit(1);
    }

    // GPUI consumes both variables when the platform is created. Only the
    // initial connection can use an inherited Wayland socket.
    let mut session = GraphicalEnvironment::detect();
    session.activation_token = std::env::var("XDG_ACTIVATION_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    let initial = if let Some(socket) = std::env::var_os("WAYLAND_SOCKET") {
        // Reject stale descriptors before GPUI takes ownership of them.
        let descriptor = socket.to_str().and_then(|s| s.parse::<u32>().ok());
        let metadata = descriptor.and_then(|fd| std::fs::metadata(format!("/dev/fd/{fd}")).ok());
        if !metadata.is_some_and(|entry| entry.file_type().is_socket()) {
            display_error();
        }
        // GPUI needs a name to select Wayland even when it already has the socket.
        if session
            .wayland_display
            .as_ref()
            .is_none_or(|name| name.is_empty())
        {
            session.wayland_display = Some("wayland-0".into());
        }
        WindowingRequest::Windowed(session.clone())
    } else {
        // A failed initial connection panics. A requested connection returns an error.
        WindowingRequest::Headless
    };
    gpui_platform::application()
        .with_windowing(initial)
        .run(move |cx| {
            if cx.graphical_environment().is_some() {
                return launch(cx);
            }
            let connection = cx.request_windowing(WindowingRequest::Windowed(session));
            cx.spawn(async move |cx| {
                if connection.await.is_err() {
                    display_error();
                }
                cx.update(launch);
            })
            .detach();
        });
}

fn launch(cx: &mut App) {
    cx.set_quit_mode(QuitMode::LastWindowClosed);
    let (close, quit) = if cfg!(target_os = "macos") {
        ("cmd-w", "cmd-q")
    } else {
        ("ctrl-w", "ctrl-q")
    };
    cx.bind_keys([
        KeyBinding::new(close, CloseWindow, None),
        KeyBinding::new(quit, Quit, None),
    ]);
    cx.on_action(|_: &Quit, cx| cx.quit());
    cx.set_menus([
        Menu::new(NAME).items([MenuItem::action(format!("Quit {NAME}"), Quit)]),
        Menu::new("File").items([MenuItem::action("Close Window", CloseWindow)]),
    ]);

    let options = WindowOptions {
        window_bounds: Some(WindowBounds::centered(None, size(px(800.), px(520.)), cx)),
        window_min_size: Some(size(px(400.), px(300.))),
        ..Default::default()
    };
    let window = cx.open_window(options, |window, cx| {
        window.set_window_title(NAME);
        cx.new(|cx| {
            let focus = cx.focus_handle();
            focus.focus(window, cx);
            Strata { focus }
        })
    });
    cx.spawn(async move |cx| {
        if window.await.is_err() {
            eprintln!("Could not open the {NAME} window. Check your display and graphics driver.");
            std::process::exit(1);
        }
        cx.update(|cx| cx.activate(true));
    })
    .detach();
}

struct Strata {
    focus: FocusHandle,
}

impl Render for Strata {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let mark = div().flex().flex_col().gap(px(4.)).children(
            [(8., 0xa4e5d6), (4., 0x68b2a5), (0., 0x407670)].map(|(offset, color)| {
                div()
                    .ml(px(offset))
                    .w(px(27.))
                    .h(px(6.))
                    .rounded(px(2.))
                    .bg(rgb(color))
            }),
        );

        div()
            .track_focus(&self.focus)
            .on_action(|_: &CloseWindow, window, _| window.remove_window())
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .bg(rgb(0x101417))
            .text_color(rgb(0xf1f5f5))
            .text_center()
            .px_6()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .text_size(px(36.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(mark)
                    .child(text!(NAME)),
            )
            .child(
                div()
                    .mt_3()
                    .text_size(px(16.))
                    .text_color(rgb(0xc3cdcf))
                    .child(text!(DESCRIPTION)),
            )
            .child(
                div()
                    .mt_6()
                    .text_size(px(14.))
                    .text_color(rgb(0x9ca9ae))
                    .child(text!(LIMITATION)),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{TestAppContext, VisualTestContext};

    #[gpui::test]
    fn launch_and_close_without_opening_a_study(cx: &mut TestAppContext) {
        cx.update(launch);
        cx.run_until_parked();

        let [handle] = cx.read(App::windows).try_into().expect("one window");
        let mut window = VisualTestContext::from_window(handle, cx);
        assert_eq!(window.window_title().as_deref(), Some("Strata"));
        assert!(window.document_path().is_none());
        assert!(!cx.did_prompt_for_paths());
        assert!(cx.opened_url().is_none());

        window.simulate_accessibility_activation();
        let tree = window
            .update(|window, _| window.debug_a11y_tree_json())
            .expect("accessibility tree");
        assert!(tree.contains(DESCRIPTION));
        assert!(tree.contains(LIMITATION));

        window.simulate_keystrokes(if cfg!(target_os = "macos") {
            "cmd-w"
        } else {
            "ctrl-w"
        });
        assert!(cx.read(App::windows).is_empty());
    }
}

//! A compositor without server-side decorations leaves window management to us.
use gpui::{
    App, CursorStyle, Div, MouseButton, Pixels, ResizeEdge, Role, Tiling, Window, WindowButton,
    WindowButtonLayout, div, prelude::*, px, rgb, text,
};

use super::{
    controls::icon,
    interaction::CloseWindow,
    ui::{BORDER, FG, MUTED},
};

pub(super) const HEIGHT: Pixels = px(32.);

pub(super) fn titlebar(window: &Window, cx: &App) -> Div {
    use WindowButton::*;
    let layout = cx.button_layout().unwrap_or(WindowButtonLayout {
        left: [None; 3],
        right: [Some(Minimize), Some(Maximize), Some(Close)],
    });
    let allowed = window.window_controls();
    let button = |kind: WindowButton| {
        let (label, path) = match kind {
            Minimize if !allowed.minimize || !window.is_minimizable() => return None,
            Maximize if !allowed.maximize => return None,
            Minimize => ("Minimize window", "M4 15h16"),
            Maximize if window.is_maximized() => {
                ("Restore window", "M5 8h12v12H5z M8 8V5h12v12h-3")
            }
            Maximize => ("Maximize window", "M5 5h14v14H5z"),
            Close => ("Close window", "M5 5l14 14 M19 5L5 19"),
        };
        Some(
            div()
                .id(kind.id())
                .role(Role::Button)
                .aria_label(label)
                .flex()
                .items_center()
                .justify_center()
                .w(px(36.))
                .h_full()
                .hover(move |el| el.bg(rgb(if kind == Close { 0x424242 } else { BORDER })))
                .child(icon(path, FG, 16.))
                .on_click(move |_, window, cx| match kind {
                    Minimize => window.minimize_window(),
                    Maximize => window.zoom_window(),
                    Close => window.dispatch_action(Box::new(CloseWindow), cx),
                }),
        )
    };
    let drag = div()
        .flex_1()
        .h_full()
        .on_mouse_down(MouseButton::Left, move |event, window, _| {
            if event.click_count == 2 && allowed.maximize {
                window.zoom_window();
            } else {
                window.start_window_move();
            }
        })
        .when(allowed.window_menu, |el| {
            el.on_mouse_down(MouseButton::Right, |event, window, _| {
                window.show_window_menu(event.position);
            })
        });
    div()
        .flex()
        .flex_none()
        .h(HEIGHT)
        .border_b_1()
        .border_color(rgb(BORDER))
        .child(
            div()
                .absolute()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(12.))
                .text_color(rgb(MUTED))
                .child(text!(crate::NAME)),
        )
        .children(layout.left.into_iter().flatten().filter_map(button))
        .child(drag)
        .children(layout.right.into_iter().flatten().filter_map(button))
}

// Overlay the narrow edge handles last so resizing never begins an image drag.
pub(super) fn handles(tiled: Tiling) -> impl Iterator<Item = Div> {
    use ResizeEdge::*;
    let side = px(4.);
    let corner = px(9.);
    let (t, b, l, r) = (!tiled.top, !tiled.bottom, !tiled.left, !tiled.right);
    [
        (t, Top, div().top_0().w_full().h(side)),
        (b, Bottom, div().bottom_0().w_full().h(side)),
        (l, Left, div().left_0().h_full().w(side)),
        (r, Right, div().right_0().h_full().w(side)),
        (t && l, TopLeft, div().top_0().left_0().size(corner)),
        (t && r, TopRight, div().top_0().right_0().size(corner)),
        (b && l, BottomLeft, div().bottom_0().left_0().size(corner)),
        (b && r, BottomRight, div().bottom_0().right_0().size(corner)),
    ]
    .into_iter()
    .filter_map(|(enabled, edge, el)| {
        let cursor = match edge {
            Top | Bottom => CursorStyle::ResizeUpDown,
            Left | Right => CursorStyle::ResizeLeftRight,
            TopLeft | BottomRight => CursorStyle::ResizeUpLeftDownRight,
            TopRight | BottomLeft => CursorStyle::ResizeUpRightDownLeft,
        };
        enabled.then(|| {
            el.absolute()
                .occlude()
                .cursor(cursor)
                .on_mouse_down(MouseButton::Left, move |_, window, _| {
                    window.start_window_resize(edge)
                })
        })
    })
}

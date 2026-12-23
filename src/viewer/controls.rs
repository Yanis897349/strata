use gpui::{
    Context, Div, FontWeight, MenuItem, Role, SharedString, Stateful, Window, div, prelude::*, px,
    rgb, svg, text,
};

use super::ui::{ACCENT, BORDER, FG, MUTED, PANEL};
use super::{Command, Viewer};

pub(super) const LOCK: &str = "M6 10V7a6 6 0 0 1 12 0v3 M4 10h16v11H4z M12 14v3";
pub(super) const WARNING: &str = "M12 3 2 21h20L12 3z M12 9v5 M12 17v.2";

pub(super) fn icon(path: &str, color: u32, side: f32) -> impl IntoElement {
    let data = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>"#
    );
    svg()
        .data(data.as_bytes())
        .text_color(rgb(color))
        .size(px(side))
        .flex_none()
}

impl Command {
    pub(super) fn label(self) -> &'static str {
        self.details().0
    }

    pub(super) fn menu_item(self) -> MenuItem {
        if self == Self::Open {
            MenuItem::action(format!("{}…", self.label()), self)
        } else {
            MenuItem::action(self.label(), self)
        }
    }

    fn shortcut(self, cx: &Context<Viewer>) -> Option<String> {
        cx.key_bindings()
            .borrow()
            .bindings_for_action(&self)
            .next_back()
            .and_then(|binding| binding.keystrokes().first())
            .map(|key| key.display(cx.platform_info().os).to_string())
    }

    fn details(self) -> (&'static str, &'static str, &'static str) {
        use Command::*;
        match self {
            Open => (
                "Open image",
                "Open a local image",
                "M3 19V5h7l2 3h9v3 M3 19l3-8h16l-3 8z",
            ),
            Pattern => (
                "Test pattern",
                "Open a generated 12-bit image",
                "M3 3h18v18H3z M9 3v18 M15 3v18 M3 9h18 M3 15h18",
            ),
            Clear => ("Close image", "Close image", "M6 6l12 12 M18 6 6 18"),
            WindowLevel => (
                "Window / level",
                "Window / level",
                "M3 7h5m4 0h9M3 17h9m4 0h5 M8 4h4v6H8z M12 14h4v6h-4z",
            ),
            Pan => (
                "Pan",
                "Pan",
                "M12 2v20M2 12h20 M9 5l3-3 3 3 M9 19l3 3 3-3 M5 9l-3 3 3 3 M19 9l3 3-3 3",
            ),
            Invert => (
                "Invert",
                "Invert grayscale",
                "M12 3a9 9 0 1 1 0 18a9 9 0 1 1 0-18 M12 3v18 M15 4v16 M18 6v12",
            ),
            Reset => (
                "Reset",
                "Reset view and grayscale",
                "M4 11a8 8 0 1 1 2 7 M4 4v7h7",
            ),
            Fit => (
                "Fit",
                "Fit to window",
                "M3 9V4h5 M16 4h5v5 M3 15v5h5 M16 20h5v-5 M8 9h8v6H8z",
            ),
            Actual => ("100%", "One device pixel per column", ""),
            ZoomIn => ("Zoom in", "Zoom in", "M4 12h16 M12 4v16"),
            ZoomOut => ("Zoom out", "Zoom out", "M4 12h16"),
            Original => ("Original", "Restore original window", ""),
            FullRange => ("Full range", "Use the full intensity range", ""),
        }
    }
}

struct Tip(SharedString);

impl Render for Tip {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .rounded_md()
            .px_2()
            .py_1()
            .text_size(px(12.))
            .text_color(rgb(FG))
            .child(text!(self.0.clone()))
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Style {
    Primary,
    Secondary,
    Tool,
    Selected,
}

pub(super) fn button(
    command: Command,
    style: Style,
    show_label: bool,
    cx: &Context<Viewer>,
) -> Stateful<Div> {
    let (label, description, path) = command.details();
    let shortcut = command.shortcut(cx);
    let tip: SharedString = match &shortcut {
        Some(key) => format!("{description}  ·  {key}").into(),
        None => description.into(),
    };
    let (bg, fg, hover) = match style {
        Style::Primary => (ACCENT, 0x0b2623, 0xb0f2dc),
        Style::Secondary => (0x20262a, FG, 0x30393e),
        Style::Tool => (PANEL, 0xc0cacd, 0x262f33),
        Style::Selected => (0x1a3935, ACCENT, 0x234640),
    };
    let large = matches!(style, Style::Primary | Style::Secondary);
    div()
        .id(label)
        .debug_selector(move || label.to_owned())
        .role(Role::Button)
        .aria_label(label)
        .aria_description(tip.clone())
        .when(
            matches!(
                command,
                Command::WindowLevel | Command::Pan | Command::Invert
            ),
            |b| b.aria_toggled((style == Style::Selected).into()),
        )
        .tab_index(0)
        .cursor_pointer()
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .gap(px(7.))
        .h(px(if large { 38. } else { 32. }))
        .px(px(if large {
            14.
        } else if show_label {
            9.
        } else {
            7.
        }))
        .bg(rgb(bg))
        .text_color(rgb(fg))
        .text_size(px(13.))
        .font_weight(FontWeight::MEDIUM)
        .rounded(px(7.))
        .border_1()
        .border_color(rgb(if style == Style::Secondary {
            BORDER
        } else {
            bg
        }))
        .hover(move |b| b.bg(rgb(hover)).border_color(rgb(hover)))
        .active(|b| b.opacity(0.75))
        .focus_visible(|b| b.border_color(rgb(0xffffff)))
        .when(!path.is_empty(), |b| b.child(icon(path, fg, 16.)))
        .when(show_label || path.is_empty(), |b| b.child(text!(label)))
        .when_some(
            shortcut.filter(|_| style == Style::Primary),
            |b, shortcut| {
                b.child(
                    div()
                        .ml_1()
                        .text_color(rgb(0x356657))
                        .text_size(px(12.))
                        .child(text!(shortcut)),
                )
            },
        )
        .when(!large, |b| {
            b.tooltip(move |_, cx| cx.new(|_| Tip(tip.clone())).into())
        })
        .on_click(cx.listener(move |viewer, _, window, cx| viewer.command(&command, window, cx)))
}

pub(super) fn brand() -> Div {
    let mark = div().flex().flex_col().gap(px(3.)).children(
        [(6., ACCENT), (3., 0x6db4a5), (0., 0x487e74)].map(|(offset, color)| {
            div()
                .ml(px(offset))
                .w(px(20.))
                .h(px(4.))
                .rounded(px(1.5))
                .bg(rgb(color))
        }),
    );
    div()
        .flex()
        .items_center()
        .gap(px(9.))
        .text_size(px(19.))
        .font_weight(FontWeight::SEMIBOLD)
        .child(mark)
        .child(text!(crate::NAME))
}

pub(super) fn separator() -> Div {
    div()
        .flex_none()
        .mx(px(6.))
        .w(px(1.))
        .h(px(20.))
        .bg(rgb(BORDER))
}

pub(super) fn offline() -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(6.))
        .text_size(px(12.))
        .text_color(rgb(MUTED))
        .child(icon(LOCK, MUTED, 13.))
        .child(text!("Offline"))
}

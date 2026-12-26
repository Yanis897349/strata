use gpui::{
    AnimationExt, AnyView, App, BoxShadow, Div, Entity, FontWeight, MenuItem, Role, SharedString,
    SpringAnimation, SpringConfig, Stateful, Svg, Window, div, prelude::*, px, rgb, svg, text,
};

use super::{
    Viewer,
    assessment::{Action, Stage},
    interaction::{Command, WindowStep},
    ui::{BORDER, FG, PANEL, STAGE, row},
};

pub(super) const SHORTCUTS_TITLE: &str = "Keyboard shortcuts";
pub(super) const WARNING: &str = "M12 3 2 21h20L12 3z M12 9v5 M12 17v.2";
const CLOSE: &str = "M6 6l12 12 M18 6 6 18";
const PLUS: &str = "M5 12h14 M12 5v14";
const MINUS: &str = "M5 12h14";

pub(super) fn icon(path: &str, color: u32, side: f32) -> Svg {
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

    pub(super) fn shortcut(self, cx: &App) -> Option<String> {
        cx.key_bindings()
            .borrow()
            .bindings_for_action(&self)
            .next_back()
            .and_then(|binding| binding.keystrokes().first())
            .map(|key| {
                if key.key() == "escape" {
                    "Esc".to_owned()
                } else {
                    key.display(cx.platform_info().os).to_string()
                }
            })
    }

    fn details(self) -> (&'static str, &'static str, Option<&'static str>) {
        use Command::*;
        match self {
            Open => (
                "Open image",
                "Open a local image",
                Some("M3 19V6a1 1 0 0 1 1-1h6l2 3h7a1 1 0 0 1 1 1v2 M3 19l3-8h16l-3 8z"),
            ),
            Pattern => (
                "Test pattern",
                "Try the viewer with a generated 12-bit image",
                Some(
                    "M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18 M12 3v18 M3 12h18 M5.6 5.6l12.8 12.8 M5.6 18.4 18.4 5.6",
                ),
            ),
            CloseImage => ("Close image", "Close image", Some(CLOSE)),
            CancelOpen => ("Cancel", "Stop loading this image", Some(CLOSE)),
            CloseShortcuts => ("Close shortcuts", "Return to the viewer", Some(CLOSE)),
            WindowLevel => (
                "Window / level",
                "Drag right to widen, up to raise the level",
                Some(
                    "M3 7h4m6 0h8M3 17h8m6 0h4 M7 7a3 3 0 1 0 6 0 3 3 0 1 0-6 0 M11 17a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
                ),
            ),
            Pan => (
                "Pan",
                "Drag to pan, scroll to zoom",
                Some(
                    "M7 13V5a1.65 1.65 0 0 1 3.3 0v5-6.5a1.65 1.65 0 0 1 3.3 0V10 5a1.65 1.65 0 0 1 3.3 0v6-3.5a1.65 1.65 0 0 1 3.3 0V14a7.5 7.5 0 0 1-13.5 4.5l-4-5.8c-1.3-2 1.2-3.6 2.8-1.6L7 13Z",
                ),
            ),
            Invert => (
                "Invert",
                "Invert grayscale",
                Some(
                    "M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18 M12 3v18 M14 4v16 M16 5v14 M18 6v12 M20 9v6",
                ),
            ),
            Reset => (
                "Reset",
                "Reset view, grayscale and tool",
                Some("M4 10a8 8 0 1 1 1 7 M4 4v6h6"),
            ),
            Fit => (
                "Fit",
                "Fit to window",
                Some("M3 10V5h5 M16 5h5v5 M3 14v5h5 M16 19h5v-5"),
            ),
            Actual => ("100%", "One device pixel per column", None),
            ZoomIn => ("Zoom in", "Zoom in", Some(PLUS)),
            ZoomOut => ("Zoom out", "Zoom out", Some(MINUS)),
            Original => ("Original", "Restore the opening window and level", None),
            FullRange => ("Full range", "Use the full intensity range", None),
            Adjust(WindowStep::Narrow) => ("Decrease width", "Narrow the window", Some(MINUS)),
            Adjust(WindowStep::Widen) => ("Increase width", "Widen the window", Some(PLUS)),
            Adjust(WindowStep::Lower) => ("Decrease level", "Lower the level", Some(MINUS)),
            Adjust(WindowStep::Raise) => ("Increase level", "Raise the level", Some(PLUS)),
            Inspector => (
                "Inspector",
                "Show or hide the inspector",
                Some(
                    "M4.5 4h15A1.5 1.5 0 0 1 21 5.5v13a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5v-13A1.5 1.5 0 0 1 4.5 4Z M14.5 4v16",
                ),
            ),
            Quality => (
                "Quality",
                "Identify the view before checking inspiration and rotation",
                Some(
                    "M3 9V5a2 2 0 0 1 2-2h4 M15 3h4a2 2 0 0 1 2 2v4 M21 15v4a2 2 0 0 1-2 2h-4 M9 21H5a2 2 0 0 1-2-2v-4 M6 12h3l2-5 3 10 2-5h2",
                ),
            ),
            Analysis(_, Action::Confirm) => (
                "Confirm PA & check",
                "Confirm an upright adult PA chest X-ray and check inspiration and rotation locally",
                None,
            ),
            Analysis(_, Action::Retry(Stage::View)) => {
                ("Retry view", "Identify the view again", None)
            }
            Analysis(_, Action::Retry(Stage::Quality)) => {
                ("Retry check", "Run the local checks again", None)
            }
            QualityDetails => (
                "Quality details",
                "Hide quality details",
                Some("M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18 M12 11v5 M12 7.8v.2"),
            ),
            CloseQuality => ("Close quality", "Return to the viewer", Some(CLOSE)),
            Analysis(_, Action::Cancel(Stage::View)) => {
                ("Cancel view", "Stop identifying the view", Some(CLOSE))
            }
            Analysis(_, Action::Cancel(Stage::Quality)) => {
                ("Cancel check", "Stop the quality check", Some(CLOSE))
            }
            Shortcuts => (
                "Shortcuts",
                SHORTCUTS_TITLE,
                Some(
                    "M4 5h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2Z M6 9h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1 M6 12h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1 M8 15h8",
                ),
            ),
            ReduceMotion => (
                "Reduce motion",
                "Toggle reduced motion for this session",
                None,
            ),
        }
    }
}

#[derive(Clone)]
struct Tip {
    content: SharedString,
    shortcut: Option<String>,
    clearance: f32,
}

pub(super) fn tooltip(
    content: SharedString,
    shortcut: Option<String>,
    clearance: f32,
) -> impl Fn(&mut Window, &mut App) -> AnyView {
    let tip = Tip {
        content,
        shortcut,
        clearance,
    };
    move |_, cx| cx.new(|_| tip.clone()).into()
}

impl Render for Tip {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let bubble = row()
            .debug_selector(|| "tooltip".into())
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .rounded_md()
            .px_2()
            .py_1()
            .gap(px(8.))
            .text_size(px(12.))
            .line_height(px(17.))
            .text_color(rgb(FG))
            .child(div().max_w(px(256.)).child(text!(self.content.clone())))
            .when_some(self.shortcut.clone(), |el, key| {
                el.child(keycap(key).flex_none())
            });
        // GPUI anchors either edge to the pointer. Leave room for the hovered
        // label when the tooltip flips above or below it.
        div().py(px(self.clearance)).child(bubble)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Style {
    Primary,
    Secondary,
    Tool,
    Mode(bool),
    Toggle(bool),
    Disclosure(bool),
    Preset,
    Step,
}

impl Style {
    pub(super) const fn height(self) -> f32 {
        match self {
            Self::Primary | Self::Secondary => 42.,
            Self::Step => 28.,
            _ => 32.,
        }
    }
}

pub(super) struct Controls<'a> {
    pub cx: &'a App,
    pub window: &'a Window,
    pub target: Option<&'a Entity<Viewer>>,
    pub viewer: &'a Viewer,
}

// A critically damped spring retargets on quick reversals and honors reduced motion.
pub(super) fn transition(on: bool) -> SpringAnimation<bool> {
    SpringAnimation::new(SpringConfig::new(1600., 80., 1.))
        .to(on)
        .with_epsilon(0.01)
}

impl Controls<'_> {
    pub(super) fn button(&self, command: Command, style: Style, show_label: bool) -> Stateful<Div> {
        self.button_with_hint(command, style, show_label, None)
    }

    pub(super) fn button_with_hint(
        &self,
        command: Command,
        style: Style,
        show_label: bool,
        hint: Option<SharedString>,
    ) -> Stateful<Div> {
        let (label, description, path) = command.details();
        let (bg, fg) = match style {
            Style::Primary | Style::Mode(true) => (Some(FG), STAGE),
            Style::Toggle(true) | Style::Disclosure(true) => (Some(0x2a2a2a), FG),
            Style::Secondary | Style::Preset => (Some(0x1c1c1c), FG),
            _ => (None, 0xd0d0d0),
        };
        let large = matches!(style, Style::Primary | Style::Secondary);
        let step = style == Style::Step;
        let side = style.height();
        let radius = match style {
            Style::Primary | Style::Secondary => 9.,
            Style::Preset => 7.,
            _ => 6.,
        };
        let icon_only = !show_label && path.is_some();
        // Expire pointer and keyboard state along with the action.
        let id: gpui::ElementId = match command {
            Command::Analysis(revision, _) => (label, revision.0).into(),
            _ => label.into(),
        };
        let button = row()
            .id(id)
            .relative()
            .flex_none()
            .justify_center()
            .gap(px(7.))
            .h(px(side))
            .when(icon_only, |b| b.w(px(side)))
            .when(!icon_only, |b| b.px(px(if large { 16. } else { 9. })))
            .when_some(bg, |b, color| b.bg(rgb(color)))
            .text_color(rgb(fg))
            .text_size(px(if large { 14. } else { 13. }))
            .whitespace_nowrap()
            .font_weight(FontWeight::MEDIUM)
            .rounded(px(radius))
            .when(matches!(style, Style::Secondary | Style::Preset), |b| {
                b.border_1().border_color(rgb(0x393939))
            })
            .when_some(path, |b, path| {
                b.child(icon(path, fg, if step { 14. } else { 17. }))
            })
            .when(!icon_only, |b| b.child(text!(label)));
        // A sliding inspector still paints its contents, but clipped controls
        // must not receive keyboard, pointer or accessibility actions.
        let Some(target) = self.target else {
            return button;
        };
        let description = hint.unwrap_or_else(|| description.into());
        let shortcut = command.shortcut(self.cx);
        let hover = self.viewer.hovered == Some(command);
        let button = button
            .debug_selector(move || label.to_owned())
            .role(Role::Button)
            .aria_label(label)
            .when(description != label, |b| {
                b.aria_description(description.clone())
            })
            .when_some(shortcut.clone(), |b, key| b.aria_keyshortcuts(key))
            .tab_index(0)
            .cursor_pointer()
            .active(|b| b.opacity(0.75))
            .focus_visible(|b| {
                b.shadow(vec![
                    BoxShadow::new(px(0.), px(0.), rgb(0xffffff).into()).spread_radius(px(3.)),
                    BoxShadow::new(px(0.), px(0.), rgb(0).into()).spread_radius(px(1.)),
                ])
            })
            .on_hover(
                self.window
                    .listener_for(target, move |viewer, over: &bool, _, cx| {
                        if *over || viewer.hovered == Some(command) {
                            viewer.hovered = over.then_some(command);
                            cx.notify();
                        }
                    }),
            )
            .child(
                // GPUI keeps the displayed tooltip until its owner leaves.
                // Replace the hover layer when the hint changes, preserving button focus.
                div()
                    .id(description.clone())
                    .when(style != Style::Primary, |el| {
                        el.tooltip(tooltip(description, shortcut.clone(), side / 2. + 6.))
                    })
                    .absolute()
                    .inset_0()
                    .rounded(px(radius))
                    .bg(rgb(if bg == Some(FG) { 0 } else { 0xffffff }))
                    .with_spring("hover", transition(hover), |el, t| el.opacity(t.0 * 0.1)),
            );
        let button = match style {
            Style::Mode(on) => button.aria_toggled(on.into()),
            Style::Disclosure(on) => button.aria_expanded(on),
            Style::Toggle(on) => {
                let button = if command == Command::Inspector {
                    button.aria_expanded(on)
                } else {
                    button.aria_toggled(on.into())
                };
                button.child(
                    div()
                        .absolute()
                        .bottom(px(-5.))
                        .h(px(2.))
                        .rounded_full()
                        .bg(rgb(FG))
                        .with_spring("selected", transition(on), |el, t| {
                            el.w(px(16. * t.0)).opacity(t.0)
                        }),
                )
            }
            _ => button,
        };
        button
            .when_some(shortcut.filter(|_| show_label), |b, key| {
                match (style, command) {
                    (Style::Primary, _) => b.child(
                        keycap(key)
                            .ml(px(4.))
                            .text_color(rgb(0x505050))
                            .border_color(rgb(0xc7c7c7)),
                    ),
                    (
                        _,
                        Command::Shortcuts
                        | Command::Quality
                        | Command::ReduceMotion
                        | Command::CancelOpen,
                    ) => b.child(keycap(key)),
                    _ => b,
                }
            })
            .on_click(
                self.window
                    .listener_for(target, move |viewer, _, window, cx| {
                        viewer.command(&command, window, cx)
                    }),
            )
    }
}

pub(super) fn keycap(key: impl Into<String>) -> Div {
    row()
        .h(px(21.))
        .min_w(px(22.))
        .justify_center()
        .px(px(5.))
        .border_1()
        .rounded(px(4.))
        .border_color(rgb(0x404040))
        .text_color(rgb(0xd0d0d0))
        .text_size(px(12.))
        .child(text!(key.into()))
}

pub(super) fn separator() -> Div {
    div()
        .flex_none()
        .mx(px(7.))
        .w(px(1.))
        .h(px(18.))
        .bg(rgb(BORDER))
}

mod footer;
mod landing;
mod viewport;

use std::time::Duration;

use gpui::{
    Animation, AnimationExt, Context, Div, ExternalPaths, FontWeight, MouseButton, Pixels, Role,
    Window, div, ease_out_quint, prelude::*, px, rgb, rgba, text,
};
use strata_core::imaging::Source;

use super::{
    Screen, Study, Tool, Viewer, assessment,
    controls::{Controls, Style, separator},
    decorations, inspector,
    interaction::{
        CloseWindow, Command, NextControl, OPENING_CONTEXT, PreviousControl, QUALITY_CONTEXT,
        SHORTCUTS_CONTEXT, ScrollInspector, WINDOW_STEP,
    },
    shortcuts, skeleton,
};

pub(super) const STAGE: u32 = 0x090909;
pub(super) const PANEL: u32 = 0x121212;
pub(super) const FG: u32 = 0xf5f5f5;
pub(super) const MUTED: u32 = 0xa3a3a3;
pub(super) const BORDER: u32 = 0x2b2b2b;
const FOOTER_HEIGHT: f32 = 38.;
const OPEN_CANCELLED: &str = "Open cancelled";

pub(super) fn row() -> Div {
    div().flex().items_center()
}

pub(super) fn number(value: f64, step: f64) -> String {
    if value == 0. {
        return "0".into();
    }
    // Keep a step visible within 13 characters, including sign and decimal point.
    let exponent = value.abs().log10().floor();
    let places = (-step.log10()).ceil();
    if !(-2.0..6.).contains(&exponent) {
        let precision = (places + exponent).clamp(2., 5.) as usize;
        format!("{value:.precision$e}")
    } else {
        let precision = places.clamp(2., 10. - exponent.max(0.)) as usize;
        format!("{value:.precision$}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Dock {
    Hidden,
    Inspector,
    Quality(assessment::Panel),
}

impl Dock {
    pub(super) fn is_quality(self) -> bool {
        matches!(self, Self::Quality(_))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    width: Pixels,
    height: Pixels,
    chrome: Option<gpui::Tiling>,
    pub auto_inspector: bool,
    pub dock: Dock,
}

impl Layout {
    pub(super) fn compact_toolbar(self) -> bool {
        self.width < px(560.)
    }

    pub(super) fn labeled_toolbar(self) -> bool {
        self.width >= px(880.)
    }

    pub(super) fn labeled_footer(self) -> bool {
        self.width >= px(540.)
    }

    pub(super) fn compact_inspector(self) -> bool {
        self.height < px(436.)
    }

    pub(super) fn dock_visible(self) -> bool {
        self.dock != Dock::Hidden
    }

    fn toolbar_height(self) -> Pixels {
        px(if self.compact_toolbar() { 46. } else { 56. })
    }

    pub(super) fn viewport_side(self) -> f32 {
        let width = self.width
            - px(if self.dock_visible() {
                inspector::WIDTH
            } else {
                0.
            });
        let height = self.height - self.toolbar_height() - px(FOOTER_HEIGHT);
        f32::from(width.min(height).max(px(0.)))
    }

    pub(super) fn toolbar_frame(self) -> Div {
        row()
            .w_full()
            .h(self.toolbar_height())
            .px(px(if self.compact_toolbar() { 6. } else { 14. }))
            .flex_none()
            .justify_between()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
    }
}

pub(super) fn viewport_frame() -> Div {
    div()
        .flex_1()
        .min_w_0()
        .h_full()
        .bg(rgb(0))
        .overflow_hidden()
}

impl Study {
    fn toolbar(&self, layout: Layout, controls: &Controls) -> Div {
        use Command::*;
        let width = layout.width;
        let compact = layout.compact_toolbar();
        let labeled = layout.labeled_toolbar();
        let modes = width >= px(720.);
        layout
            .toolbar_frame()
            .child(controls.button(Open, Style::Tool, !compact))
            .child(
                row()
                    .gap(px(if compact { 2. } else { 4. }))
                    .child(controls.button(
                        WindowLevel,
                        Style::Mode(self.tool == Tool::WindowLevel),
                        modes,
                    ))
                    .child(controls.button(Pan, Style::Mode(self.tool == Tool::Pan), modes))
                    .when(!compact, |el| el.child(separator()))
                    .child(controls.button(ZoomOut, Style::Tool, false))
                    .child(controls.button(Fit, Style::Toggle(self.camera.zoom.is_none()), labeled))
                    .child(controls.button(ZoomIn, Style::Tool, false))
                    .child(
                        controls
                            .button(Actual, Style::Toggle(self.camera.zoom == Some(1.)), true)
                            .px(px(6.)),
                    )
                    .when(!compact, |el| el.child(separator()))
                    .child(controls.button(Invert, Style::Toggle(self.requested.inverted), labeled))
                    .child(controls.button(Reset, Style::Tool, labeled)),
            )
            .child(
                row()
                    .gap(px(4.))
                    .child(controls.button(
                        Inspector,
                        Style::Toggle(layout.dock == Dock::Inspector),
                        width >= px(960.),
                    ))
                    .when(!compact, |el| el.child(separator()))
                    .child(controls.button(CloseImage, Style::Tool, false)),
            )
    }
}

impl Viewer {
    pub(super) fn layout(&self, window: &Window) -> Layout {
        let chrome = match window.window_decorations() {
            gpui::Decorations::Client { tiling } if !window.is_fullscreen() => Some(tiling),
            _ => None,
        };
        let mut size = window.viewport_size();
        if chrome.is_some() {
            size.height -= decorations::HEIGHT;
        }
        let auto_inspector = size.width >= px(820.) && size.height >= px(615.);
        let dock = if let Some(panel) = self.screen.study().and_then(|s| s.quality_panel) {
            Dock::Quality(panel)
        } else if self.inspector.visible.unwrap_or(auto_inspector) {
            Dock::Inspector
        } else {
            Dock::Hidden
        };
        Layout {
            width: size.width,
            height: size.height,
            chrome,
            auto_inspector,
            dock,
        }
    }

    fn drop_target(&self) -> impl IntoElement {
        let message = match self.screen {
            Screen::Ready(_) => "Drop to replace image",
            _ => "Drop one image to open",
        };
        row()
            .absolute()
            .inset_0()
            .justify_center()
            .border_2()
            .border_color(rgb(FG))
            .bg(rgba(0x00000099))
            .child(
                row()
                    .id("drop-target")
                    .role(Role::Status)
                    .bg(rgb(FG))
                    .text_color(rgb(STAGE))
                    .font_weight(FontWeight::MEDIUM)
                    .text_size(px(15.))
                    .px(px(20.))
                    .h(px(46.))
                    .rounded(px(10.))
                    .child(text!(message)),
            )
            .with_animation(
                "drop",
                Animation::new(Duration::from_millis(120)).with_easing(ease_out_quint()),
                |el, t| el.opacity(t),
            )
    }
}

impl Study {
    pub(super) fn zoom_label(&self) -> String {
        let Some(zoom) = self.camera.zoom else {
            return Command::Fit.label().into();
        };
        let label = format!("{}%", number(f64::from(zoom) * 100., 0.01));
        if zoom != 1. && label == Command::Actual.label() {
            // Reserve the exact 100% label for device-pixel scale.
            format!("{}%", zoom * 100.)
        } else {
            label
        }
    }

    pub(super) fn source_label(&self) -> &'static str {
        match self.frame.source.source() {
            Source::Cr => "DICOM · CR",
            Source::Dx => "DICOM · DX",
            Source::Jpeg => "JPEG",
            Source::Png { .. } => "PNG",
            Source::TestPattern => Command::Pattern.label(),
        }
    }

    pub(super) fn window_labels(&self) -> (String, String) {
        let window = self.requested.window;
        // A level adjustment is also a fraction of the width, even when
        // the level itself is large.
        let step = window.width() * WINDOW_STEP;
        (number(window.width(), step), number(window.center(), step))
    }
}

impl Render for Viewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let layout = self.layout(window);
        let entity = cx.entity();
        let controls = Controls {
            cx,
            window,
            target: Some(&entity),
            hovered: self.hovered,
        };
        let root = div()
            .id("viewer")
            .when(!self.shortcuts && layout.dock.is_quality(), |el| {
                el.key_context(QUALITY_CONTEXT)
            })
            .when(self.shortcuts, |el| el.key_context(SHORTCUTS_CONTEXT))
            .when(matches!(self.screen, Screen::Opening(_)), |el| {
                el.key_context(OPENING_CONTEXT)
            })
            .relative()
            .track_focus(&self.focus)
            .tab_group()
            .tab_stop(false)
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(rgb(STAGE))
            .text_color(rgb(FG))
            .text_size(px(13.))
            .on_action(|_: &CloseWindow, window, _| window.remove_window())
            .on_action(cx.listener(|viewer, _: &NextControl, window, cx| {
                window.focus_next(cx);
                viewer.inspector.reveal_controls(window, cx);
            }))
            .on_action(cx.listener(|viewer, _: &PreviousControl, window, cx| {
                window.focus_prev(cx);
                viewer.inspector.reveal_controls(window, cx);
            }))
            .on_action(cx.listener(|viewer, page: &ScrollInspector, window, cx| {
                if viewer.inspector.page(*page, window) {
                    viewer.focus.focus(window, cx);
                    cx.notify();
                }
            }))
            .on_action(cx.listener(Self::command))
            .on_action(cx.listener(Self::nudge))
            // GPUI 0.3 translates file drags after choosing the input modality.
            // Without a real mouse move after a key, hover and on_drop stay
            // disabled. Let the first drag movement switch to pointer input.
            .on_drag_move::<ExternalPaths>(|event, window, cx| {
                if window.last_input_was_keyboard() {
                    let movement = event.event.clone();
                    window.defer(cx, move |window, cx| {
                        if cx.has_active_drag() {
                            let _ =
                                window.dispatch_event(gpui::PlatformInput::MouseMove(movement), cx);
                        }
                    });
                }
            })
            .on_drop(cx.listener(|viewer, paths: &ExternalPaths, window, cx| {
                viewer.focus.focus(window, cx);
                viewer.open_paths(paths.paths(), cx);
            }))
            .on_mouse_move(cx.listener(Self::drag_move))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|viewer, _, _, cx| viewer.end_drag(cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|viewer, _, _, cx| viewer.end_drag(cx)),
            )
            .when(layout.chrome.is_some(), |el| {
                el.child(decorations::titlebar(window, cx))
            });
        let root = if self.shortcuts {
            root.child(
                shortcuts::guide(
                    layout.height < px(440.) || layout.width < px(540.),
                    &controls,
                )
                .with_animation(
                    "show-guide",
                    Animation::new(Duration::from_millis(160)).with_easing(ease_out_quint()),
                    |el, t| el.opacity(t),
                ),
            )
        } else {
            let workspace = || row().flex_1().min_h_0();
            let content = match &self.screen {
                Screen::Ready(study) => root.child(study.toolbar(layout, &controls)).child(
                    workspace()
                        .child(study.viewport(cx))
                        .child(self.inspector.dock(layout, cx.entity())),
                ),
                Screen::Opening(_) => root.child(skeleton::toolbar(layout, &controls)).child(
                    workspace()
                        .child(skeleton::viewport(layout))
                        .when(layout.dock_visible(), |el| {
                            el.child(self.inspector.panel(layout, &controls, None))
                        }),
                ),
                Screen::Empty => root.child(Self::landing(layout, &controls, None)),
                Screen::Failed(problem) => {
                    root.child(Self::landing(layout, &controls, Some(*problem)))
                }
            };
            content.child(self.footer(layout, &controls))
        };
        root.when(cx.has_active_drag(), |el| el.child(self.drop_target()))
            .when_some(
                layout
                    .chrome
                    .filter(|_| window.is_resizable() && !window.is_maximized()),
                |el, tiled| el.children(decorations::handles(tiled)),
            )
    }
}

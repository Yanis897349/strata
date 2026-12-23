use gpui::{
    Bounds, CursorStyle, Div, ExternalPaths, FontWeight, Role, ScrollDelta, SharedString, canvas,
    div, fill, rgb, size, svg, text,
};

use super::{controls::*, *};
use crate::imaging::{BINS, Curve, Error, MAX_FILE, MAX_PIXELS, MAX_SIDE, Source};

pub(super) const PANEL: u32 = 0x14191d;
pub(super) const FG: u32 = 0xe9eff0;
pub(super) const ACCENT: u32 = 0x92e1c9;
pub(super) const MUTED: u32 = 0xa2afb5;
pub(super) const BORDER: u32 = 0x30393e;
const STAGE: u32 = 0x0c1013;

impl Problem {
    fn message(self) -> (&'static str, SharedString) {
        let (title, hint) = match self {
            Self::Selection => (
                "Select one image",
                "Drop a single file. Folders and series are unsupported.",
            ),
            Self::Upload => (
                "Display failed",
                "Try a smaller image or check your graphics driver.",
            ),
            Self::Image(error) => match error {
                Error::Read => (
                    "Couldn’t read the file",
                    "Check that it’s available locally and you can read it.",
                ),
                Error::TooLarge => {
                    let mib = MAX_FILE / (1024 * 1024);
                    return (
                        "Image exceeds viewer limits",
                        format!("Choose a simpler file up to {mib} MiB, {MAX_SIDE} pixels per side and {MAX_PIXELS} pixels total.").into(),
                    );
                }
                Error::Format => (
                    "Unsupported file",
                    "Choose a DICOM Part 10 file or a grayscale PNG or JPEG.",
                ),
                Error::Invalid => (
                    "Invalid image",
                    "The file is incomplete or inconsistent. Try another export.",
                ),
                Error::TransferSyntax => (
                    "Unsupported DICOM encoding",
                    "Choose uncompressed, little-endian DICOM.",
                ),
                Error::Object => (
                    "Unsupported DICOM object",
                    "Choose computed radiography (CR) or digital X-ray (DX) for presentation.",
                ),
                Error::Frames => (
                    "Multiple frames unsupported",
                    "Choose a single-frame image.",
                ),
                Error::Grayscale => (
                    "Unsupported pixel format",
                    "Choose a single-channel grayscale image with 8 or 16 bits per sample.",
                ),
                Error::Presentation => (
                    "Unsupported display transform",
                    "Choose an image with a supported window and no extra transforms.",
                ),
                Error::AllPadding => (
                    "No displayable pixels",
                    "The image contains only padding. Check the source or export.",
                ),
                Error::Cancelled => ("Open cancelled", "Select an image to try again."),
            },
        };
        (title, hint.into())
    }
}

fn row() -> Div {
    div().flex().items_center()
}

fn header() -> Div {
    row()
        .w_full()
        .h(px(56.))
        .px(px(18.))
        .flex_none()
        .bg(rgb(PANEL))
        .border_b_1()
        .border_color(rgb(BORDER))
}

fn number(value: f64) -> String {
    if value.abs() >= 1e6 || (value != 0. && value.abs() < 0.01) {
        format!("{value:.2e}")
    } else {
        format!("{value:.2}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    }
}

fn detail(name: &'static str, value: impl Into<String>) -> impl IntoElement {
    row()
        .id(name)
        .justify_between()
        .gap_2()
        .text_color(rgb(MUTED))
        .child(text!(name))
        .child(div().text_color(rgb(FG)).child(text!(value.into())))
}

impl Study {
    fn zoom_label(&self) -> String {
        self.camera.zoom.map_or_else(
            || "Fit".into(),
            |z| format!("{}%", number(f64::from(z) * 100.)),
        )
    }

    fn histogram(&self) -> Div {
        let image = &self.frame.source;
        let histogram = image.histogram;
        let (low, high) = image.histogram_window(self.requested.window);
        let plot = canvas(
            |_, _, _| (),
            move |bounds, _, window, _| {
                let width = bounds.size.width / BINS as f32;
                for (index, value) in histogram.into_iter().enumerate() {
                    let p = (index as f64 + 0.5) / BINS as f64;
                    let height = bounds.size.height * value;
                    let bar = Bounds::new(
                        point(
                            bounds.origin.x + width * index as f32,
                            bounds.bottom() - height,
                        ),
                        size(width, height),
                    );
                    let color = if (low..=high).contains(&p) {
                        0x669f92
                    } else {
                        0x414b52
                    };
                    window.paint_quad(fill(bar, rgb(color)));
                }
                for edge in [low, high] {
                    if (0.0..=1.).contains(&edge) {
                        let x = bounds.origin.x + (bounds.size.width - px(1.)) * edge as f32;
                        window.paint_quad(fill(
                            Bounds::new(
                                point(x, bounds.origin.y),
                                size(px(1.), bounds.size.height),
                            ),
                            rgb(ACCENT),
                        ));
                    }
                }
            },
        );
        div()
            .h(px(72.))
            .bg(rgb(STAGE))
            .border_1()
            .border_color(rgb(BORDER))
            .rounded_md()
            .overflow_hidden()
            .child(plot.size_full())
    }

    fn source_label(&self) -> &'static str {
        match self.frame.source.source {
            Source::Cr => "DICOM · CR",
            Source::Dx => "DICOM · DX",
            Source::Jpeg => "JPEG",
            Source::Png => "PNG",
            Source::TestPattern => "Test pattern",
        }
    }

    fn inspector(&self, cx: &Context<Viewer>) -> impl IntoElement {
        let source = &self.frame.source;
        let (width, height) = source.dimensions();
        let photo = if source.mono1() {
            "MONOCHROME1"
        } else {
            "MONOCHROME2"
        };
        let display = self.requested;
        let curve = match display.window.curve() {
            Curve::Linear => "Linear",
            Curve::LinearExact => "Linear exact",
            Curve::Sigmoid => "Sigmoid",
        };
        let heading = |name: &'static str| {
            div()
                .id(name)
                .font_weight(FontWeight::SEMIBOLD)
                .text_size(px(14.))
                .child(text!(name))
        };
        div()
            .id("inspector")
            .flex()
            .flex_col()
            .flex_none()
            .w(px(244.))
            .h_full()
            .border_l_1()
            .border_color(rgb(BORDER))
            .bg(rgb(PANEL))
            .p(px(20.))
            .gap(px(12.))
            .child(heading("Window / level"))
            .child(self.histogram())
            .child(detail("Width", number(display.window.width())))
            .child(detail("Level", number(display.window.center())))
            .child(detail("Curve", curve))
            .child(
                row()
                    .gap_1()
                    .justify_between()
                    .child(button(Command::Original, Style::Secondary, true, cx))
                    .child(button(Command::FullRange, Style::Secondary, true, cx)),
            )
            .child(div().my(px(6.)).h(px(1.)).bg(rgb(BORDER)))
            .child(heading("Image"))
            .child(detail("Source", self.source_label()))
            .child(detail("Dimensions", format!("{width} × {height}")))
            .child(detail("Bit depth", format!("{}-bit", source.bits())))
            .when(matches!(source.source, Source::Dx | Source::Cr), |el| {
                el.child(detail("Polarity", photo))
            })
            .child(detail("Zoom", self.zoom_label()))
    }

    fn toolbar(&self, width: Pixels, cx: &Context<Viewer>) -> Div {
        use Command::*;
        let wide = width >= px(900.);
        let compact = width < px(580.);
        let selected = |on| if on { Style::Selected } else { Style::Tool };
        let tool = |cmd, on, label| button(cmd, selected(on), label, cx);
        header()
            .px(px(if compact { 5. } else { 14. }))
            .justify_between()
            .child(
                row()
                    .when(width >= px(680.), |el| el.child(brand()).child(separator()))
                    .child(tool(Open, false, !compact)),
            )
            .child(
                row()
                    .gap(px(if compact { 0. } else { 3. }))
                    .child(tool(WindowLevel, self.tool == Tool::WindowLevel, wide))
                    .child(tool(Pan, self.tool == Tool::Pan, wide))
                    .when(!compact, |el| el.child(separator()))
                    .child(tool(ZoomOut, false, false))
                    .child(tool(Fit, self.camera.zoom.is_none(), wide))
                    .child(tool(ZoomIn, false, false))
                    .when(!compact, |el| {
                        el.child(tool(Actual, self.camera.zoom == Some(1.), true))
                    })
                    .when(!compact, |el| el.child(separator()))
                    .child(tool(Invert, self.requested.inverted, wide))
                    .child(tool(Reset, false, wide)),
            )
            .child(tool(Clear, false, false))
    }

    fn viewport(&self, cx: &Context<Viewer>) -> impl IntoElement {
        let camera = self.camera;
        let source = &self.frame.source;
        let (width, height) = source.dimensions();
        let image = size(width as f32, height as f32 * source.row_aspect);
        let texture = self.frame.texture.clone();
        let viewport = self.viewport.clone();
        let viewer = cx.weak_entity();
        let pinch = cx.listener(|viewer, event: &gpui::PinchEvent, _, cx| {
            viewer.zoom(1. + event.delta, event.position, cx);
        });
        let image_canvas = canvas(
            |_, _, _| (),
            move |bounds, _, window, cx| {
                // Pinch can immediately follow a key without a mouse move.
                // In that case GPUI suppresses hover-based pinch handlers.
                window.on_mouse_event(move |event: &gpui::PinchEvent, phase, window, cx| {
                    if phase.bubble() && bounds.contains(&event.position) {
                        pinch(event, window, cx);
                    }
                });
                let view = Viewport {
                    bounds,
                    density: window.scale_factor(),
                    image,
                };
                viewport.set(view);
                let dest = camera.paint_bounds(view);
                let id = texture.id;
                // The parent clips the sprite. Passing the whole destination as
                // both bounds avoids rounding the cropped source to integer texels.
                if window
                    .paint_image(dest, dest, Default::default(), texture, 0, false)
                    .is_err()
                {
                    cx.defer(move |cx| {
                        let _ = viewer.update(cx, |viewer, cx| viewer.upload_failed(id, cx));
                    });
                }
            },
        );
        let cursor = match (self.tool, &self.drag) {
            (Tool::WindowLevel, _) => CursorStyle::Crosshair,
            (Tool::Pan, None) => CursorStyle::OpenHand,
            (Tool::Pan, Some(_)) => CursorStyle::ClosedHand,
        };
        div()
            .id("viewport")
            .debug_selector(|| "viewport".into())
            .role(Role::Image)
            .aria_label("Grayscale image")
            .flex_1()
            .min_w_0()
            .h_full()
            .bg(rgb(0))
            .overflow_hidden()
            .cursor(cursor)
            .on_scroll(cx.listener(|viewer, event: &gpui::ScrollEvent, _, cx| {
                let steps = match event.delta {
                    ScrollDelta::Lines(lines) => lines.y * 0.15,
                    ScrollDelta::Pixels(pixels) => f32::from(pixels.y) * 0.006,
                };
                if steps != 0. {
                    viewer.zoom(steps.clamp(-1., 1.).exp(), event.position, cx);
                }
            }))
            .on_mouse_down(MouseButton::Left, cx.listener(Viewer::drag_start))
            .child(image_canvas.size_full())
    }
}

impl Viewer {
    fn landing(&self, height: Pixels, cx: &Context<Self>) -> Div {
        let small = height < px(460.);
        let opening = matches!(self.screen, Screen::Opening(_));
        let (title, hint) = match self.screen {
            Screen::Opening(_) => (
                "Opening image…",
                "Reading and preparing pixels locally.".into(),
            ),
            Screen::Failed(problem) => problem.message(),
            _ => (
                "Open a radiograph",
                "Drop a single grayscale DICOM, PNG or JPEG here.".into(),
            ),
        };
        let illustration = div()
            .mb(px(22.))
            .flex()
            .justify_center()
            .items_center()
            .when(matches!(self.screen, Screen::Failed(_)), |el| {
                el.child(icon(WARNING, 0xe0b484, 48.))
            })
            .when(!matches!(self.screen, Screen::Failed(_)), |el| {
                el.child(
                    svg()
                        .data(include_bytes!("plate.svg"))
                        .w(px(158.))
                        .h(px(122.))
                        .text_color(rgb(ACCENT)),
                )
            });
        div()
            .relative()
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .text_center()
            .px(px(24.))
            .bg(rgb(STAGE))
            .when(!small, |el| el.child(illustration))
            .child(
                div()
                    .text_size(px(if small { 20. } else { 26. }))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(text!(title)),
            )
            .child(
                div()
                    .mt(px(8.))
                    .max_w(px(420.))
                    .text_color(rgb(MUTED))
                    .text_size(px(14.))
                    .child(text!(hint)),
            )
            .child(
                row()
                    .mt(px(if small { 16. } else { 25. }))
                    .gap(px(10.))
                    .when(!opening, |el| {
                        el.child(button(Command::Open, Style::Primary, true, cx))
                            .child(button(Command::Pattern, Style::Secondary, true, cx))
                    })
                    .when(opening, |el| {
                        el.child(
                            button(Command::Clear, Style::Secondary, false, cx)
                                .aria_label("Cancel opening")
                                .aria_description("Stop loading this image")
                                .child(text!("Cancel")),
                        )
                    }),
            )
    }

    fn footer(&self, width: Pixels, inspector: bool) -> Div {
        let mut bar = row()
            .flex_none()
            .h(px(34.))
            .px(px(16.))
            .gap(px(10.))
            .justify_between()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .text_color(rgb(MUTED))
            .text_size(px(12.));
        if let Screen::Ready(study) = &self.screen {
            let display = study.requested;
            let hint = if let Some(notice) = self.notice {
                notice.to_owned()
            } else if display != study.frame.display {
                "Updating display…".to_owned()
            } else if !inspector {
                let values = format!(
                    "W {}    L {}    {}",
                    number(display.window.width()),
                    number(display.window.center()),
                    study.zoom_label()
                );
                if width >= px(520.) {
                    format!("{}    ·    {values}", study.source_label())
                } else {
                    values
                }
            } else if study.tool == Tool::Pan {
                "Drag to pan   ·   Scroll to zoom".to_owned()
            } else {
                "Drag right to widen   ·   Drag up to raise level   ·   Scroll to zoom".to_owned()
            };
            bar = bar.child(div().min_w_0().truncate().child(text!(hint)));
        } else {
            bar = bar.child(text!(self.notice.unwrap_or("Local files only")));
        }
        let status = if width >= px(630.) {
            crate::LIMITATION
        } else {
            "Research only"
        };
        bar.child(div().flex_none().child(text!(status)))
    }
}

impl Render for Viewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let chrome = match window.window_decorations() {
            gpui::Decorations::Client { tiling } if !window.is_fullscreen() => Some(tiling),
            _ => None,
        };
        let mut size = window.viewport_size();
        if chrome.is_some() {
            size.height -= decorations::HEIGHT;
        }
        let inspector = size.width >= px(860.) && size.height >= px(570.);
        let root = div()
            .id("viewer")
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
            .on_action(|_: &NextControl, window, cx| window.focus_next(cx))
            .on_action(|_: &PreviousControl, window, cx| window.focus_prev(cx))
            .on_action(cx.listener(Self::command))
            .on_action(cx.listener(|viewer, nudge: &Nudge, _, cx| {
                viewer.update_study(cx, |study| study.nudge(nudge.0));
            }))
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
            .drag_over::<ExternalPaths>(|el, _, _, _| el.border_2().border_color(rgb(ACCENT)))
            .on_mouse_move(cx.listener(Self::drag_move))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|viewer, _, _, cx| viewer.end_drag(cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|viewer, _, _, cx| viewer.end_drag(cx)),
            )
            .when(chrome.is_some(), |el| {
                el.child(decorations::titlebar(window, cx))
            });
        let root = match &self.screen {
            Screen::Ready(study) => root.child(study.toolbar(size.width, cx)).child(
                row()
                    .flex_1()
                    .min_h_0()
                    .child(study.viewport(cx))
                    .when(inspector, |el| el.child(study.inspector(cx))),
            ),
            _ => root
                .child(
                    header()
                        .justify_between()
                        .child(
                            row().gap(px(10.)).child(brand()).child(separator()).child(
                                div()
                                    .text_color(rgb(MUTED))
                                    .child(text!(crate::DESCRIPTION)),
                            ),
                        )
                        .child(offline()),
                )
                .child(self.landing(size.height, cx)),
        };
        root.child(self.footer(size.width, inspector)).when_some(
            chrome.filter(|_| window.is_resizable() && !window.is_maximized()),
            |el, tiled| el.children(decorations::handles(tiled)),
        )
    }
}

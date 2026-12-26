use std::cell::Cell;

use gpui::{
    AnimationExt, App, Bounds, Div, Entity, FocusHandle, FontFeatures, FontWeight, ScrollHandle,
    Stateful, Window, canvas, div, fill, linear_color_stop, linear_gradient, point, prelude::*, px,
    rgb, size, text,
};

use super::{
    Study, Viewer,
    controls::{Controls, Style, transition},
    interaction::{Command, ScrollInspector, WindowStep},
    skeleton::block,
    ui::{BORDER, Dock, FG, Layout, MUTED, PANEL, row},
};
use strata_core::imaging::{BINS, Curve, Source};

pub(super) const WIDTH: f32 = 256.;
const STEPPER_WIDTH: f32 = 164.;
pub(super) const ROW_HEIGHT: f32 = Style::Step.height();
const PLOT_HEIGHT: f32 = 82.;
const PRESET_GAP: f32 = 8.;

pub(super) struct Inspector {
    pub visible: Option<bool>,
    scroll: ScrollHandle,
    focus: FocusHandle,
}

impl Inspector {
    pub(super) fn new(cx: &mut App) -> Self {
        Self {
            visible: None,
            scroll: ScrollHandle::new(),
            focus: cx.focus_handle(),
        }
    }

    pub(super) fn reset_scroll(&self) {
        self.scroll.set_offset(Default::default());
    }

    pub(super) fn reveal_controls(&self, window: &Window, cx: &App) {
        // All interactive rows fit at the top even at the minimum window size.
        if self.focus.contains_focused(window, cx) {
            self.reset_scroll();
        }
    }

    fn release_focus(&self, fallback: &FocusHandle, window: &mut Window, cx: &mut App) {
        if self.focus.contains_focused(window, cx) {
            fallback.focus(window, cx);
        }
    }

    pub(super) fn page(&self, page: ScrollInspector, window: &Window) -> bool {
        if !self.focus.is_rendered(window) || self.scroll.max_offset().y <= px(0.) {
            return false;
        }
        // Leave one detail row in view between pages.
        let distance = self.scroll.bounds().size.height - px(ROW_HEIGHT);
        let delta = match page {
            ScrollInspector::PageUp => distance,
            ScrollInspector::PageDown => -distance,
        };
        self.scroll
            .set_offset(self.scroll.offset() + point(px(0.), delta));
        true
    }

    fn scroll_indicator(&self) -> impl IntoElement + use<> {
        let scroll = self.scroll.clone();
        canvas(
            |_, _, _| (),
            move |track, _, window, _| {
                let extra = scroll.max_offset().y;
                if extra <= px(0.) {
                    return;
                }
                let height = scroll.bounds().size.height;
                let ratio = track.size.height / (height + extra);
                let thumb = Bounds::new(
                    point(track.left(), track.top() - scroll.offset().y * ratio),
                    size(track.size.width, height * ratio),
                );
                window.paint_quad(fill(thumb, rgb(0x686868)).corner_radii(px(2.)));
            },
        )
        .absolute()
        .w(px(3.))
        .right(px(4.))
        .top(px(5.))
        .bottom(px(5.))
    }
}

pub(super) fn heading(title: &'static str, placeholder: Option<f32>) -> Stateful<Div> {
    let heading = row()
        .id(title)
        .h(px(23.))
        .font_weight(FontWeight::SEMIBOLD)
        .text_size(px(14.));
    match placeholder {
        Some(width) => heading.child(block(width, 12.)),
        None => heading.child(text!(title)),
    }
}

fn detail_row(name: &'static str) -> Stateful<Div> {
    row()
        .id(name)
        .debug_selector(move || name.to_owned())
        .justify_between()
        .h(px(ROW_HEIGHT))
        .text_color(rgb(MUTED))
}

pub(super) fn detail(name: &'static str, value: impl Into<String>) -> Stateful<Div> {
    detail_row(name)
        .child(text!(name))
        .child(div().text_color(rgb(FG)).child(text!(value.into())))
}

fn field(
    name: &'static str,
    value: Option<impl Into<String>>,
    widths: (f32, f32),
) -> Stateful<Div> {
    match value {
        Some(value) => detail(name, value),
        None => detail_row(name)
            .child(block(widths.0, 10.))
            .child(block(widths.1, 10.)),
    }
}

fn stepper(
    label: &'static str,
    value: Option<String>,
    decrease: WindowStep,
    increase: WindowStep,
    controls: &Controls,
) -> Stateful<Div> {
    let line = detail_row(label);
    let Some(value) = value else {
        return line
            .child(block(36., 10.))
            .child(block(STEPPER_WIDTH, ROW_HEIGHT));
    };
    let step = |step| controls.button(Command::Adjust(step), Style::Step, false);
    line.child(text!(label)).child(
        row()
            .w(px(STEPPER_WIDTH))
            .bg(rgb(0x202020))
            .rounded(px(7.))
            .child(step(decrease))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_center()
                    .whitespace_nowrap()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(FG))
                    .child(text!(value)),
            )
            .child(step(increase)),
    )
}

impl Study {
    fn histogram(&self) -> Div {
        let image = &self.frame.source;
        let histogram = *image.histogram();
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
                        0xd0d0d0
                    } else {
                        0x686868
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
                            rgb(FG),
                        ));
                    }
                }
            },
        );
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .h(px(PLOT_HEIGHT))
            .child(plot.flex_1().w_full())
            .child(div().h(px(4.)).rounded(px(1.)).bg(linear_gradient(
                90.,
                linear_color_stop(rgb(0), 0.),
                linear_color_stop(rgb(FG), 1.),
            )))
    }
}

impl Inspector {
    pub(super) fn panel(
        &self,
        layout: Layout,
        controls: &Controls,
        study: Option<&Study>,
    ) -> Stateful<Div> {
        let loading = study.is_none();
        let compact = layout.compact_inspector();
        let name = if loading {
            "loading-inspector"
        } else {
            "inspector"
        };
        let panel = div()
            .id(name)
            .debug_selector(move || name.into())
            .w(px(WIDTH))
            .h_full()
            .flex_none()
            .border_l_1()
            .border_color(rgb(BORDER))
            .bg(rgb(PANEL))
            .overflow_hidden()
            .when(!loading, |el| el.track_scroll(&self.scroll))
            .when_some(controls.target.filter(|_| !loading), |el, target| {
                el.overflow_y_scroll()
                    .track_focus(&self.focus)
                    .tab_stop(false)
                    .on_scroll(
                        controls
                            .window
                            .listener_for(target, |viewer, _, window, cx| {
                                if viewer.inspector.scroll.max_offset().y > px(0.) {
                                    viewer.inspector.release_focus(&viewer.focus, window, cx);
                                }
                            }),
                    )
            })
            .font_features(FontFeatures(vec![("tnum".into(), 1)].into()));
        let padding = if compact { 12. } else { 20. };
        let section =
            div()
                .p(px(padding))
                .flex()
                .flex_col()
                .gap(px(if compact { 7. } else { 12. }));
        if let (Some(study), Dock::Quality(mode)) = (study, layout.dock) {
            // Keep the three-line PA prompt, action and warning together even
            // with a client title bar and the taller toolbar at minimum height.
            let section = section.when(compact, |el| el.py(px(6.)).gap(px(5.)));
            return panel.child(study.quality_section(section, controls, mode));
        }

        let inner = WIDTH - 1. - 2. * padding;
        let source = study.map(|study| &study.frame.source);
        let (width, level) = study.map(Study::window_labels).unzip();
        let curve = study.map(|study| match study.requested.window.curve() {
            Curve::Linear => "Linear",
            Curve::LinearExact => "Linear exact",
            Curve::Sigmoid => "Sigmoid",
        });
        let histogram = || study.map_or_else(|| block(inner, PLOT_HEIGHT), Study::histogram);
        let preset = |cmd| {
            if loading {
                block((inner - PRESET_GAP) / 2., Style::Preset.height()).into_any_element()
            } else {
                controls
                    .button(cmd, Style::Preset, true)
                    .flex_1()
                    .px(px(0.))
                    .into_any_element()
            }
        };
        let adjustments = section
            .child(heading(
                Command::WindowLevel.label(),
                loading.then_some(96.),
            ))
            .when(!compact, |el| el.child(histogram().my(px(5.))))
            .child(stepper(
                "Width",
                width,
                WindowStep::Narrow,
                WindowStep::Widen,
                controls,
            ))
            .child(stepper(
                "Level",
                level,
                WindowStep::Lower,
                WindowStep::Raise,
                controls,
            ))
            .child(
                row()
                    .gap(px(PRESET_GAP))
                    .child(preset(Command::Original))
                    .child(preset(Command::FullRange)),
            )
            .child(field("Curve", curve, (36., 44.)))
            .when(compact, |el| el.child(histogram().mt(px(5.))));
        let dimensions = source.map(|source| {
            let (width, height) = source.dimensions();
            format!("{width} × {height}")
        });
        let details = div()
            .p(px(20.))
            .border_t_1()
            .border_color(rgb(BORDER))
            .child(heading("Image", loading.then_some(48.)).mb(px(10.)))
            .child(field("Source", study.map(Study::source_label), (42., 68.)))
            .child(field("Dimensions", dimensions, (72., 82.)))
            .child(field(
                "Bit depth",
                source.map(|source| format!("{}-bit", source.bits())),
                (56., 38.),
            ))
            .child(field("Zoom", study.map(Study::zoom_label), (34., 28.)))
            .when_some(
                source.filter(|s| matches!(s.source(), Source::Dx | Source::Cr)),
                |el, source| {
                    let value = if source.mono1() {
                        "MONOCHROME1"
                    } else {
                        "MONOCHROME2"
                    };
                    el.child(detail("Polarity", value))
                },
            );
        panel.child(adjustments).child(details)
    }

    pub(super) fn dock(&self, layout: Layout, viewer: Entity<Viewer>) -> impl IntoElement + use<> {
        // Only deliberate toggles slide. Breakpoint changes during resizing snap
        // to the new layout. Build controls only after the spring chooses a width.
        let indicator = self.scroll_indicator();
        div()
            .relative()
            .flex_none()
            .h_full()
            .overflow_hidden()
            .with_spring(
                ("inspector-dock", u32::from(layout.auto_inspector)),
                transition(layout.dock_visible()).with_epsilon(0.001),
                move |dock, t| {
                    let interactive = layout.dock_visible() && t.0 == 1.;
                    dock.w(px(WIDTH * t.0))
                        .when(t.0 > 0., |el| {
                            el.child(Panel {
                                viewer,
                                layout,
                                interactive,
                            })
                        })
                        .when(interactive, |el| el.child(indicator))
                },
            )
    }
}

#[derive(IntoElement)]
struct Panel {
    viewer: Entity<Viewer>,
    layout: Layout,
    interactive: bool,
}

impl RenderOnce for Panel {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        // During the closing slide, keep painting the outgoing panel without
        // retaining its study. GPUI drops this state when the dock reaches zero.
        let mut layout = self.layout;
        let painted = window.use_state(cx, |_, _| Cell::new(layout.dock));
        if layout.dock_visible() {
            painted.read(cx).set(layout.dock);
        } else {
            layout.dock = painted.read(cx).get();
        }

        let viewer = self.viewer.read(cx);
        let controls = Controls {
            cx,
            window,
            target: self.interactive.then_some(&self.viewer),
            viewer,
        };
        viewer
            .inspector
            .panel(layout, &controls, viewer.screen.study())
    }
}

//! The opening illustration. All layers share the same 260 × 178 drawing coordinates.
use std::time::Duration;

use gpui::{
    App, Div, Easing, Svg, TimedTransformation, Transformation, Window, div, ease_out_quint, point,
    prelude::*, px, radians, rgb, size, svg,
};

use super::ui::{FG, STAGE};

pub(super) const WIDTH: f32 = 260.;
const HEIGHT: f32 = 178.;
const SHEET_HEIGHT: f32 = 144.;
const SHEET_TOP: f32 = (HEIGHT - SHEET_HEIGHT) / 2.;
const EXPOSURE: Duration = Duration::from_millis(1600);
const FAN: Duration = Duration::from_millis(920);

#[derive(Clone, Copy, PartialEq)]
enum Sweep {
    Reveal,
    Replay,
}

#[derive(IntoElement)]
pub(super) struct Film {
    pub width: f32,
}

fn layer(data: &'static [u8]) -> Svg {
    svg()
        .data(data)
        .absolute()
        .inset_0()
        .size_full()
        .text_color(rgb(FG))
}

// The compositor moves the cached layers together. No layout or SVG rasterization
// on each breath. Reduced motion draws the first pose and schedules no frames.
fn breathe(rest: Transformation, inhale: Transformation) -> TimedTransformation {
    TimedTransformation::new(Duration::from_millis(4800))
        .from(rest)
        .to(inhale)
        .alternate()
        .with_easing(Easing::EaseInOut)
        .with_max_fps(60.)
}

fn sheets(mut stack: Div, scale: f32, t: f32) -> Div {
    for (delay, width, offset, angle, alpha) in
        [(0.16, 0.73, 40., 0.15, 0.38), (0., 0.85, 24., 0.10, 0.76)]
    {
        let spread = ease_out_quint()(((t - delay) / (1. - delay)).clamp(0., 1.));
        for side in [-1., 1.] {
            let pose = |amount| {
                let x = side * spread * amount;
                Transformation::scale(size(width, width))
                    .with_rotation(radians(x * angle))
                    .with_translation(point(px(x * offset * scale), px(0.)))
            };
            stack = stack.child(
                layer(include_bytes!("film/sheet.svg"))
                    .opacity(alpha)
                    .with_timed_transformation(breathe(pose(1.), pose(1.17))),
            );
        }
    }
    stack
}

fn chest(scale: f32) -> Div {
    // Keep the spine still as the ribs lift outwards and the diaphragm descends.
    div()
        .absolute()
        .left_0()
        .top_0()
        .w(px(WIDTH * scale))
        .h(px(HEIGHT * scale))
        .child(
            layer(include_bytes!("film/lungs.svg")).with_timed_transformation(breathe(
                Transformation::default(),
                Transformation::scale(size(1.055, 1.05))
                    .with_translation(point(px(0.), px(2.5 * scale))),
            )),
        )
        .children([1., -1.].map(|side| {
            layer(include_bytes!("film/ribs.svg")).with_timed_transformation(breathe(
                Transformation::scale(size(side, 1.)),
                Transformation::scale(size(side * 1.055, 1.)).with_rotation(radians(side * 0.05)),
            ))
        }))
}

fn centered_on_sheet(width: f32, scale: f32) -> Div {
    div()
        .absolute()
        .top(px(SHEET_TOP * scale))
        .left(px((WIDTH - width) * scale / 2.))
        .w(px(width * scale))
        .h(px(SHEET_HEIGHT * scale))
}

fn light(scale: f32, progress: f32) -> Div {
    let intensity = (8. * progress.min(1. - progress)).min(1.);
    // The line in light.svg sits 40 units below the start of its trail.
    let offset = px((SHEET_HEIGHT * progress - 40.) * scale);
    centered_on_sheet(160., scale)
        .debug_selector(|| "film-light".into())
        .overflow_hidden()
        .child(
            svg()
                .data(include_bytes!("film/light.svg"))
                .text_color(rgb(FG))
                .w_full()
                .h(px(56. * scale))
                .opacity(intensity)
                .with_transformation(Transformation::translate(point(px(0.), offset))),
        )
}

fn frame(scale: f32, elapsed: Duration, sweep: Sweep) -> Div {
    let spread = match sweep {
        Sweep::Reveal => elapsed.div_duration_f32(FAN),
        Sweep::Replay => 1.,
    };
    let stack = sheets(div().absolute().inset_0(), scale, spread)
        .child(
            centered_on_sheet(132., scale)
                .rounded(px(6. * scale))
                .bg(rgb(STAGE)),
        )
        .child(layer(include_bytes!("film/sheet.svg")))
        .child(layer(include_bytes!("film/plate.svg")));
    if elapsed >= EXPOSURE {
        return stack.child(chest(scale));
    }

    // On entry the moving edge develops the chest. Hover replays just the light.
    let t = elapsed.div_duration_f32(EXPOSURE);
    if sweep == Sweep::Replay {
        return stack.child(chest(scale)).child(light(scale, t));
    }
    let delay = 0.12;
    let progress = ((t - delay) / (1. - delay)).max(0.);
    let edge = px((SHEET_TOP + progress * SHEET_HEIGHT) * scale);
    let clip = || div().absolute().left_0().right_0().overflow_hidden();
    stack
        .child(clip().top_0().h(edge).child(chest(scale)))
        .child(
            clip()
                .top(edge)
                .bottom_0()
                .opacity(0.3)
                .child(chest(scale).top(-edge)),
        )
        .when(progress > 0., |el| el.child(light(scale, progress)))
}

impl RenderOnce for Film {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let scale = self.width / WIDTH;
        let area = div()
            .id("film")
            .debug_selector(|| "film".into())
            .relative()
            .w(px(self.width))
            .h(px(HEIGHT * scale))
            .mb(px(20. * scale));
        if cx.reduce_motion() {
            return area.child(frame(scale, EXPOSURE, Sweep::Replay));
        }

        // Preparing the first window and its graphics pipeline can take several
        // frames. Start both movements together once the first pose is on screen.
        let sweep = window.use_state(cx, |window, cx| {
            cx.on_next_frame(window, |state, _, cx| {
                *state = Some((cx.background_executor().now(), Sweep::Reveal));
                cx.notify();
            });
            None
        });
        let Some((start, pass)) = *sweep.read(cx) else {
            return area.child(frame(scale, Duration::ZERO, Sweep::Reveal));
        };
        let elapsed = cx.background_executor().now().duration_since(start);
        if elapsed < EXPOSURE {
            window.request_animation_frame();
        }
        area.child(frame(scale, elapsed, pass))
            .on_hover(move |over, _, cx| {
                if *over && elapsed >= EXPOSURE && !cx.reduce_motion() {
                    sweep.update(cx, |state, cx| {
                        *state = Some((cx.background_executor().now(), Sweep::Replay));
                        cx.notify();
                    });
                }
            })
    }
}

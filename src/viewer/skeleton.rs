//! Opening uses the viewer's layout without reading from either image.
use std::time::Duration;

use gpui::{
    Div, FontWeight, Role, TimedTransformation, Transformation, div, point, prelude::*, px, rgb,
    size, svg, text,
};

use super::{
    controls::{Controls, Style, separator},
    interaction::Command,
    ui::{self, Layout, row},
};

// Scale one cached gradient, even when resizing a large viewport. Its transparent
// thirds fill the slot before and after each pass and in the reduced-motion pose.
pub(super) fn block(width: f32, height: f32) -> Div {
    const TILE_WIDTH: f32 = 192.;
    const TILE_HEIGHT: f32 = 64.;
    let pose = |x| {
        Transformation::scale(size(3. * width / TILE_WIDTH, (height + 4.) / TILE_HEIGHT))
            .with_translation(point(px(x), px(0.)))
    };
    div()
        .relative()
        .flex_none()
        .w(px(width))
        .h(px(height))
        .rounded(px(3.))
        .bg(rgb(0x292929))
        .overflow_hidden()
        .child(
            svg()
                .data(include_bytes!("shimmer.svg"))
                .absolute()
                .left(px((width - TILE_WIDTH) / 2.))
                .top(px((height - TILE_HEIGHT) / 2.))
                .w(px(TILE_WIDTH))
                .h(px(TILE_HEIGHT))
                .text_color(rgb(0xffffff))
                .opacity(0.065)
                .with_timed_transformation(
                    TimedTransformation::new(Duration::from_millis(1900))
                        .from(pose(-width))
                        .to(pose(width))
                        .with_max_fps(60.),
                ),
        )
}

pub(super) fn toolbar(layout: Layout, controls: &Controls) -> Div {
    layout
        .toolbar_frame()
        .child(
            div()
                .id("opening")
                .role(Role::Status)
                .ml(px(9.))
                .font_weight(FontWeight::MEDIUM)
                .child(text!("Opening image…")),
        )
        .when(!layout.compact_toolbar(), |el| {
            let wide = layout.labeled_toolbar();
            el.child(
                row()
                    .gap(px(16.))
                    .child(block(if wide { 116. } else { 48. }, 14.))
                    .child(block(if wide { 52. } else { 24. }, 14.))
                    .child(separator())
                    .child(block(if wide { 136. } else { 76. }, 14.))
                    .when(wide, |el| el.child(separator()).child(block(100., 14.))),
            )
        })
        .child(
            controls
                .button(Command::CancelOpen, Style::Tool, true)
                .aria_label("Cancel opening"),
        )
}

pub(super) fn viewport(layout: Layout) -> Div {
    let side = layout.viewport_side();
    let inset = px((side * 0.028).clamp(8., 15.));
    let corner = || div().absolute().size(inset).border_color(rgb(0x575757));
    ui::viewport_frame()
        .debug_selector(|| "loading-viewport".into())
        .flex()
        .items_center()
        .justify_center()
        .child(
            block(side, side)
                .bg(rgb(0x151515))
                .rounded_none()
                .child(corner().top(inset).left(inset).border_l_1().border_t_1())
                .child(corner().top(inset).right(inset).border_r_1().border_t_1())
                .child(corner().bottom(inset).left(inset).border_l_1().border_b_1())
                .child(
                    corner()
                        .bottom(inset)
                        .right(inset)
                        .border_r_1()
                        .border_b_1(),
                ),
        )
}

pub(super) fn footer(layout: Layout) -> Div {
    row()
        .flex_1()
        .mx(px(8.))
        .gap(px(8.))
        .child(block(if layout.labeled_footer() { 102. } else { 18. }, 11.))
        .child(separator())
        .child(block(if layout.dock_visible() { 42. } else { 84. }, 10.))
        .child(block(32., 10.))
        .child(div().flex_1())
        .child(block(88., 11.))
}

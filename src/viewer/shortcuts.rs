use gpui::{AnimationExt, Div, FontWeight, Role, div, prelude::*, px, rgb, text};

use super::{
    controls::{Controls, SHORTCUTS_TITLE, Style, keycap, transition},
    interaction::Command,
    ui::{BORDER, FG, MUTED, PANEL, row},
};

pub(super) fn guide(compact: bool, controls: &Controls) -> Div {
    use Command::*;
    let column = |commands: [Command; 7]| {
        div()
            .flex()
            .flex_col()
            .flex_1()
            .children(commands.map(|cmd| {
                row()
                    .id(cmd.label())
                    .justify_between()
                    .h(px(if compact { 24. } else { 34. }))
                    .child(text!(cmd.label()))
                    .when_some(cmd.shortcut(controls.cx), |el, key| el.child(keycap(key)))
            }))
    };
    let reduced = controls.cx.reduce_motion();
    let toggle = controls
        .button(ReduceMotion, Style::Tool, true)
        .aria_toggled(reduced.into())
        .child(
            div()
                .relative()
                .w(px(29.))
                .h(px(17.))
                .rounded_full()
                .bg(rgb(if reduced { FG } else { 0x686868 }))
                .child(
                    div()
                        .absolute()
                        .top(px(2.))
                        .size(px(13.))
                        .rounded_full()
                        .bg(rgb(if reduced { PANEL } else { FG }))
                        .with_spring("thumb", transition(reduced), |el, t| {
                            el.left(px(2. + 12. * t.0))
                        }),
                ),
        );
    let panel = div()
        .id("shortcuts")
        .role(Role::Dialog)
        .aria_label(SHORTCUTS_TITLE)
        .w_full()
        .max_w(px(540.))
        .flex()
        .flex_col()
        .gap(px(if compact { 7. } else { 18. }))
        .p(px(if compact { 12. } else { 24. }))
        .when(!compact, |el| {
            el.bg(rgb(PANEL))
                .rounded(px(16.))
                .border_1()
                .border_color(rgb(BORDER))
        })
        .child(
            row()
                .justify_between()
                .child(
                    row()
                        .gap(px(9.))
                        .text_size(px(if compact { 16. } else { 19. }))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(text!(SHORTCUTS_TITLE))
                        .when_some(Shortcuts.shortcut(controls.cx), |el, key| {
                            el.child(keycap(key))
                        }),
                )
                .child(controls.button(CloseShortcuts, Style::Tool, false)),
        )
        .child(
            row()
                .id("bindings")
                .gap(px(if compact { 20. } else { 36. }))
                .child(column([
                    Open,
                    CloseImage,
                    WindowLevel,
                    Pan,
                    Invert,
                    Original,
                    FullRange,
                ]))
                .child(column([
                    ZoomIn, ZoomOut, Fit, Actual, Reset, Inspector, Quality,
                ])),
        )
        .child(
            row()
                .justify_between()
                .when(!compact, |el| {
                    el.border_t_1().border_color(rgb(BORDER)).pt(px(14.))
                })
                .child(
                    div()
                        .text_color(rgb(MUTED))
                        .text_size(px(12.))
                        .child(text!("Arrows adjust or pan")),
                )
                .child(toggle),
        );
    row()
        .flex_1()
        .justify_center()
        .px(px(if compact { 0. } else { 12. }))
        .child(panel)
}

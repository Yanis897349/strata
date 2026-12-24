use gpui::{Div, Role, div, prelude::*, px, rgb, text};

use super::{BORDER, Dock, FG, FOOTER_HEIGHT, Layout, MUTED, OPEN_CANCELLED, PANEL, row};
use crate::viewer::{
    Notice, Screen, Study, Viewer,
    controls::{Controls, Style, separator},
    interaction::Command,
    skeleton,
};

impl Viewer {
    pub(super) fn footer(&self, layout: Layout, controls: &Controls) -> Div {
        let width = layout.width;
        let study = self.screen.study();
        let opening = matches!(self.screen, Screen::Opening(_));
        let workspace = opening || study.is_some();
        let status = study
            .filter(|s| s.requested != s.frame.display)
            .map(|_| "Updating display…")
            .or_else(|| {
                self.notice.map(|notice| match notice {
                    Notice::Cancelled => OPEN_CANCELLED,
                    Notice::PickerUnavailable => "Picker unavailable. Drop a local file.",
                    Notice::Motion if controls.cx.reduce_motion() => "Reduced motion on",
                    Notice::Motion => "Reduced motion off",
                })
            });
        let show_label = layout.labeled_footer() || (study.is_none() && status.is_none());
        let bar = row()
            .flex_none()
            .min_w_0()
            .h(px(if workspace {
                FOOTER_HEIGHT
            } else if layout.height < px(520.) {
                46.
            } else {
                58.
            }))
            .px(px(if workspace || width < px(520.) {
                10.
            } else {
                18.
            }))
            .text_color(rgb(MUTED))
            .text_size(px(12.))
            .when(workspace, |el| {
                el.bg(rgb(PANEL)).border_t_1().border_color(rgb(BORDER))
            })
            .when(!opening, |el| {
                el.child(
                    controls
                        .button(Command::Shortcuts, Style::Tool, show_label)
                        .text_size(px(12.))
                        .text_color(rgb(MUTED)),
                )
            });
        let bar = if let Some(message) = status {
            bar.child(
                div()
                    .id("notice")
                    .role(Role::Status)
                    .ml(px(8.))
                    .min_w_0()
                    .truncate()
                    .text_color(rgb(FG))
                    .child(text!(message)),
            )
        } else if let Some(study) = study {
            bar.child(separator()).child(
                div()
                    .ml(px(5.))
                    .min_w_0()
                    .truncate()
                    .child(text!(study.readout(layout))),
            )
        } else if opening {
            bar.child(skeleton::footer(layout))
        } else {
            bar
        };
        bar.when(study.is_some(), |bar| {
            bar.child(div().flex_1()).child(
                controls
                    .button(
                        Command::Quality,
                        Style::Disclosure(layout.dock.is_quality()),
                        true,
                    )
                    .text_size(px(12.)),
            )
        })
    }
}

impl Study {
    fn readout(&self, layout: Layout) -> String {
        let zoom = self.zoom_label();
        if layout.dock == Dock::Inspector {
            return format!("{}    ·    {zoom}", self.source_label());
        }
        let (width, level) = self.window_labels();
        let values = format!("W {width}    L {level}    {zoom}");
        if layout.width >= px(570.) {
            format!("{}    ·    {values}", self.source_label())
        } else {
            values
        }
    }
}

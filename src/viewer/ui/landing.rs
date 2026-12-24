use gpui::{Div, FontWeight, Role, SharedString, div, prelude::*, px, rgb, text};
use strata_core::imaging::{Error, IMAGE_RULES};

use super::{FG, Layout, MUTED, OPEN_CANCELLED, row};
use crate::viewer::{
    Problem, Viewer,
    controls::{Controls, Style, WARNING, icon},
    film,
    interaction::Command,
};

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
                    let mib = IMAGE_RULES.max_bytes / (1024 * 1024);
                    let side = count(IMAGE_RULES.max_side);
                    let total = count(IMAGE_RULES.max_pixels);
                    return (
                        "Image exceeds viewer limits",
                        format!("Try a smaller or simpler export. Limits are {mib} MiB, {side} px per side and {total} pixels total.").into(),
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
                    "Still image required",
                    "Choose a single frame without animation.",
                ),
                Error::Grayscale => (
                    "Unsupported pixel format",
                    "Choose a single-channel grayscale image without transparency.",
                ),
                Error::Presentation => (
                    "Unsupported display settings",
                    "Choose an export with a supported window, no rotation or flip and no extra display profiles.",
                ),
                Error::AllPadding => (
                    "No displayable pixels",
                    "The image contains only padding. Check the source or export.",
                ),
                Error::Cancelled => (OPEN_CANCELLED, "Select an image to try again."),
            },
        };
        (title, hint.into())
    }
}

fn count(limit: u32) -> String {
    let mut digits = limit.to_string();
    let mut end = digits.len();
    while end > 3 {
        end -= 3;
        digits.insert(end, ',');
    }
    digits
}

impl Viewer {
    pub(super) fn landing(layout: Layout, controls: &Controls, problem: Option<Problem>) -> Div {
        let small = layout.height < px(520.) || layout.width < px(520.);
        let (title, hint) = problem.map(Problem::message).unwrap_or_else(|| {
            (
                crate::DESCRIPTION,
                "Drop a grayscale DICOM, PNG or JPEG here.".into(),
            )
        });
        let hero = div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .items_center()
            .text_center()
            .px(px(16.))
            .map(|el| {
                if problem.is_some() {
                    el.when(layout.height >= px(400.), |el| {
                        el.child(icon(WARNING, FG, 42.).mb(px(20.)))
                    })
                } else {
                    el.child(film::Film {
                        width: if layout.height < px(340.) {
                            120.
                        } else if small {
                            190.
                        } else {
                            film::WIDTH
                        },
                    })
                }
            })
            .child(
                div()
                    .id("title")
                    .role(if problem.is_some() {
                        Role::Alert
                    } else {
                        Role::Heading
                    })
                    .text_size(px(if small { 21. } else { 32. }))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(text!(title)),
            )
            .child(
                div()
                    .mt(px(5.))
                    .w_full()
                    .max_w(px(440.))
                    .debug_selector(|| "hint".into())
                    .text_color(rgb(MUTED))
                    .text_size(px(if small { 13. } else { 15. }))
                    .child(text!(hint)),
            )
            .child(
                row()
                    .mt(px(if small { 17. } else { 26. }))
                    .gap(px(10.))
                    .child(controls.button(Command::Open, Style::Primary, true))
                    .child(controls.button(Command::Pattern, Style::Secondary, true)),
            );
        row().flex_1().justify_center().child(hero)
    }
}

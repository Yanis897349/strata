//! Keep the confirmation, work and result scoped to the current image.
use std::sync::Arc;

use gpui::{Context, Div, Role, SharedString, div, prelude::*, px, rgb, text};
use strata_core::quality::{self, Assessment, CONTRACT, Error, Measurement};

use super::{
    Radiograph, Screen, Study, Viewer,
    controls::{Controls, Style, tooltip},
    inspector::{ROW_HEIGHT, detail, heading},
    interaction::Command,
    ui::{BORDER, MUTED, row},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Panel {
    Summary,
    Details,
}

impl Panel {
    pub(super) fn toggle_details(&mut self) {
        *self = match self {
            Self::Summary => Self::Details,
            Self::Details => Self::Summary,
        };
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum State {
    Unconfirmed,
    Pending,
    Finished(Result<Assessment, Error>),
}

impl State {
    pub(super) fn for_image(image: &Radiograph) -> Self {
        if quality::supports(image) {
            Self::Unconfirmed
        } else {
            Self::Finished(Err(Error::Unsupported))
        }
    }

    fn action(self) -> Option<Command> {
        match self {
            Self::Unconfirmed => Some(Command::ConfirmQuality),
            Self::Pending => Some(Command::CancelQuality),
            Self::Finished(Err(
                Error::Missing | Error::Incompatible | Error::Failed | Error::Cancelled,
            )) => Some(Command::RetryQuality),
            Self::Finished(Ok(_) | Err(Error::Unsupported | Error::LowContrast)) => None,
        }
    }
}

impl Viewer {
    fn quality_changed(&mut self) {
        if matches!(
            self.hovered,
            Some(Command::ConfirmQuality | Command::RetryQuality | Command::CancelQuality)
        ) {
            self.hovered = None;
        }
        self.inspector.reset_scroll();
    }

    pub(super) fn quality_action(&mut self, command: Command, cx: &mut Context<Self>) {
        let Screen::Ready(study) = &mut self.screen else {
            return;
        };
        if study.quality_panel.is_none() || study.quality.action() != Some(command) {
            return;
        }
        if command == Command::CancelQuality {
            self.cancel_analysis();
        } else {
            study.quality = State::Pending;
            self.quality_changed();
            self.schedule_analysis(cx);
        }
        cx.notify();
    }

    pub(super) fn cancel_analysis(&mut self) {
        self.analysis.cancel();
        if let Screen::Ready(study) = &mut self.screen
            && study.quality == State::Pending
        {
            study.quality = State::Finished(Err(Error::Cancelled));
            self.quality_changed();
        }
    }

    fn schedule_analysis(&mut self, cx: &mut Context<Self>) {
        let Screen::Ready(study) = &self.screen else {
            return;
        };
        if self.analysis.busy() || study.quality != State::Pending {
            return;
        }
        let cancel = self.analysis.start();
        let source = study.frame.source.clone();
        let worker = cx.background_executor().spawn(async move {
            let result = quality::assess(&source, &cancel);
            (source, result)
        });
        cx.spawn(async move |this, cx| {
            let (source, result) = worker.await;
            if let Some(viewer) = this.upgrade() {
                viewer.update(cx, |viewer, cx| viewer.finish_analysis(&source, result, cx));
            }
        })
        .detach();
    }

    pub(super) fn finish_analysis(
        &mut self,
        source: &Arc<Radiograph>,
        result: Result<Assessment, Error>,
        cx: &mut Context<Self>,
    ) {
        if self.analysis.finish()
            && let Screen::Ready(study) = &mut self.screen
            && study.quality == State::Pending
            && Arc::ptr_eq(&study.frame.source, source)
        {
            study.quality = State::Finished(result);
            self.quality_changed();
            cx.notify();
        }
        self.schedule_analysis(cx);
    }
}

fn measurement(
    name: &'static str,
    result: Option<Measurement>,
    expanded: bool,
    interactive: bool,
) -> impl IntoElement {
    let (label, info): (_, SharedString) = match result {
        Some(m) => {
            let label = if m.flagged() {
                "Flagged"
            } else {
                "Below cutoff"
            };
            // Preserve the exact decision when rounding would hide the difference.
            let value = format!("{:.3}", m.value());
            let cutoff = format!("{:.3}", m.cutoff());
            let info = if value == cutoff {
                format!("Index near cutoff of {cutoff}")
            } else {
                format!("Index {value}   ·   Cutoff {cutoff}")
            };
            (label, info.into())
        }
        None => ("Inconclusive", "No reliable estimate".into()),
    };
    div()
        .id(name)
        .when(!expanded && interactive, |el| {
            el.mx(px(-6.))
                .px(px(6.))
                .rounded(px(6.))
                .hover(|el| el.bg(rgb(BORDER)))
                .role(Role::Group)
                .aria_description(info.clone())
                // A reading must not appear over the other check's label.
                .tooltip(tooltip(info.clone(), None, 2. * ROW_HEIGHT))
        })
        .child(detail(name, label))
        .when(expanded, |el| el.child(caption(info)))
}

fn caption(info: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(12.))
        .line_height(px(16.))
        .text_color(rgb(MUTED))
        .child(text!(info.into()))
}

fn problem(error: Error) -> (&'static str, SharedString) {
    match error {
        Error::Missing => (
            "Model unavailable",
            format!("Install {} locally, then retry.", CONTRACT.filename).into(),
        ),
        Error::Incompatible => (
            "Model rejected",
            "Check the model version and file integrity.".into(),
        ),
        Error::Unsupported => {
            let [major, minor] = CONTRACT.max_aspect;
            (
                "Unsupported image",
                format!(
                    "Use an 8-bit grayscale PNG with square pixels, at least {} px per side and an aspect ratio of {minor}:{major} to {major}:{minor}.",
                    CONTRACT.side
                ).into(),
            )
        }
        Error::LowContrast => (
            "Inconclusive · Low contrast",
            "The original image has too little contrast. Display adjustments won’t change the result.".into(),
        ),
        Error::Failed => ("Quality check failed", "No result is available. Try again.".into()),
        Error::Cancelled => ("Check cancelled", "No result was kept.".into()),
    }
}

impl Study {
    pub(super) fn quality_section(&self, section: Div, controls: &Controls, panel: Panel) -> Div {
        let expanded = panel == Panel::Details;
        let status = div().id("quality-status").role(Role::Status);
        let (content, info): (_, SharedString) = match self.quality {
            State::Unconfirmed => (
                status.child(text!(
                    "Upright adult PA chest X-ray in its original orientation?"
                )),
                "Checks inspiration and rotation locally. Strata can’t verify the anatomy or view."
                    .into(),
            ),
            State::Pending => (
                status.child(text!("Checking locally…")),
                "Checking inspiration and rotation on the original image.".into(),
            ),
            State::Finished(Ok(result)) => {
                let row =
                    |name, value| measurement(name, value, expanded, controls.target.is_some());
                (
                    status
                        .child(row("Low inspiration", result.inspiration))
                        .child(row("Rotation", result.rotation)),
                    "Checks can miss problems or raise false alarms. No diagnosis or overall quality rating.".into(),
                )
            }
            State::Finished(Err(error)) => {
                let (label, hint) = problem(error);
                (status.child(text!(label)), hint)
            }
        };
        let details = controls.button_with_hint(
            Command::QualityDetails,
            Style::Disclosure(expanded),
            false,
            (!expanded).then(|| info.clone()),
        );
        let notice = if expanded {
            caption(format!("Research only. {info}")).debug_selector(|| "quality-details".into())
        } else {
            caption("Research only")
        };
        section
            .debug_selector(|| "quality-panel".into())
            .line_height(px(18.))
            .child(
                row()
                    .justify_between()
                    .child(heading("Image quality", None))
                    .child(row().child(details).child(controls.button(
                        Command::CloseQuality,
                        Style::Tool,
                        false,
                    ))),
            )
            .child(content)
            .when_some(self.quality.action(), |el, command| {
                el.child(controls.button(command, Style::Preset, true))
            })
            .child(notice.border_t_1().border_color(rgb(BORDER)).pt(px(8.)))
    }
}

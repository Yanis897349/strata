//! Keep the confirmation, work and result scoped to the current image.
use std::sync::Arc;

use gpui::{Context, Div, Role, SharedString, div, prelude::*, px, rgb, text};
use strata_core::quality::{
    self, Assessment, CONTRACT, Error, Measurement,
    view::{self, Decision},
};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    View,
    Quality,
}

/// Identifies one actionable panel state across display edits. The viewer
/// expires it on each panel opening and analysis transition.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Revision(pub(super) u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    Confirm,
    Retry(Stage),
    Cancel(Stage),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum State {
    Unscreened,
    Pending(Stage),
    Screened(Result<Decision, Error>),
    Finished(Result<Assessment, Error>),
}

impl State {
    pub(super) fn for_image(image: &Radiograph) -> Self {
        if quality::supports(image) {
            Self::Unscreened
        } else {
            Self::Screened(Err(Error::Unsupported))
        }
    }

    fn action(self) -> Option<Action> {
        let retry = |stage, error| match error {
            Error::Missing | Error::Incompatible | Error::Failed | Error::Cancelled => {
                Some(Action::Retry(stage))
            }
            Error::LowContrast | Error::Unsupported => None,
        };
        match self {
            Self::Screened(Ok(Decision::Pa)) => Some(Action::Confirm),
            Self::Pending(stage) => Some(Action::Cancel(stage)),
            Self::Screened(Err(error)) => retry(Stage::View, error),
            Self::Finished(Err(error)) => retry(Stage::Quality, error),
            Self::Unscreened
            | Self::Screened(Ok(
                Decision::Ap | Decision::Lateral | Decision::Other | Decision::Uncertain,
            ))
            | Self::Finished(Ok(_)) => None,
        }
    }
}

impl Viewer {
    fn quality_changed(&mut self) {
        self.analysis_revision.0 += 1;
        if matches!(self.hovered, Some(Command::Analysis(..))) {
            self.hovered = None;
        }
        self.inspector.reset_scroll();
    }

    pub(super) fn open_quality(&mut self, cx: &mut Context<Self>) {
        if let Screen::Ready(study) = &mut self.screen {
            study.quality_panel = Some(Panel::Summary);
            if study.quality == State::Unscreened {
                study.quality = State::Pending(Stage::View);
            }
            self.quality_changed();
            self.schedule_analysis(cx);
        }
    }

    pub(super) fn quality_action(
        &mut self,
        revision: Revision,
        action: Action,
        cx: &mut Context<Self>,
    ) {
        let Screen::Ready(study) = &mut self.screen else {
            return;
        };
        if revision != self.analysis_revision
            || study.quality_panel.is_none()
            || study.quality.action() != Some(action)
        {
            return;
        }
        let stage = match action {
            Action::Confirm => Stage::Quality,
            Action::Retry(stage) => stage,
            Action::Cancel(_) => {
                self.cancel_analysis();
                cx.notify();
                return;
            }
        };
        study.quality = State::Pending(stage);
        self.quality_changed();
        self.schedule_analysis(cx);
        cx.notify();
    }

    pub(super) fn cancel_analysis(&mut self) {
        self.analysis.cancel();
        if let Screen::Ready(study) = &mut self.screen {
            study.quality = match study.quality {
                State::Pending(Stage::View) => State::Screened(Err(Error::Cancelled)),
                State::Pending(Stage::Quality) => State::Finished(Err(Error::Cancelled)),
                _ => return,
            };
            self.quality_changed();
        }
    }

    fn schedule_analysis(&mut self, cx: &mut Context<Self>) {
        let Screen::Ready(study) = &self.screen else {
            return;
        };
        let State::Pending(stage) = study.quality else {
            return;
        };
        if self.analysis.busy() {
            return;
        }
        let cancel = self.analysis.start();
        let source = study.frame.source.clone();
        let worker = cx.background_executor().spawn(async move {
            let result = match stage {
                Stage::View => State::Screened(view::screen(&source, &cancel)),
                Stage::Quality => State::Finished(quality::assess(&source, &cancel)),
            };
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
        result: State,
        cx: &mut Context<Self>,
    ) {
        if self.analysis.finish()
            && let Screen::Ready(study) = &mut self.screen
            && matches!(
                (study.quality, result),
                (State::Pending(Stage::View), State::Screened(_))
                    | (State::Pending(Stage::Quality), State::Finished(_))
            )
            && Arc::ptr_eq(&study.frame.source, source)
        {
            study.quality = result;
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

fn problem(error: Error, stage: Stage) -> (&'static str, SharedString) {
    let screening = stage == Stage::View;
    match error {
        Error::Missing => {
            let (label, export) = match stage {
                Stage::View => ("View model unavailable", &view::CONTRACT.export),
                Stage::Quality => ("Model unavailable", &CONTRACT.export),
            };
            (label, format!("Install {} locally, then retry.", export.filename).into())
        }
        Error::Incompatible => (
            if screening { "View model rejected" } else { "Model rejected" },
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
        Error::Failed => (if screening { "View check failed" } else { "Quality check failed" }, "No result is available. Try again.".into()),
        Error::Cancelled => ("Check cancelled", "No result was kept.".into()),
    }
}

fn projection(decision: Decision) -> (&'static str, SharedString) {
    let label = match decision {
        Decision::Pa => return (
            "Likely PA chest X-ray.\nVerify upright adult PA and original orientation.",
            "The view estimate can be wrong. Portable AP and mirrored images can pass. If unsure, close the panel.".into(),
        ),
        Decision::Ap => "Likely AP chest X-ray · Checks unavailable",
        Decision::Lateral => "Likely lateral chest X-ray · Checks unavailable",
        Decision::Other => "Unlikely chest X-ray · Checks unavailable",
        Decision::Uncertain => "Image or view uncertain · Checks unavailable",
    };
    (
        label,
        "Only likely PA chest X-rays can proceed. No quality checks were run.".into(),
    )
}

impl Study {
    pub(super) fn quality_section(&self, section: Div, controls: &Controls, panel: Panel) -> Div {
        let expanded = panel == Panel::Details;
        let status = div().id("quality-status").role(Role::Status);
        let (content, info): (_, SharedString) = match self.quality {
            State::Unscreened | State::Pending(Stage::View) => (
                status.child(text!("Identifying view locally…")),
                "Checking for a PA chest X-ray on the original image.".into(),
            ),
            State::Screened(Ok(decision)) => {
                let (label, hint) = projection(decision);
                (status.child(text!(label)), hint)
            }
            State::Pending(Stage::Quality) => (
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
            State::Screened(Err(error)) => {
                let (label, hint) = problem(error, Stage::View);
                (status.child(text!(label)), hint)
            }
            State::Finished(Err(error)) => {
                let (label, hint) = problem(error, Stage::Quality);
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
            .when_some(self.quality.action(), |el, action| {
                el.child(controls.button(
                    Command::Analysis(controls.viewer.analysis_revision, action),
                    Style::Preset,
                    true,
                ))
            })
            .child(notice.border_t_1().border_color(rgb(BORDER)).pt(px(8.)))
    }
}

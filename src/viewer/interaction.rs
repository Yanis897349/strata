//! Keyboard bindings, menu actions and pointer gestures for the viewer.
use gpui::{
    App, Context, KeyBinding, Menu, MenuItem, MouseButton, MouseDownEvent, MouseMoveEvent, Pixels,
    Point, Window, point, px,
};

use super::{Camera, Drag, Input, Notice, Screen, Study, Tool, Viewer, assessment, ui};

gpui::actions!(strata, [CloseWindow, Quit, NextControl, PreviousControl]);

pub(super) const OPENING_CONTEXT: &str = "Opening";
pub(super) const QUALITY_CONTEXT: &str = "Quality";
pub(super) const SHORTCUTS_CONTEXT: &str = "Shortcuts";
pub(super) const WINDOW_STEP: f64 = 0.01;

#[derive(Clone, Copy, PartialEq, Eq, gpui::Action)]
#[action(namespace = strata, no_json)]
pub(super) enum Command {
    Open,
    Pattern,
    CloseImage,
    CancelOpen,
    CloseShortcuts,
    WindowLevel,
    Pan,
    ZoomIn,
    ZoomOut,
    Fit,
    Actual,
    Invert,
    Original,
    FullRange,
    Reset,
    Adjust(WindowStep),
    Inspector,
    Quality,
    CloseQuality,
    QualityDetails,
    ConfirmQuality,
    RetryQuality,
    CancelQuality,
    Shortcuts,
    ReduceMotion,
}

#[derive(Clone, Copy, PartialEq, Eq, gpui::Action)]
#[action(namespace = strata, no_json)]
pub(super) enum WindowStep {
    Narrow,
    Widen,
    Lower,
    Raise,
}

impl WindowStep {
    fn direction(self) -> Point<f32> {
        match self {
            Self::Narrow => point(-1., 0.),
            Self::Widen => point(1., 0.),
            Self::Lower => point(0., 1.),
            Self::Raise => point(0., -1.),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, gpui::Action)]
#[action(namespace = strata, no_json)]
pub(super) enum ScrollInspector {
    PageUp,
    PageDown,
}

pub(crate) fn install(cx: &mut App) {
    use Command::*;
    let (open, close, quit) = if cfg!(target_os = "macos") {
        ("cmd-o", "cmd-w", "cmd-q")
    } else {
        ("ctrl-o", "ctrl-w", "ctrl-q")
    };
    cx.bind_keys(
        [
            (open, Open),
            ("escape", CloseImage),
            ("w", WindowLevel),
            ("p", Pan),
            ("=", ZoomIn),
            ("+", ZoomIn),
            ("-", ZoomOut),
            ("f", Fit),
            ("1", Actual),
            ("i", Invert),
            ("0", Original),
            ("a", FullRange),
            ("r", Reset),
            ("d", Inspector),
            ("q", Quality),
            ("?", Shortcuts),
            ("m", ReduceMotion),
        ]
        .map(|(key, command)| KeyBinding::new(key, command, None)),
    );
    cx.bind_keys([
        KeyBinding::new("escape", CancelOpen, Some(OPENING_CONTEXT)),
        KeyBinding::new("escape", CloseQuality, Some(QUALITY_CONTEXT)),
        KeyBinding::new("escape", CloseShortcuts, Some(SHORTCUTS_CONTEXT)),
        KeyBinding::new(close, CloseWindow, None),
        KeyBinding::new(quit, Quit, None),
        KeyBinding::new("tab", NextControl, None),
        KeyBinding::new("shift-tab", PreviousControl, None),
        KeyBinding::new("pageup", ScrollInspector::PageUp, None),
        KeyBinding::new("pagedown", ScrollInspector::PageDown, None),
        KeyBinding::new("left", WindowStep::Narrow, None),
        KeyBinding::new("right", WindowStep::Widen, None),
        KeyBinding::new("up", WindowStep::Raise, None),
        KeyBinding::new("down", WindowStep::Lower, None),
    ]);
    cx.on_action(|_: &Quit, cx| cx.quit());
    cx.set_menus([
        Menu::new(crate::NAME).items([MenuItem::action(format!("Quit {}", crate::NAME), Quit)]),
        Menu::new("File").items([
            Open.menu_item(),
            Pattern.menu_item(),
            CloseImage.menu_item(),
            MenuItem::separator(),
            MenuItem::action("Close Window", CloseWindow),
        ]),
        Menu::new("View").items([
            WindowLevel.menu_item(),
            Pan.menu_item(),
            MenuItem::separator(),
            Fit.menu_item(),
            Actual.menu_item(),
            ZoomIn.menu_item(),
            ZoomOut.menu_item(),
            MenuItem::separator(),
            Invert.menu_item(),
            Original.menu_item(),
            FullRange.menu_item(),
            Reset.menu_item(),
            MenuItem::separator(),
            Inspector.menu_item(),
            Quality.menu_item(),
            Shortcuts.menu_item(),
            ReduceMotion.menu_item(),
        ]),
    ]);
}

impl Study {
    fn move_by(&mut self, delta: Point<Pixels>) {
        match self.tool {
            Tool::WindowLevel => self.adjust(delta.x.to_f64() / 300., -delta.y.to_f64() / 300.),
            Tool::Pan => self.camera.pan(delta, self.viewport.get()),
        }
    }

    fn adjust(&mut self, width: f64, level: f64) {
        self.requested.window =
            self.frame
                .source
                .adjust_window(self.requested.window, width, level);
    }

    fn step_window(&mut self, step: WindowStep) {
        let direction = step.direction();
        self.adjust(
            f64::from(direction.x) * WINDOW_STEP,
            -f64::from(direction.y) * WINDOW_STEP,
        );
    }

    fn zoom_center(&mut self, factor: f32) {
        let view = self.viewport.get();
        self.camera.zoom_at(factor, view.bounds.center(), view);
    }
}

impl Viewer {
    fn edit(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut Study)) {
        self.update_study(cx, |study| {
            study.drag = None;
            change(study);
        });
    }

    pub(super) fn nudge(&mut self, step: &WindowStep, _: &mut Window, cx: &mut Context<Self>) {
        if self.shortcuts {
            return;
        }
        self.edit(cx, |study| match study.tool {
            Tool::WindowLevel => study.step_window(*step),
            Tool::Pan => study
                .camera
                .pan(step.direction().map(|d| px(d * 24.)), study.viewport.get()),
        });
    }

    pub(super) fn command(
        &mut self,
        command: &Command,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use Command::*;
        let opening = matches!(self.screen, Screen::Opening(_));
        let active = !self.shortcuts && matches!(self.screen, Screen::Ready(_));
        // A stale action from the previous frame must not affect its replacement.
        let available = match command {
            Open | Pattern | ReduceMotion => true,
            Shortcuts => !opening,
            CloseShortcuts => self.shortcuts,
            CancelOpen => opening,
            CloseImage => !opening && !self.shortcuts,
            Adjust(_) => active && self.layout(window).dock == ui::Dock::Inspector,
            _ => active,
        };
        if !available {
            return;
        }
        match *command {
            Open | Shortcuts | CloseShortcuts => {
                self.end_drag(cx);
                self.shortcuts = *command == Shortcuts && !self.shortcuts;
                self.hovered = None;
                self.focus.focus(window, cx);
                if *command == Open {
                    self.choose(cx);
                }
                cx.notify();
            }
            Pattern => {
                self.focus.focus(window, cx);
                self.begin(Input::Pattern, cx);
            }
            ReduceMotion => {
                let reduce = !cx.reduce_motion();
                cx.set_reduce_motion(reduce);
                if !opening {
                    self.notice = Some(Notice::Motion);
                }
            }
            QualityDetails => {
                if let Screen::Ready(study) = &mut self.screen
                    && let Some(panel) = &mut study.quality_panel
                {
                    panel.toggle_details();
                    self.inspector.reset_scroll();
                    cx.notify();
                }
            }
            ConfirmQuality | RetryQuality | CancelQuality => self.quality_action(*command, cx),
            Quality | CloseQuality | Inspector => {
                let dock = self.layout(window).dock;
                if *command == CloseQuality && !dock.is_quality() {
                    return;
                }
                self.end_drag(cx);
                self.notice = None;
                let Screen::Ready(study) = &mut self.screen else {
                    return;
                };
                if *command == Inspector {
                    self.inspector.visible = Some(dock != ui::Dock::Inspector);
                }
                if *command == Quality && !dock.is_quality() {
                    study.quality_panel = Some(assessment::Panel::Summary);
                } else {
                    study.quality_panel = None;
                    self.cancel_analysis();
                }
                self.hovered = None;
                self.focus.focus(window, cx);
                self.inspector.reset_scroll();
                cx.notify();
            }
            CloseImage | CancelOpen => {
                self.focus.focus(window, cx);
                self.select(Screen::Empty, cx);
                if opening {
                    self.notice = Some(Notice::Cancelled);
                }
            }
            WindowLevel => self.edit(cx, |s| s.tool = Tool::WindowLevel),
            Pan => self.edit(cx, |s| s.tool = Tool::Pan),
            ZoomIn => self.edit(cx, |s| s.zoom_center(1.25)),
            ZoomOut => self.edit(cx, |s| s.zoom_center(0.8)),
            Fit => self.edit(cx, |s| s.camera = Camera::default()),
            Actual => self.edit(cx, |s| s.camera.actual_pixels()),
            Invert => self.edit(cx, |s| s.requested.inverted ^= true),
            Original => self.edit(cx, |s| {
                s.requested.window = s.frame.source.original().window
            }),
            FullRange => self.edit(cx, |s| s.requested.window = s.frame.source.full_range()),
            Adjust(step) => self.edit(cx, |s| s.step_window(step)),
            Reset => self.edit(cx, |s| {
                s.camera = Camera::default();
                s.requested = s.frame.source.original();
                s.tool = Tool::WindowLevel;
            }),
        }
    }

    pub(super) fn drag_start(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.focus.focus(window, cx);
        self.update_study(cx, |study| {
            study.drag = Some(Drag {
                start: event.position,
                camera: study.camera,
                display: study.requested,
            });
        });
    }

    pub(super) fn drag_move(
        &mut self,
        event: &MouseMoveEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !cx.has_active_drag()
            && let Screen::Ready(study) = &self.screen
            && let Some(drag) = study.drag
        {
            self.update_study(cx, |study| {
                if event.pressed_button != Some(MouseButton::Left) {
                    study.drag = None;
                    return;
                }
                study.camera = drag.camera;
                study.requested = drag.display;
                study.move_by(event.position - drag.start);
            });
        }
    }

    pub(super) fn zoom(&mut self, factor: f32, anchor: Point<Pixels>, cx: &mut Context<Self>) {
        self.edit(cx, |study| {
            study.camera.zoom_at(factor, anchor, study.viewport.get())
        });
    }

    pub(super) fn end_drag(&mut self, cx: &mut Context<Self>) {
        if let Screen::Ready(study) = &mut self.screen
            && study.drag.take().is_some()
        {
            cx.notify();
        }
    }
}

mod assessment;
mod camera;
mod controls;
mod decorations;
mod film;
mod inspector;
mod shortcuts;
mod skeleton;
#[cfg(test)]
mod tests;
mod ui;

use std::{
    cell::Cell,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use gpui::{
    App, Context, FocusHandle, KeyBinding, Menu, MenuItem, MouseButton, MouseDownEvent,
    MouseMoveEvent, PathPromptOptions, Pixels, Point, RenderImage, Task, Window, point, prelude::*,
    px,
};

use camera::{Camera, Viewport};
use strata::imaging::{self, Display, Radiograph};

gpui::actions!(strata, [CloseWindow, Quit, NextControl, PreviousControl]);

const OPENING_CONTEXT: &str = "Opening";
const QUALITY_CONTEXT: &str = "Quality";
const SHORTCUTS_CONTEXT: &str = "Shortcuts";
const WINDOW_STEP: f64 = 0.01;

#[derive(Clone, Copy, PartialEq, Eq, gpui::Action)]
#[action(namespace = strata, no_json)]
enum Command {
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
enum WindowStep {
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
enum ScrollInspector {
    PageUp,
    PageDown,
}

pub fn install(cx: &mut App) {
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

enum Input {
    File(PathBuf),
    Pattern,
}

enum Job {
    Open(Input),
    Adjust(Arc<Radiograph>, Display),
}

struct Frame {
    source: Arc<Radiograph>,
    display: Display,
    texture: Arc<RenderImage>,
}

impl Job {
    fn run(self, cancel: &AtomicBool) -> Result<Frame, imaging::Error> {
        let (source, display) = match self {
            Self::Open(Input::File(path)) => (Arc::new(imaging::open(&path, cancel)?), None),
            Self::Open(Input::Pattern) => (Arc::new(Radiograph::test_pattern(cancel)?), None),
            Self::Adjust(source, display) => (source, Some(display)),
        };
        let display = display.unwrap_or(source.original());
        let pixels = source.render(display, cancel)?;
        let texture = Arc::new(RenderImage::new([image::Frame::new(pixels)]));
        Ok(Frame {
            source,
            display,
            texture,
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    WindowLevel,
    Pan,
}

#[derive(Clone, Copy)]
struct Drag {
    start: Point<Pixels>,
    camera: Camera,
    display: Display,
}

struct Study {
    frame: Frame,
    requested: Display,
    camera: Camera,
    viewport: Rc<Cell<Viewport>>,
    tool: Tool,
    drag: Option<Drag>,
    quality_panel: Option<assessment::Panel>,
    quality: assessment::State,
}

impl Study {
    fn new(frame: Frame) -> Self {
        Self {
            requested: frame.display,
            quality: assessment::State::for_image(&frame.source),
            frame,
            camera: Camera::default(),
            viewport: Rc::default(),
            tool: Tool::WindowLevel,
            drag: None,
            quality_panel: None,
        }
    }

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

    fn nudge(&mut self, step: WindowStep) {
        match self.tool {
            Tool::WindowLevel => self.step_window(step),
            Tool::Pan => self
                .camera
                .pan(step.direction().map(|d| px(d * 24.)), self.viewport.get()),
        }
    }

    fn zoom_center(&mut self, factor: f32) {
        let view = self.viewport.get();
        self.camera.zoom_at(factor, view.bounds.center(), view);
    }
}

enum Screen {
    Empty,
    // Take the selection when its worker starts. A replacement can wait
    // here while an earlier blocking read finishes.
    Opening(Option<Input>),
    Ready(Box<Study>),
    Failed(Problem),
}

impl Screen {
    fn study(&self) -> Option<&Study> {
        match self {
            Self::Ready(study) => Some(study),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum Problem {
    Image(imaging::Error),
    Selection,
    Upload,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Notice {
    Cancelled,
    PickerUnavailable,
    Motion,
}

// Cancel immediately, but keep the slot occupied until the callback. Dropping
// a task alone cannot stop synchronous work already in progress.
#[derive(Default)]
struct Worker {
    token: Option<Arc<AtomicBool>>,
}

impl Worker {
    fn busy(&self) -> bool {
        self.token.is_some()
    }

    fn start(&mut self) -> Arc<AtomicBool> {
        assert!(!self.busy(), "only one job per worker");
        let token = Arc::new(AtomicBool::new(false));
        self.token = Some(token.clone());
        token
    }

    fn cancel(&self) {
        if let Some(token) = &self.token {
            token.store(true, Ordering::Relaxed);
        }
    }

    fn finish(&mut self) -> bool {
        self.token
            .take()
            .is_some_and(|token| !token.load(Ordering::Relaxed))
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.cancel();
    }
}

pub struct Viewer {
    focus: FocusHandle,
    screen: Screen,
    inspector: inspector::Inspector,
    shortcuts: bool,
    hovered: Option<Command>,
    notice: Option<Notice>,
    picker: Option<Task<()>>,
    // Display adjustments and quality checks cancel independently.
    display: Worker,
    analysis: Worker,
}

impl Viewer {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        focus.focus(window, cx);
        // A resize or a completed load can remove the focused button.
        cx.on_focus_lost(window, |viewer, window, cx| viewer.focus.focus(window, cx))
            .detach();
        // The compositor can negotiate decorations after the first frame.
        cx.observe_window_appearance(window, |_, _, cx| cx.notify())
            .detach();
        cx.observe_button_layout_changed(window, |_, _, cx| cx.notify())
            .detach();
        Self {
            focus,
            screen: Screen::Empty,
            inspector: inspector::Inspector::new(cx),
            shortcuts: false,
            hovered: None,
            notice: None,
            picker: None,
            display: Worker::default(),
            analysis: Worker::default(),
        }
    }

    fn choose(&mut self, cx: &mut Context<Self>) {
        if self.picker.is_some() {
            return;
        }
        // Dismissing a second picker must not claim that the existing load was
        // cancelled, even if its worker finishes while the picker is open.
        let opening = matches!(self.screen, Screen::Opening(_));
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(Command::Open.label().into()),
        });
        self.picker = Some(cx.spawn(async move |this, cx| {
            let result = selection.await;
            let _ = this.update(cx, |this, cx| {
                this.picker = None;
                match result {
                    Ok(Ok(Some(paths))) if !paths.is_empty() => this.open_paths(&paths, cx),
                    Ok(Ok(_)) if opening => return,
                    Ok(Ok(_)) => this.notice = Some(Notice::Cancelled),
                    _ => this.notice = Some(Notice::PickerUnavailable),
                }
                cx.notify();
            });
        }));
    }

    fn open_paths(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        match paths {
            [path] => self.begin(Input::File(path.clone()), cx),
            _ => self.select(Screen::Failed(Problem::Selection), cx),
        }
    }

    // Only an explicit user selection supersedes an outstanding picker.
    fn select(&mut self, screen: Screen, cx: &mut Context<Self>) {
        self.picker = None;
        self.replace(screen, cx);
    }

    fn replace(&mut self, screen: Screen, cx: &mut Context<Self>) {
        self.notice = None;
        self.inspector.reset_scroll();
        self.shortcuts = false;
        self.hovered = None;
        self.display.cancel();
        self.analysis.cancel();
        if let Screen::Ready(study) = std::mem::replace(&mut self.screen, screen) {
            cx.drop_image(study.frame.texture, None);
        }
        cx.notify();
    }

    fn begin(&mut self, input: Input, cx: &mut Context<Self>) {
        self.select(Screen::Opening(Some(input)), cx);
        self.schedule(cx);
    }

    // Derive the next job from the screen. There is no separate queue of
    // settings or images to keep in sync with the latest user request.
    fn schedule(&mut self, cx: &mut Context<Self>) {
        if self.display.busy() {
            return;
        }
        let job = match &mut self.screen {
            Screen::Opening(input) => {
                let Some(input) = input.take() else { return };
                Job::Open(input)
            }
            Screen::Ready(study) if study.requested != study.frame.display => {
                Job::Adjust(study.frame.source.clone(), study.requested)
            }
            _ => return,
        };
        let cancel = self.display.start();
        let worker = cx
            .background_executor()
            .spawn(async move { job.run(&cancel) });
        cx.spawn(async move |this, cx| {
            let result = worker.await;
            let _ = this.update(cx, |viewer, cx| viewer.finish(result, cx));
        })
        .detach();
    }

    fn finish(&mut self, result: Result<Frame, imaging::Error>, cx: &mut Context<Self>) {
        // Only the running job can call finish. Its own cancellation token
        // invalidates successes and failures, even after the worker returned.
        if self.display.finish() {
            match result {
                Ok(frame) => match &mut self.screen {
                    Screen::Opening(None) => {
                        self.screen = Screen::Ready(Box::new(Study::new(frame)))
                    }
                    Screen::Ready(study) => {
                        let old = std::mem::replace(&mut study.frame, frame);
                        cx.drop_image(old.texture, None);
                    }
                    _ => {}
                },
                Err(error) => self.replace(Screen::Failed(Problem::Image(error)), cx),
            }
            cx.notify();
        }
        self.schedule(cx);
    }

    fn update_study(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut Study)) {
        let Screen::Ready(study) = &mut self.screen else {
            return;
        };
        self.notice = None;
        let previous = study.requested;
        change(study);
        if study.requested != previous {
            // A continuous drag benefits from incremental frames. A discrete
            // command (especially reset or inversion) supersedes older work.
            if study.drag.is_none() || study.requested == study.frame.display {
                self.display.cancel();
            }
            self.schedule(cx);
        }
        cx.notify();
    }

    fn edit(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut Study)) {
        self.update_study(cx, |study| {
            study.drag = None;
            change(study);
        });
    }

    fn command(&mut self, command: &Command, window: &mut Window, cx: &mut Context<Self>) {
        use Command::*;
        let opening = matches!(self.screen, Screen::Opening(_));
        // A stale action from the previous frame must not affect its replacement.
        let available = match command {
            Open | Pattern | ReduceMotion => true,
            Shortcuts => !opening,
            CloseShortcuts => self.shortcuts,
            CancelOpen => opening,
            CloseImage => !opening && !self.shortcuts,
            _ => !self.shortcuts && matches!(self.screen, Screen::Ready(_)),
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
                self.end_drag(cx);
                self.notice = None;
                let dock = self.layout(window).dock;
                let Screen::Ready(study) = &mut self.screen else {
                    return;
                };
                if *command == CloseQuality && !dock.is_quality() {
                    return;
                }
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

    fn drag_start(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        self.focus.focus(window, cx);
        self.update_study(cx, |study| {
            study.drag = Some(Drag {
                start: event.position,
                camera: study.camera,
                display: study.requested,
            });
        });
    }

    fn drag_move(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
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

    fn zoom(&mut self, factor: f32, anchor: Point<Pixels>, cx: &mut Context<Self>) {
        self.edit(cx, |study| {
            study.camera.zoom_at(factor, anchor, study.viewport.get())
        });
    }

    fn upload_failed(&mut self, id: gpui::ImageId, cx: &mut Context<Self>) {
        if matches!(&self.screen, Screen::Ready(s) if s.frame.texture.id == id) {
            self.replace(Screen::Failed(Problem::Upload), cx);
        }
    }

    fn end_drag(&mut self, cx: &mut Context<Self>) {
        if let Screen::Ready(study) = &mut self.screen
            && study.drag.take().is_some()
        {
            cx.notify();
        }
    }
}

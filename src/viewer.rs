mod camera;
mod controls;
mod decorations;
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

use crate::imaging::{self, Display, Radiograph};
use camera::{Camera, Viewport};

gpui::actions!(strata, [CloseWindow, Quit, NextControl, PreviousControl]);

#[derive(Clone, Copy, PartialEq, gpui::Action)]
#[action(namespace = strata, no_json)]
enum Command {
    Open,
    Pattern,
    Clear,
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
}

#[derive(Clone, Copy, PartialEq, gpui::Action)]
#[action(namespace = strata, no_json)]
struct Nudge(Point<f32>);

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
            ("escape", Clear),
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
        ]
        .map(|(key, command)| KeyBinding::new(key, command, None)),
    );
    cx.bind_keys([
        KeyBinding::new(close, CloseWindow, None),
        KeyBinding::new(quit, Quit, None),
        KeyBinding::new("tab", NextControl, None),
        KeyBinding::new("shift-tab", PreviousControl, None),
        KeyBinding::new("left", Nudge(point(-1., 0.)), None),
        KeyBinding::new("right", Nudge(point(1., 0.)), None),
        KeyBinding::new("up", Nudge(point(0., -1.)), None),
        KeyBinding::new("down", Nudge(point(0., 1.)), None),
    ]);
    cx.on_action(|_: &Quit, cx| cx.quit());
    cx.set_menus([
        Menu::new(crate::NAME).items([MenuItem::action(format!("Quit {}", crate::NAME), Quit)]),
        Menu::new("File").items([
            Open.menu_item(),
            Pattern.menu_item(),
            Clear.menu_item(),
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
        let display = display.unwrap_or(source.original);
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
}

impl Study {
    fn new(frame: Frame) -> Self {
        Self {
            requested: frame.display,
            frame,
            camera: Camera::default(),
            viewport: Rc::default(),
            tool: Tool::WindowLevel,
            drag: None,
        }
    }

    fn move_by(&mut self, delta: Point<Pixels>) {
        match self.tool {
            Tool::WindowLevel => {
                self.requested.window = self.frame.source.adjust_window(
                    self.requested.window,
                    delta.x.to_f64() / 300.,
                    -delta.y.to_f64() / 300.,
                );
            }
            Tool::Pan => self.camera.pan(delta, self.viewport.get()),
        }
    }

    fn nudge(&mut self, direction: Point<f32>) {
        self.drag = None;
        let step = if self.tool == Tool::Pan { 24. } else { 3. };
        self.move_by(direction.map(|d| px(d * step)));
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

#[derive(Clone, Copy)]
enum Problem {
    Image(imaging::Error),
    Selection,
    Upload,
}

pub struct Viewer {
    focus: FocusHandle,
    screen: Screen,
    notice: Option<&'static str>,
    picker: Option<Task<()>>,
    // The running worker owns this token until its UI callback. Dropping
    // a task alone cannot stop synchronous work already in progress.
    active: Option<Arc<AtomicBool>>,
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
            notice: None,
            picker: None,
            active: None,
        }
    }

    fn choose(&mut self, cx: &mut Context<Self>) {
        if self.picker.is_some() {
            return;
        }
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
                    Ok(Ok(_)) => this.notice = Some("Open cancelled"),
                    _ => this.notice = Some("Picker unavailable. Drop a local file instead."),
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

    fn cancel_work(&self) {
        if let Some(cancel) = &self.active {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    // Only an explicit user selection supersedes an outstanding picker.
    fn select(&mut self, screen: Screen, cx: &mut Context<Self>) {
        self.picker = None;
        self.replace(screen, cx);
    }

    fn replace(&mut self, screen: Screen, cx: &mut Context<Self>) {
        self.notice = None;
        self.cancel_work();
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
        if self.active.is_some() {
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
        let cancel = Arc::new(AtomicBool::new(false));
        self.active = Some(cancel.clone());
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
        if self
            .active
            .take()
            .is_some_and(|cancel| !cancel.load(Ordering::Relaxed))
        {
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
                self.cancel_work();
            }
            self.schedule(cx);
        }
        cx.notify();
    }

    fn command(&mut self, command: &Command, window: &mut Window, cx: &mut Context<Self>) {
        use Command::*;
        let apply: fn(&mut Study) = match command {
            Open => {
                self.focus.focus(window, cx);
                return self.choose(cx);
            }
            Pattern => {
                self.focus.focus(window, cx);
                return self.begin(Input::Pattern, cx);
            }
            Clear => {
                self.focus.focus(window, cx);
                let cancelled = matches!(self.screen, Screen::Opening(_));
                self.select(Screen::Empty, cx);
                if cancelled {
                    self.notice = Some("Open cancelled");
                }
                return;
            }
            WindowLevel => |s| s.tool = Tool::WindowLevel,
            Pan => |s| s.tool = Tool::Pan,
            ZoomIn => |s| s.zoom_center(1.25),
            ZoomOut => |s| s.zoom_center(0.8),
            Fit => |s| s.camera = Camera::default(),
            Actual => |s| s.camera.actual_pixels(),
            Invert => |s| s.requested.inverted ^= true,
            Original => |s| s.requested.window = s.frame.source.original.window,
            FullRange => |s| s.requested.window = s.frame.source.full_range,
            Reset => |s| {
                s.camera = Camera::default();
                s.requested = s.frame.source.original;
                s.tool = Tool::WindowLevel;
            },
        };
        self.update_study(cx, |study| {
            study.drag = None;
            apply(study);
        });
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
        self.update_study(cx, |study| {
            study.drag = None;
            study.camera.zoom_at(factor, anchor, study.viewport.get());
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

impl Drop for Viewer {
    fn drop(&mut self) {
        self.cancel_work();
    }
}

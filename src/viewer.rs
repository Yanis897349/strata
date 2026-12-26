#![warn(clippy::print_stdout, clippy::print_stderr)]

mod assessment;
mod camera;
mod controls;
mod decorations;
mod film;
mod inspector;
mod interaction;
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

use gpui::{Context, FocusHandle, PathPromptOptions, Pixels, Point, RenderImage, Task, Window};

use camera::{Camera, Viewport};
use interaction::Command;
pub(super) use interaction::install;
use strata_core::imaging::{self, Display, Radiograph};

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

pub(super) struct Viewer {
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
    analysis_revision: assessment::Revision,
}

impl Viewer {
    pub(super) fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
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
            analysis_revision: assessment::Revision::default(),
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
            let Some(this) = this.upgrade() else { return };
            this.update(cx, |this, cx| {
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
            if let Some(viewer) = this.upgrade() {
                viewer.update(cx, |viewer, cx| viewer.finish(result, cx));
            }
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

    fn upload_failed(&mut self, id: gpui::ImageId, cx: &mut Context<Self>) {
        if matches!(&self.screen, Screen::Ready(s) if s.frame.texture.id == id) {
            self.replace(Screen::Failed(Problem::Upload), cx);
        }
    }
}

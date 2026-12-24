use gpui::{Context, CursorStyle, MouseButton, Role, ScrollDelta, canvas, prelude::*, size};

use super::viewport_frame;
use crate::viewer::{Study, Tool, Viewer, Viewport};

impl Study {
    pub(super) fn viewport(&self, cx: &Context<Viewer>) -> impl IntoElement {
        let camera = self.camera;
        let source = &self.frame.source;
        let (width, height) = source.dimensions();
        let image = size(width as f32, height as f32 * source.row_aspect() as f32);
        let texture = self.frame.texture.clone();
        let viewport = self.viewport.clone();
        let viewer = cx.weak_entity();
        let pinch = cx.listener(|viewer, event: &gpui::PinchEvent, _, cx| {
            viewer.zoom(1. + event.delta, event.position, cx);
        });
        let image_canvas = canvas(
            |_, _, _| (),
            move |bounds, _, window, cx| {
                // Pinch can immediately follow a key without a mouse move.
                // In that case GPUI suppresses hover-based pinch handlers.
                window.on_mouse_event(move |event: &gpui::PinchEvent, phase, window, cx| {
                    if phase.bubble() && bounds.contains(&event.position) {
                        pinch(event, window, cx);
                    }
                });
                let view = Viewport {
                    bounds,
                    density: window.scale_factor(),
                    image,
                };
                viewport.set(view);
                let dest = camera.paint_bounds(view);
                let id = texture.id;
                // The parent clips the sprite. Passing the whole destination as
                // both bounds avoids rounding the cropped source to integer texels.
                if window
                    .paint_image(dest, dest, Default::default(), texture, 0, false)
                    .is_err()
                {
                    cx.defer(move |cx| {
                        if let Some(viewer) = viewer.upgrade() {
                            viewer.update(cx, |viewer, cx| viewer.upload_failed(id, cx));
                        }
                    });
                }
            },
        );
        let cursor = match (self.tool, &self.drag) {
            (Tool::WindowLevel, _) => CursorStyle::Crosshair,
            (Tool::Pan, None) => CursorStyle::OpenHand,
            (Tool::Pan, Some(_)) => CursorStyle::ClosedHand,
        };
        viewport_frame()
            .id("viewport")
            .debug_selector(|| "viewport".into())
            .role(Role::Image)
            .aria_label("Grayscale image")
            .cursor(cursor)
            .on_scroll(cx.listener(|viewer, event: &gpui::ScrollEvent, _, cx| {
                let steps = match event.delta {
                    ScrollDelta::Lines(lines) => lines.y * 0.15,
                    ScrollDelta::Pixels(pixels) => f32::from(pixels.y) * 0.006,
                };
                if steps != 0. {
                    viewer.zoom(steps.clamp(-1., 1.).exp(), event.position, cx);
                }
            }))
            .on_mouse_down(MouseButton::Left, cx.listener(Viewer::drag_start))
            .child(image_canvas.size_full())
    }
}

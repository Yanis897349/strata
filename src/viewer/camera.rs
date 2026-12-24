use gpui::{Bounds, Pixels, Point, Size, point, px};

/// Zoom is device pixels per source column. Fit is recomputed on every paint.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct Camera {
    pub zoom: Option<f32>,
    pan: Point<Pixels>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Viewport {
    pub bounds: Bounds<Pixels>,
    pub density: f32,
    pub image: Size<f32>,
}

impl Viewport {
    fn fit(self) -> f32 {
        let size = self.bounds.size;
        (size.width / px(self.image.width)).min(size.height / px(self.image.height)) * self.density
    }
}

impl Camera {
    fn project(self, view: Viewport) -> Bounds<Pixels> {
        let scale = self.zoom.unwrap_or_else(|| view.fit()) / view.density;
        let size = view.image.map(|v| px(v * scale));
        // Each edge can reach the center, but the image can't be lost offscreen.
        let limit = size.center();
        let pan = self.pan.clamp(&(limit * -1.), &limit);
        Bounds::centered_at(view.bounds.center() + pan, size)
    }

    pub(super) fn paint_bounds(self, view: Viewport) -> Bounds<Pixels> {
        let mut bounds = self.project(view);
        // GPUI rounds each edge half toward zero. A cropped image straddling
        // zero can lose a column at 100% if both edges fall on half pixels.
        // Keep gesture geometry continuous and snap only the painted origin.
        bounds.origin = bounds
            .origin
            .map(|p| (p * view.density).round() / view.density);
        bounds.size = bounds.size.map(|s| s.max(px(1. / view.density)));
        bounds
    }

    pub(super) fn pan(&mut self, delta: Point<Pixels>, view: Viewport) {
        let fit = view.fit();
        if !fit.is_finite() || fit <= 0. || delta == Point::default() {
            return;
        }
        self.zoom.get_or_insert(fit);
        // A density change can clamp a formerly valid offset.
        self.pan = self.project(view).center() - view.bounds.center() + delta;
        self.pan = self.project(view).center() - view.bounds.center();
    }

    pub(super) fn zoom_at(&mut self, factor: f32, anchor: Point<Pixels>, view: Viewport) {
        let fit = view.fit();
        if !factor.is_finite() || factor <= 0. || !fit.is_finite() || fit <= 0. {
            return;
        }
        let old = self.zoom.unwrap_or(fit);
        // Keep the current zoom in the valid interval after a resize. A
        // zoom-in step must never shrink an image (or vice versa).
        let min = (fit * 0.25).min(1.).min(old);
        let max = (fit * 16.).max(8.).max(old);
        let zoom = (old * factor).clamp(min, max);
        if zoom == old {
            return;
        }
        let center = self.project(view).center();
        self.zoom = Some(zoom);
        self.pan = anchor - view.bounds.center() + (center - anchor) * (zoom / old);
        self.pan = self.project(view).center() - view.bounds.center();
    }

    pub(super) fn actual_pixels(&mut self) {
        self.zoom = Some(1.);
        self.pan = point(px(0.), px(0.));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::size;

    #[test]
    fn fit_uses_pixel_aspect_and_actual_pixels_respect_screen_density() {
        let view = Viewport {
            bounds: Bounds::new(point(px(10.), px(50.)), size(px(400.), px(200.))),
            density: 2.,
            image: size(600., 400.),
        };
        let mut camera = Camera::default();
        let fitted = camera.project(view);
        assert_eq!(fitted.size, size(px(300.), px(200.)));
        assert_eq!(fitted.center(), view.bounds.center());
        camera.actual_pixels();
        let smaller = Viewport {
            bounds: view.bounds.dilate(px(-50.)),
            ..view
        };
        assert_eq!(camera.project(smaller).size, fitted.size);
        assert_eq!(Camera::default().project(smaller).size, fitted.size / 2.);
    }

    #[test]
    fn native_scale_paints_whole_pixels_even_when_centering_crops_half_a_pixel() {
        let mut camera = Camera::default();
        camera.actual_pixels();
        for density in [1., 1.25, 2.] {
            let view = Viewport {
                bounds: Bounds::new(point(px(0.), px(56.)), size(px(857.), px(671.))),
                density,
                image: size(1024., 1024.),
            };
            let bounds = camera.paint_bounds(view);
            for edge in [bounds.left(), bounds.top(), bounds.right(), bounds.bottom()] {
                let device = f32::from(edge) * density;
                assert!((device - device.round()).abs() < 0.0001);
            }
            assert_eq!(bounds.size.width * density, px(1024.));
        }
    }

    #[test]
    fn zoom_holds_cursor_location_and_pan_is_bounded() {
        let view = Viewport {
            bounds: Bounds::new(point(px(10.), px(50.)), size(px(400.), px(200.))),
            density: 2.,
            image: size(800., 400.),
        };
        let mut camera = Camera::default();
        let anchor = point(px(120.), px(80.));
        let before = camera.project(view);
        camera.zoom_at(2., anchor, view);
        assert_eq!(
            anchor - camera.project(view).origin,
            (anchor - before.origin) * 2.
        );
        camera.pan(point(px(10000.), px(10000.)), view);
        assert_eq!(camera.project(view).origin, view.bounds.center());
        let limit = camera;
        camera.zoom_at(f32::NAN, anchor, view);
        assert_eq!(camera, limit);
    }

    #[test]
    fn zooming_after_a_resize_cannot_move_in_the_opposite_direction() {
        let large = Viewport {
            bounds: Bounds::new(Point::default(), size(px(2000.), px(1500.))),
            density: 2.,
            image: size(100., 100.),
        };
        let small = Viewport {
            bounds: Bounds::new(Point::default(), size(px(400.), px(200.))),
            ..large
        };
        let mut camera = Camera::default();
        camera.zoom_at(16., large.bounds.center(), large);
        let old = camera.zoom;
        camera.zoom_at(1.25, small.bounds.center(), small);
        assert!(camera.zoom >= old);

        let mut camera = Camera::default();
        let image = size(4096., 4096.);
        let small = Viewport { image, ..small };
        let large = Viewport { image, ..large };
        camera.zoom_at(0.25, small.bounds.center(), small);
        let old = camera.zoom;
        camera.zoom_at(0.8, large.bounds.center(), large);
        assert!(camera.zoom <= old);
    }
}

//! DICOM PS3.3 C.11.2. The same interval drives display and histogram markers.
use super::{Error, Radiograph, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    Linear,
    LinearExact,
    Sigmoid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowLevel {
    width: f64,
    center: f64,
    curve: Curve,
}

impl WindowLevel {
    pub(super) fn new(center: f64, width: f64, curve: Curve) -> Result<Self> {
        if !center.is_finite()
            || !width.is_finite()
            || width <= 0.
            || (curve == Curve::Linear && width < 1.)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            width,
            center,
            curve,
        })
    }

    pub(super) fn range(min: f64, max: f64) -> Self {
        Self {
            // Put a single observed intensity at mid-gray, not at a threshold.
            width: if min == max { 2. } else { max - min + 1. },
            center: (min + max + 1.) / 2.,
            curve: Curve::Linear,
        }
    }

    pub fn width(self) -> f64 {
        self.width
    }

    pub fn center(self) -> f64 {
        self.center
    }

    pub fn curve(self) -> Curve {
        self.curve
    }

    // LINEAR uses half-sample offsets. For SIGMOID the interval describes
    // the nominal window, since the curve has no hard clipping points.
    fn interval(self) -> (f64, f64) {
        match self.curve {
            Curve::Linear => (self.center - 0.5, self.width - 1.),
            Curve::LinearExact | Curve::Sigmoid => (self.center, self.width),
        }
    }

    pub(super) fn linear_position(self, value: f64, scale: f64) -> f64 {
        let (center, span) = self.interval();
        if span == 0. {
            return f64::from(value > center) * scale;
        }
        // Scale before dividing to avoid rounding exact half-gray steps down.
        (value - center) * scale / span + scale * 0.5
    }

    pub(super) fn map(self, value: f64) -> u8 {
        let gray = match self.curve {
            Curve::Linear | Curve::LinearExact => self.linear_position(value, 255.),
            Curve::Sigmoid => 255. / (1. + (-4. * (value - self.center) / self.width).exp()),
        };
        gray.round() as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Display {
    pub window: WindowLevel,
    pub inverted: bool,
}

impl Radiograph {
    /// Edges in histogram coordinates. Values outside [0, 1] are off the plot.
    pub fn histogram_window(&self, window: WindowLevel) -> (f64, f64) {
        let (center, span) = window.interval();
        (
            self.full_range.linear_position(center - span / 2., 1.),
            self.full_range.linear_position(center + span / 2., 1.),
        )
    }

    /// Deltas are fractions of the window at the start of the gesture.
    /// The possible sample range can dwarf a narrow preset.
    pub fn adjust_window(&self, window: WindowLevel, width: f64, level: f64) -> WindowLevel {
        if !width.is_finite() || !level.is_finite() {
            return window;
        }
        let original = self.original.window;
        let range = self.full_range;
        let span = range.width.max(original.width);
        let floor = match window.curve {
            Curve::Linear => 1.,
            Curve::LinearExact | Curve::Sigmoid => original.width.min(0.001),
        };
        WindowLevel {
            width: (window.width + width * window.width).clamp(floor, span * 8.),
            center: (window.center + level * window.width).clamp(
                range.center.min(original.center) - span * 4.,
                range.center.max(original.center) + span * 4.,
            ),
            ..window
        }
    }
}

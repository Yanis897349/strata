//! Local decoding and display transforms. No UI, file history or analysis state.
mod dicom;
mod pattern;
mod raster;
mod window;

pub use window::{Curve, Display, WindowLevel};

use std::{
    fs::{self, File},
    io::Read,
    path::Path,
    sync::{
        LazyLock,
        atomic::{AtomicBool, Ordering},
    },
};

use image::RgbaImage;
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// File bounds and unsupported metadata shared with the Python pipeline.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageRules {
    pub max_bytes: u64,
    pub max_side: u32,
    pub max_pixels: u32,
    unsupported_png_profiles: Vec<String>,
}

const SPEC: &str = include_str!("../../image-rules.json");

#[expect(
    clippy::expect_used,
    reason = "The image rules are embedded and tested with the binary"
)]
pub static IMAGE_RULES: LazyLock<ImageRules> =
    LazyLock::new(|| serde_json::from_str(SPEC).expect("invalid image rules"));

/// Identify all embedded input rules before accepting bytes from the parity client.
pub fn rules_digest() -> [u8; 32] {
    Sha256::digest(SPEC.as_bytes()).into()
}

const BLOCK: usize = 64 * 1024;
pub const BINS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Read,
    TooLarge,
    Format,
    Invalid,
    TransferSyntax,
    Object,
    Frames,
    Grayscale,
    Presentation,
    AllPadding,
    Cancelled,
}

type Result<T> = std::result::Result<T, Error>;

fn check_cancel(flag: &AtomicBool) -> Result<()> {
    if flag.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Dimensions {
    width: u32,
    height: u32,
}

impl Dimensions {
    // Validate before allocating any decoded sample or frame buffers.
    fn new(width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::Invalid);
        }
        if width.max(height) > IMAGE_RULES.max_side
            || u64::from(width) * u64::from(height) > u64::from(IMAGE_RULES.max_pixels)
        {
            return Err(Error::TooLarge);
        }
        Ok(Self { width, height })
    }

    fn pixels(self) -> usize {
        (self.width * self.height) as usize
    }
}

/// Vertical pitch divided by horizontal pitch. No physical calibration.
fn row_aspect(vertical: f64, horizontal: f64) -> Result<f64> {
    let ratio = vertical / horizontal;
    if vertical <= 0. || horizontal <= 0. || !(0.01..=100.).contains(&ratio) {
        return Err(Error::Invalid);
    }
    Ok(ratio)
}

/// Read one selected file on a worker. Check for cancellation between blocks.
///
/// # Errors
/// Returns [`Error::Read`] for non-regular files, I/O failures or a changed
/// length, [`Error::TooLarge`] above the byte limit, or a [`decode`] error.
pub fn open(path: &Path, cancel: &AtomicBool) -> Result<Radiograph> {
    check_cancel(cancel)?;
    // Reject directories and special files (including FIFOs) before opening.
    if !fs::metadata(path).is_ok_and(|meta| meta.is_file()) {
        return Err(Error::Read);
    }
    let mut file = File::open(path).map_err(|_| Error::Read)?;
    let meta = file.metadata().map_err(|_| Error::Read)?;
    if !meta.is_file() {
        return Err(Error::Read);
    }
    if meta.len() > IMAGE_RULES.max_bytes {
        return Err(Error::TooLarge);
    }
    let mut bytes = vec![0; meta.len() as usize];
    for block in bytes.chunks_mut(BLOCK) {
        check_cancel(cancel)?;
        file.read_exact(block).map_err(|_| Error::Read)?;
    }
    if file.read(&mut [0]).map_err(|_| Error::Read)? != 0 {
        return Err(Error::Read);
    }
    decode(&bytes, cancel)
}

/// Decode one complete in-memory file with the same limits as the file picker.
///
/// # Errors
/// Rejects oversized, unsupported or malformed images and images with no
/// displayable samples. Cancellation returns [`Error::Cancelled`].
pub fn decode(bytes: &[u8], cancel: &AtomicBool) -> Result<Radiograph> {
    check_cancel(cancel)?;
    if bytes.len() as u64 > IMAGE_RULES.max_bytes {
        return Err(Error::TooLarge);
    }
    // A Part 10 preamble may also be valid in another format.
    if bytes.get(128..132) == Some(b"DICM") {
        dicom::decode(&bytes[132..], cancel)
    } else {
        raster::decode(bytes, cancel)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Cr,
    Dx,
    // Preserve the encoded depth even when the decoder expands packed samples.
    Png { depth: png::BitDepth },
    Jpeg,
    TestPattern,
}

#[derive(Clone, Copy)]
struct Encoding {
    bits: u16,
    signed: bool,
    mono1: bool,
    slope: f64,
    intercept: f64,
    padding: Option<(i32, i32)>,
}

impl Encoding {
    fn unsigned(bits: u16) -> Self {
        Self {
            bits,
            signed: false,
            mono1: false,
            slope: 1.,
            intercept: 0.,
            padding: None,
        }
    }

    fn stored_bounds(self) -> (i32, i32) {
        let count = 1 << self.bits;
        let min = if self.signed { -count / 2 } else { 0 };
        (min, min + count - 1)
    }

    fn stored(self, code: u16) -> i32 {
        let unsigned = i32::from(code);
        if self.signed && unsigned >= 1 << (self.bits - 1) {
            unsigned - (1 << self.bits)
        } else {
            unsigned
        }
    }

    fn rescale(self, stored: i32) -> f64 {
        f64::from(stored) * self.slope + self.intercept
    }

    // PS3.3 C.11.1 and C.11.2. An absent VOI is the identity on the
    // *possible* modality range, including when the slope is negative.
    fn identity(self) -> Result<WindowLevel> {
        let (min, max) = self.stored_bounds();
        let a = self.rescale(min);
        let b = self.rescale(max);
        // One code step must survive both the rescale and LINEAR offsets.
        if self.slope.abs() < f64::EPSILON * a.abs().max(b.abs()).max(1.) {
            return Err(Error::Invalid);
        }
        Ok(WindowLevel::range(a.min(b), a.max(b)))
    }

    fn value(self, code: u16) -> Option<f64> {
        let stored = self.stored(code);
        if self
            .padding
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&stored))
        {
            return None;
        }
        Some(self.rescale(stored))
    }
}

/// Immutable stored samples and their display transforms. Keep samples out
/// of debug output, including on failure.
pub struct Radiograph {
    source: Source,
    size: Dimensions,
    row_aspect: f64,
    original: Display,
    full_range: WindowLevel,
    histogram: [f32; BINS],
    encoding: Encoding,
    // Exactly the stored bits, before signed interpretation, rescale or VOI.
    samples: Vec<u16>,
}

impl Radiograph {
    fn from_samples(
        source: Source,
        size: Dimensions,
        row_aspect: f64,
        encoding: Encoding,
        samples: Vec<u16>,
        preset: Option<WindowLevel>,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        if samples.len() != size.pixels() {
            return Err(Error::Invalid);
        }
        let identity = encoding.identity()?;
        let mut counts = vec![0u32; 1 << encoding.bits];
        for block in samples.chunks(BLOCK) {
            check_cancel(cancel)?;
            for &code in block {
                counts[usize::from(code)] += 1;
            }
        }
        let observed = || {
            counts.iter().enumerate().filter_map(|(code, &count)| {
                if count == 0 {
                    return None;
                }
                encoding.value(code as u16).map(|value| (value, count))
            })
        };
        let (min, max) = observed().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (v, _)| {
            (lo.min(v), hi.max(v))
        });
        if min > max {
            return Err(Error::AllPadding);
        }
        let full_range = WindowLevel::range(min, max);
        let mut histogram = [0f32; BINS];
        for (value, count) in observed() {
            let index = full_range.linear_position(value, BINS as f64) as usize;
            histogram[index.min(BINS - 1)] += count as f32;
        }
        let peak = histogram.into_iter().fold(1., f32::max);
        // Compress the heights so large background peaks don't hide low bins.
        histogram.iter_mut().for_each(|v| *v = (*v / peak).sqrt());
        Ok(Self {
            source,
            size,
            row_aspect,
            encoding,
            samples,
            histogram,
            full_range,
            original: Display {
                window: preset.unwrap_or(identity),
                inverted: false,
            },
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.size.width, self.size.height)
    }

    pub fn source(&self) -> Source {
        self.source
    }

    /// Keep enough precision to distinguish adjacent 32-bit PNG densities.
    pub fn row_aspect(&self) -> f64 {
        self.row_aspect
    }

    pub fn original(&self) -> Display {
        self.original
    }

    pub fn full_range(&self) -> WindowLevel {
        self.full_range
    }

    pub fn histogram(&self) -> &[f32; BINS] {
        &self.histogram
    }

    pub(crate) fn stored_codes(&self) -> &[u16] {
        &self.samples
    }

    pub fn bits(&self) -> u16 {
        self.encoding.bits
    }

    pub fn mono1(&self) -> bool {
        self.encoding.mono1
    }

    /// Generate a 12-bit display target without reading a file.
    ///
    /// # Errors
    /// Returns [`Error::Cancelled`] if interrupted during generation or analysis.
    pub fn test_pattern(cancel: &AtomicBool) -> Result<Self> {
        pattern::generate(cancel)
    }

    /// BGRA8 for the desktop. For grayscale, RGBA and BGRA bytes coincide.
    ///
    /// # Errors
    /// Returns [`Error::Cancelled`] on interruption or [`Error::Invalid`] if
    /// the output buffer cannot represent the source dimensions.
    pub fn render(&self, display: Display, cancel: &AtomicBool) -> Result<RgbaImage> {
        check_cancel(cancel)?;
        let invert = self.encoding.mono1 ^ display.inverted;
        let palette: Vec<_> = (0..1u32 << self.bits())
            .map(|code| {
                let gray = self.encoding.value(code as u16).map_or(0, |v| {
                    let mapped = display.window.map(v);
                    if invert { 255 - mapped } else { mapped }
                });
                [gray, gray, gray, 255]
            })
            .collect();
        let mut pixels = Vec::with_capacity(self.samples.len());
        for block in self.samples.chunks(BLOCK) {
            check_cancel(cancel)?;
            pixels.extend(block.iter().map(|&code| palette[usize::from(code)]));
        }
        RgbaImage::from_raw(self.size.width, self.size.height, pixels.into_flattened())
            .ok_or(Error::Invalid)
    }
}

#[cfg(test)]
mod tests;

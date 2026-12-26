//! Adult upright PA research checks, independent of GPUI and display state.
mod runtime;
pub mod view;

use std::sync::{
    LazyLock,
    atomic::{AtomicBool, Ordering},
};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::imaging::{Radiograph, Source};

/// Identity and read limit of a self-contained ONNX file.
#[derive(Deserialize)]
pub struct Export {
    pub filename: String,
    #[serde(deserialize_with = "digest")]
    sha256: [u8; 32],
    max_model_bytes: u64,
}

fn digest<'de, D: serde::Deserializer<'de>>(input: D) -> std::result::Result<[u8; 32], D::Error> {
    let text = String::deserialize(input)?;
    if text.len() != 64
        || !text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(serde::de::Error::custom("invalid SHA-256 pin"));
    }
    let mut bytes = [0; 32];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte =
            u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(serde::de::Error::custom)?;
    }
    Ok(bytes)
}

/// The same release contract controls preprocessing, decisions and installation
/// in Python. Only the graph itself is read from the user's machine.
#[derive(Deserialize)]
pub struct Contract {
    #[serde(flatten)]
    pub export: Export,
    pub side: usize,
    pub max_aspect: [u32; 2],
    min_stddev: u64,
    lung_mean: [f32; 2],
    rib_energy: [f32; 2],
    clavicle_span: [f32; 2],
    rotation_cutoff: f32,
}

impl Contract {
    fn shape(&self) -> [usize; 4] {
        [1, 1, self.side, self.side]
    }
}

const SPEC: &str = include_str!("../../training/quality-v1.json");

#[expect(
    clippy::expect_used,
    reason = "The release contract is embedded and tested with the binary"
)]
pub static CONTRACT: LazyLock<Contract> =
    LazyLock::new(|| serde_json::from_str(SPEC).expect("invalid embedded quality contract"));

/// Identify the exact rules embedded in the binary, independent of the graph.
pub fn contract_digest() -> [u8; 32] {
    Sha256::digest(SPEC.as_bytes()).into()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Missing,
    Incompatible,
    Unsupported,
    LowContrast,
    Failed,
    Cancelled,
}

type Result<T> = std::result::Result<T, Error>;

/// A dimensionless anatomical index. It does not estimate probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measurement {
    value: f32,
    cutoff: f32,
}

impl Measurement {
    /// # Errors
    /// Returns [`Error::Failed`] unless the index is in `[0, 1]` and its cutoff
    /// is strictly between zero and one. Both must be finite.
    pub fn new(value: f32, cutoff: f32) -> Result<Self> {
        if !(0.0..=1.).contains(&value) || !(cutoff > 0. && cutoff < 1.) {
            return Err(Error::Failed);
        }
        Ok(Self { value, cutoff })
    }

    pub fn value(self) -> f32 {
        self.value
    }

    pub fn cutoff(self) -> f32 {
        self.cutoff
    }

    pub fn flagged(self) -> bool {
        self.value >= self.cutoff
    }
}

/// A missing measurement means the corresponding estimate was inconclusive.
/// Loading and execution failures never produce an assessment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Assessment {
    pub inspiration: Option<Measurement>,
    pub rotation: Option<Measurement>,
}

fn check(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// Check format and geometry only. Contrast requires [`prepare`], and the
/// viewer requires a PA screen and confirmation before estimating quality.
pub fn supports(image: &Radiograph) -> bool {
    let (width, height) = image.dimensions();
    let [major, minor] = CONTRACT.max_aspect;
    matches!(
        image.source(),
        Source::Png {
            depth: png::BitDepth::Eight
        }
    ) && image.row_aspect() == 1.
        && width.min(height) >= CONTRACT.side as u32
        && u64::from(minor) * u64::from(width.max(height))
            <= u64::from(major) * u64::from(width.min(height))
}

/// Only preparation can create a model input. Never include its samples in Debug.
pub struct Input(Vec<f32>);

impl Input {
    pub fn digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        for sample in &self.0 {
            hash.update(sample.to_le_bytes());
        }
        hash.finalize().into()
    }
}

/// V1 input. Each non-overlapping box ends at floor((i + 1) * size / 512).
/// Use integer sums and round ties up, exactly as in training/preprocess.py.
///
/// # Errors
/// Returns [`Error::Unsupported`] for an ineligible source, [`Error::LowContrast`]
/// for insufficient variation after reduction, or [`Error::Cancelled`].
pub fn prepare(image: &Radiograph, cancel: &AtomicBool) -> Result<Input> {
    check(cancel)?;
    if !supports(image) {
        return Err(Error::Unsupported);
    }
    let (w, h) = image.dimensions();
    let (w, h) = (w as usize, h as usize);
    let samples = image.stored_codes();
    let side = CONTRACT.side;
    let mut input = Vec::with_capacity(side * side);
    let (mut sum, mut squares) = (0_u64, 0_u64);
    for row in 0..side {
        check(cancel)?;
        let y = row * h / side;
        let bottom = (row + 1) * h / side;
        for col in 0..side {
            let x = col * w / side;
            let right = (col + 1) * w / side;
            let area = (bottom - y) * (right - x);
            let mut total = 0;
            for line in y..bottom {
                let codes = &samples[line * w + x..line * w + right];
                total += codes.iter().map(|&v| usize::from(v)).sum::<usize>();
            }
            let value = ((total + area / 2) / area) as u64;
            sum += value;
            squares += value * value;
            input.push(value as f32 / 255.);
        }
    }
    let n = input.len() as u64;
    if squares * n - sum * sum < (CONTRACT.min_stddev * n).pow(2) {
        return Err(Error::LowContrast);
    }
    Ok(Input(input))
}

pub struct Network(runtime::Graph<6>);

impl Network {
    /// Load only the locally installed export pinned by [`CONTRACT`].
    ///
    /// # Errors
    /// Reports a missing or incompatible model, read failure or cancellation.
    pub fn installed(cancel: &AtomicBool) -> Result<Self> {
        runtime::Graph::installed(
            &CONTRACT.export,
            "STRATA_QUALITY_MODEL",
            "measurements",
            cancel,
        )
        .map(Self)
    }

    /// # Errors
    /// Rejects incompatible shapes, failed execution, invalid measurements
    /// and cancellation without publishing an assessment.
    pub fn predict(&self, input: &Input, cancel: &AtomicBool) -> Result<Output> {
        Output::new(self.0.predict(input, cancel)?)
    }
}

/// Only the private evaluation tool consumes the full set of raw values.
pub struct Output {
    inspiration: Measurement,
    rotation: Measurement,
    lung_mean: f32,
    rib_energy: f32,
    clavicle_span: f32,
}

impl Output {
    fn new(values: [f32; 6]) -> Result<Self> {
        let [
            outside,
            lung_mean,
            rib_energy,
            asymmetry,
            clavicle_span,
            cutoff,
        ] = values;
        if !(0.0..=1.).contains(&lung_mean)
            || !(0.0..=1.).contains(&rib_energy)
            || !(-1.0..=1.).contains(&clavicle_span)
        {
            return Err(Error::Failed);
        }
        Ok(Self {
            inspiration: Measurement::new(outside, cutoff)?,
            rotation: Measurement::new(asymmetry, CONTRACT.rotation_cutoff)?,
            lung_mean,
            rib_energy,
            clavicle_span,
        })
    }

    pub fn assessment(&self) -> Assessment {
        let within = |x: f32, [low, high]: [f32; 2]| (low..=high).contains(&x);
        let masks_valid = within(self.lung_mean, CONTRACT.lung_mean)
            && within(self.rib_energy, CONTRACT.rib_energy);
        Assessment {
            inspiration: masks_valid.then_some(self.inspiration),
            rotation: within(self.clavicle_span, CONTRACT.clavicle_span).then_some(self.rotation),
        }
    }

    pub fn measurements(&self) -> [f32; 6] {
        [
            self.inspiration.value,
            self.lung_mean,
            self.rib_energy,
            self.rotation.value,
            self.clavicle_span,
            self.inspiration.cutoff,
        ]
    }
}

/// Run the confirmed check on a worker. Either estimate can be inconclusive.
///
/// # Errors
/// Propagates errors from [`prepare`], [`Network::installed`] and
/// [`Network::predict`]. Only a successful result can contain a measurement.
pub fn assess(image: &Radiograph, cancel: &AtomicBool) -> Result<Assessment> {
    let input = prepare(image, cancel)?;
    let model = Network::installed(cancel)?;
    Ok(model.predict(&input, cancel)?.assessment())
}

#[cfg(test)]
mod tests;

//! Adult upright PA research checks, independent of GPUI and display state.
use std::{
    env,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock,
        atomic::{AtomicBool, Ordering},
    },
};

use rten::{Dimension, Model, RunOptions, ThreadPool, ValueView};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::imaging::{Radiograph, Source};

/// The same release contract controls preprocessing, decisions and installation
/// in Python. Only the graph itself is read from the user's machine.
#[derive(Deserialize)]
pub struct Contract {
    pub filename: &'static str,
    sha256: &'static str,
    max_model_bytes: u64,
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

const SPEC: &str = include_str!("../training/quality-v1.json");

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
        && minor * width.max(height) <= major * width.min(height)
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
/// Use integer sums and round ties up, exactly as in training/data.py.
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

fn installed_path() -> Result<PathBuf> {
    match env::var_os("STRATA_QUALITY_MODEL") {
        Some(path) => Ok(path.into()),
        None => env::home_dir()
            .map(|home| home.join(".strata/models").join(CONTRACT.filename))
            .ok_or(Error::Missing),
    }
}

pub struct Network {
    graph: Model,
    pool: Arc<ThreadPool>,
}

impl Network {
    pub fn installed(cancel: &AtomicBool) -> Result<Self> {
        Self::load(&installed_path()?, cancel)
    }

    /// Read only an explicitly installed, trusted export. Hash the same bounded
    /// buffer passed to RTen. There is no external weights or URL resolver.
    fn load(path: &Path, cancel: &AtomicBool) -> Result<Self> {
        check(cancel)?;
        if !path.is_absolute() {
            return Err(Error::Incompatible);
        }
        #[cfg(windows)]
        if !matches!(
            path.components().next(),
            Some(std::path::Component::Prefix(p))
                if matches!(p.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_))
        ) {
            return Err(Error::Incompatible);
        }
        if !fs::symlink_metadata(path).is_ok_and(|m| m.is_file()) {
            return Err(Error::Missing);
        }
        let file = File::open(path).map_err(|_| Error::Missing)?;
        let meta = file.metadata().map_err(|_| Error::Missing)?;
        if !meta.is_file() || !(1..=CONTRACT.max_model_bytes).contains(&meta.len()) {
            return Err(Error::Incompatible);
        }
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        file.take(CONTRACT.max_model_bytes + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::Failed)?;
        check(cancel)?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect();
        if bytes.len() as u64 != meta.len() || digest != CONTRACT.sha256 {
            return Err(Error::Incompatible);
        }
        let graph = Model::load(bytes).map_err(|_| Error::Incompatible)?;
        if graph.input_ids().len() != 1
            || graph.output_ids().len() != 1
            || graph.input_shape(0).as_deref() != Some(&CONTRACT.shape().map(Dimension::Fixed))
        {
            return Err(Error::Incompatible);
        }
        Ok(Self {
            graph,
            pool: Arc::new(ThreadPool::with_num_threads(1)),
        })
    }

    /// A graph call is indivisible. Discard a cancelled result even if the
    /// kernel completed successfully.
    pub fn predict(&self, input: &Input, cancel: &AtomicBool) -> Result<Output> {
        check(cancel)?;
        let input = ValueView::from_shape(CONTRACT.shape(), &input.0).map_err(|_| Error::Failed)?;
        let opts = RunOptions::default().with_thread_pool(Some(Arc::clone(&self.pool)));
        let output = self
            .graph
            .run_one(input.into(), Some(opts))
            .map_err(|_| Error::Failed)?;
        check(cancel)?;
        let ([1, 6], values) = output
            .into_shape_vec::<f32, 2>()
            .map_err(|_| Error::Failed)?
        else {
            return Err(Error::Incompatible);
        };
        Output::new(values.try_into().map_err(|_| Error::Incompatible)?)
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

pub fn assess(image: &Radiograph, cancel: &AtomicBool) -> Result<Assessment> {
    let input = prepare(image, cancel)?;
    let model = Network::installed(cancel)?;
    Ok(model.predict(&input, cancel)?.assessment())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imaging;
    use png::{BitDepth, ColorType, Encoder};

    static ACTIVE: AtomicBool = AtomicBool::new(false);

    fn generated(width: u32, height: u32, depth: BitDepth, bytes: &[u8]) -> Radiograph {
        let mut file = Vec::new();
        let mut encoder = Encoder::new(&mut file, width, height);
        encoder.set_color(ColorType::Grayscale);
        encoder.set_depth(depth);
        encoder
            .write_header()
            .expect("header")
            .write_image_data(bytes)
            .expect("data");
        imaging::decode(&file, &ACTIVE).expect("generated frame")
    }

    #[test]
    fn uses_original_codes_and_rounds_odd_edge_boxes_half_up() {
        let mut pixels = vec![0; 513 * 513];
        pixels[..256 * 513].fill(255);
        for i in [511 * 513 + 511, 512 * 513 + 511] {
            pixels[i] = 1;
        }
        let source = generated(513, 513, BitDepth::Eight, &pixels);
        let Input(reduced) = prepare(&source, &ACTIVE).expect("valid input");
        let side = CONTRACT.side;
        assert_eq!(reduced.len(), side * side);
        assert_eq!(reduced[0], 1.);
        assert_eq!(reduced[256 * side], 0.);
        assert_eq!(reduced[side * side - 1], 1. / 255.);
        assert_eq!(
            prepare(&source, &AtomicBool::new(true)).err(),
            Some(Error::Cancelled)
        );
    }

    #[test]
    fn rejects_display_only_formats_dimensions_and_low_contrast_before_loading() {
        let packed = generated(512, 512, BitDepth::One, &vec![0xf0; 512 * 64]);
        assert_eq!(packed.bits(), 8);
        assert_eq!(assess(&packed, &ACTIVE), Err(Error::Unsupported));
        let small = generated(511, 512, BitDepth::Eight, &vec![0; 511 * 512]);
        assert!(!supports(&small));
        let wide = generated(683, 512, BitDepth::Eight, &vec![0; 683 * 512]);
        assert!(!supports(&wide));
        let flat = generated(512, 512, BitDepth::Eight, &vec![125; 512 * 512]);
        assert_eq!(assess(&flat, &ACTIVE), Err(Error::LowContrast));
        let deep = generated(512, 512, BitDepth::Sixteen, &vec![0; 512 * 512 * 2]);
        assert!(!supports(&deep));
        assert!(!supports(
            &Radiograph::test_pattern(&ACTIVE).expect("test pattern")
        ));
    }

    #[test]
    fn contrast_gate_uses_the_reduced_field_and_includes_eight_gray_levels() {
        // Opposite stripes cancel inside each two-row box even though the
        // stored samples span the full range.
        let mut pixels = vec![0; 768 * 1024];
        for pair in pixels.as_chunks_mut::<{ 768 * 2 }>().0 {
            pair[..768].fill(255);
        }
        let image = generated(768, 1024, BitDepth::Eight, &pixels);
        assert_eq!(prepare(&image, &ACTIVE).err(), Some(Error::LowContrast));

        pixels[..768 * 512].fill(120);
        pixels[768 * 512..].fill(136);
        let image = generated(768, 1024, BitDepth::Eight, &pixels);
        assert!(prepare(&image, &ACTIVE).is_ok());
    }

    #[test]
    fn png_density_is_checked_before_rounding_for_display() {
        let mut file = Vec::new();
        let mut encoder = Encoder::new(&mut file, 512, 512);
        encoder.set_color(ColorType::Grayscale);
        encoder.set_depth(BitDepth::Eight);
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: 100_000_001,
            yppu: 100_000_000,
            unit: png::Unit::Unspecified,
        }));
        encoder
            .write_header()
            .expect("header")
            .write_image_data(&vec![0; 512 * 512])
            .expect("pixels");
        let image = imaging::decode(&file, &ACTIVE).expect("valid for display");
        assert_eq!(prepare(&image, &ACTIVE).err(), Some(Error::Unsupported));
    }

    #[test]
    fn loading_requires_a_regular_bounded_file_matching_the_reviewed_digest() {
        let dir = tempfile::tempdir().expect("test folder");
        let path = dir.path().join("fixture");
        let error = || Network::load(&path, &ACTIVE).err();
        assert_eq!(
            Network::load(Path::new("relative.onnx"), &ACTIVE).err(),
            Some(Error::Incompatible)
        );
        assert_eq!(error(), Some(Error::Missing));
        assert_eq!(
            Network::load(dir.path(), &ACTIVE).err(),
            Some(Error::Missing)
        );
        fs::write(&path, b"unknown model").expect("fixture");
        assert_eq!(error(), Some(Error::Incompatible));
        assert_eq!(
            Network::load(&path, &AtomicBool::new(true)).err(),
            Some(Error::Cancelled)
        );
        #[cfg(unix)]
        {
            let alias = dir.path().join("alias");
            std::os::unix::fs::symlink(&path, &alias).expect("symlink");
            assert_eq!(Network::load(&alias, &ACTIVE).err(), Some(Error::Missing));
        }
        File::create(&path)
            .expect("sparse")
            .set_len(CONTRACT.max_model_bytes + 1)
            .expect("length");
        assert_eq!(error(), Some(Error::Incompatible));
        assert_eq!(CONTRACT.sha256.len(), 64);
        assert!(CONTRACT.sha256.bytes().all(|v| v.is_ascii_hexdigit()));
    }

    #[test]
    fn each_measurement_can_abstain_and_cutoffs_are_inclusive() {
        for (values, inspiration, rotation) in [
            ([0.5, 0.06, 0.001, 0.2, 0.04, 0.5], Some(true), Some(true)),
            ([0.4, 0.65, 0.12, 0.19, 0.32, 0.5], Some(false), Some(false)),
            ([0.4, 0.65, 0.12, 0.2, -0.02, 0.5], Some(false), None),
            ([0.4, 0.01, 0.12, 0.2, 0.1, 0.5], None, Some(true)),
            ([0.6, 0.3, 0.0, 0.2, 0.33, 0.5], None, None),
        ] {
            let assessment = Output::new(values).expect("valid output").assessment();
            assert_eq!(
                assessment.inspiration.map(Measurement::flagged),
                inspiration
            );
            assert_eq!(assessment.rotation.map(Measurement::flagged), rotation);
        }
        for i in 0..6 {
            for invalid in [f32::NAN, f32::NEG_INFINITY, 1.01] {
                let mut values = [0.25; 6];
                values[i] = invalid;
                assert_eq!(Output::new(values).err(), Some(Error::Failed));
            }
        }
    }
}

//! Development-only parity probe. The desktop never invokes a subprocess.
use std::{
    hint::black_box,
    io::{self, Read, Write},
    process::ExitCode,
    sync::atomic::AtomicBool,
    time::Instant,
};

use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use strata_core::{
    imaging::{self, IMAGE_RULES},
    quality::{self, Network, view},
};

static CANCEL: AtomicBool = AtomicBool::new(false);
const QUALITY: &[u8; 4] = b"SQA3";
const VIEW: &[u8; 4] = b"SVW1";
#[cfg(any(feature = "view-comparison", test))]
const CANDIDATE: &[u8; 4] = b"SVW2";

enum Engine {
    Quality(Network),
    View(view::Network),
}

impl Engine {
    fn load(protocol: &[u8; 4]) -> Result<Self, &'static str> {
        match protocol {
            QUALITY => Network::installed(&CANCEL).map(Self::Quality),
            VIEW => view::Network::installed(&CANCEL).map(Self::View),
            #[cfg(feature = "view-comparison")]
            CANDIDATE => return Self::candidate(std::env::var_os(view::MODEL_VARIABLE)),
            _ => return Err("Unsupported protocol version"),
        }
        .map_err(|_| "Cannot load the pinned model")
    }

    #[cfg(feature = "view-comparison")]
    fn candidate(path: Option<std::ffi::OsString>) -> Result<Self, &'static str> {
        let path = path.ok_or("The comparison needs an explicit research model path")?;
        view::Network::for_comparison(std::path::Path::new(&path), &CANCEL)
            .map(Self::View)
            .map_err(|_| "Cannot load the pinned research model")
    }

    fn response(&self, image: &imaging::Radiograph) -> Result<Vec<u8>, &'static str> {
        let tensor = match quality::prepare(image, &CANCEL) {
            Ok(input) => input,
            Err(quality::Error::LowContrast) if matches!(self, Self::View(_)) => {
                return Ok(vec![0]);
            }
            Err(_) => return Err("Unsupported input"),
        };
        let mut response = Vec::new();
        if matches!(self, Self::View(_)) {
            response.push(1);
        }
        response.extend(tensor.digest());
        match self {
            Self::Quality(model) => {
                let result = model
                    .predict(&tensor, &CANCEL)
                    .map_err(|_| "Inference failed")?;
                let assessment = result.assessment();
                for value in result.measurements() {
                    response.extend(value.to_le_bytes());
                }
                for decision in [assessment.inspiration, assessment.rotation] {
                    response.push(decision.map_or(255, |m| u8::from(m.flagged())));
                }
            }
            Self::View(model) => {
                let result = model
                    .predict(&tensor, &CANCEL)
                    .map_err(|_| "Inference failed")?;
                for value in result.probabilities() {
                    response.extend(value.to_le_bytes());
                }
                response.push(result.decision() as u8);
            }
        }
        Ok(response)
    }
}

#[test]
#[cfg(not(feature = "view-comparison"))]
fn default_probe_rejects_the_research_protocol_before_loading_a_file() {
    assert_eq!(
        Engine::load(CANDIDATE).err(),
        Some("Unsupported protocol version")
    );
}

#[test]
#[cfg(feature = "view-comparison")]
fn comparison_needs_an_explicit_absolute_model_path() {
    assert_eq!(
        Engine::candidate(None).err(),
        Some("The comparison needs an explicit research model path")
    );
    assert_eq!(
        Engine::candidate(Some("candidate.onnx".into())).err(),
        Some("Cannot load the pinned research model")
    );
}

// A redirected file also passes a terminal check. Only accept pipes on the
// POSIX hosts supported by the training pipeline.
#[cfg(unix)]
fn is_pipe(handle: impl std::os::fd::AsFd) -> bool {
    use std::os::unix::fs::FileTypeExt;
    handle
        .as_fd()
        .try_clone_to_owned()
        .map(std::fs::File::from)
        .and_then(|file| file.metadata())
        .is_ok_and(|meta| meta.file_type().is_fifo())
}

#[cfg(not(unix))]
fn is_pipe(_: impl Sized) -> bool {
    false
}

#[test]
#[cfg(unix)]
fn rejects_regular_files_in_the_parity_protocol() {
    let (read, write) = io::pipe().expect("pipe");
    assert!(is_pipe(read) && is_pipe(write));
    assert!(!is_pipe(tempfile::tempfile().expect("file")));
}

// Exchange one file at a time with Python over private pipes. No file paths,
// thumbnails, predictions or tensors are written to disk by this probe.
fn compare() -> Result<(), &'static str> {
    if !is_pipe(io::stdin()) || !is_pipe(io::stdout()) {
        return Err("Expected private evaluation pipes");
    }
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    // Check both compiled rule sets before accepting any image bytes.
    let mut version = [0; 4];
    input
        .read_exact(&mut version)
        .map_err(|_| "Missing protocol version")?;
    let model = Engine::load(&version)?;
    let mut signature = quality::contract_digest().to_vec();
    signature.extend(imaging::rules_digest());
    if let Engine::View(net) = &model {
        signature.extend(net.contract_digest());
    }
    output
        .write_all(&signature)
        .and_then(|_| output.flush())
        .map_err(|_| "Closed pipe")?;
    loop {
        let mut header = [0; 4];
        input
            .read_exact(&mut header)
            .map_err(|_| "Incomplete header")?;
        let length = u32::from_le_bytes(header);
        if length == 0 {
            return Ok(());
        }
        if u64::from(length) > IMAGE_RULES.max_bytes {
            return Err("Input exceeds viewer limits");
        }
        let mut bytes = vec![0; length as usize];
        input
            .read_exact(&mut bytes)
            .map_err(|_| "Incomplete file")?;
        let response = match imaging::decode(&bytes, &CANCEL) {
            Ok(image) => model.response(&image)?,
            // A rejected file stays in the view denominator without an inference.
            Err(imaging::Error::TooLarge) if matches!(model, Engine::View(_)) => vec![2],
            Err(_) => return Err("Decode failed"),
        };
        output
            .write_all(&response)
            .and_then(|_| output.flush())
            .map_err(|_| "Closed pipe")?;
    }
}

fn pattern(w: u32, h: u32) -> Result<imaging::Radiograph, &'static str> {
    let pixels = image::GrayImage::from_fn(w, h, |x, y| {
        image::Luma([((x / 11 + y / 7 + (x * y) % 29) % 256) as u8])
    });
    let mut file = Vec::new();
    PngEncoder::new(&mut file)
        .write_image(&pixels, w, h, ExtendedColorType::L8)
        .map_err(|_| "Fixture generation failed")?;
    imaging::decode(&file, &CANCEL).map_err(|_| "Fixture decode failed")
}

#[test]
fn odd_sized_pattern_matches_the_reference_tensor() {
    #[derive(serde::Deserialize)]
    struct Fixture {
        pattern_size: [u32; 2],
        tensor_sha256: String,
    }
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../training/quality-v1-cases.json"))
            .expect("generated reference");
    let [width, height] = fixture.pattern_size;
    let image = pattern(width, height).expect("pattern");
    let input = quality::prepare(&image, &CANCEL).expect("supported input");
    let digest: String = input.digest().iter().map(|v| format!("{v:02x}")).collect();
    assert_eq!(digest, fixture.tensor_sha256);
}

fn benchmark(protocol: &[u8; 4]) -> Result<(), &'static str> {
    let image = pattern(2788, 2446)?;
    let start = Instant::now();
    let model = Engine::load(protocol)?;
    let predict = || {
        let input = quality::prepare(&image, &CANCEL).map_err(|_| "Input failed")?;
        match &model {
            Engine::Quality(net) => {
                let scores = net
                    .predict(&input, &CANCEL)
                    .map_err(|_| "Inference failed")?;
                black_box(scores.assessment());
            }
            Engine::View(net) => {
                let scores = net
                    .predict(&input, &CANCEL)
                    .map_err(|_| "Inference failed")?;
                black_box(scores.decision());
            }
        }
        Ok::<(), &'static str>(())
    };
    predict()?;
    let cold = start.elapsed().as_secs_f64() * 1000.;
    let mut warm = [0.; 101];
    for ms in &mut warm {
        let start = Instant::now();
        predict()?;
        *ms = start.elapsed().as_secs_f64() * 1000.;
    }
    warm.sort_unstable_by(f64::total_cmp);
    println!(
        "RTen CPU, ms, batch 1, cold {cold:.2}, 101 warm median {:.2}, p95 {:.2}",
        warm[50], warm[95]
    );
    Ok(())
}

fn main() -> ExitCode {
    let command = std::env::args_os().nth(1);
    let result = match command.as_ref().and_then(|arg| arg.to_str()) {
        Some("compare") => compare(),
        Some("bench") => benchmark(QUALITY),
        Some("bench-view") => benchmark(VIEW),
        #[cfg(feature = "view-comparison")]
        Some("bench-view2") => benchmark(CANDIDATE),
        #[cfg(feature = "view-comparison")]
        _ => Err("Expected bench, bench-view, bench-view2 or compare"),
        #[cfg(not(feature = "view-comparison"))]
        _ => Err("Expected bench, bench-view or compare"),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

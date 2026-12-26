//! Offline imaging and quality checks shared by the desktop and parity probe.
//! Rendering changes display pixels only. Model eligibility always depends on
//! the original source, even when the rendered frame looks like an 8-bit PNG.
//!
//! ```
//! use std::sync::atomic::AtomicBool;
//! use strata_core::{imaging, quality};
//!
//! # fn main() -> Result<(), imaging::Error> {
//! let cancel = AtomicBool::new(false);
//! let image = imaging::Radiograph::test_pattern(&cancel)?;
//! let frame = image.render(image.original(), &cancel)?;
//! assert_eq!(frame.dimensions(), image.dimensions());
//! assert!(!quality::supports(&image));
//! # Ok(())
//! # }
//! ```
#![warn(clippy::print_stdout, clippy::print_stderr)]

mod file;
pub mod imaging;
pub mod quality;

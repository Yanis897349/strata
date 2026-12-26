//! Chest and projection screening on the same original samples as quality v1.
//! A likely PA still requires confirmation of view, age, posture and orientation.

use std::sync::{LazyLock, atomic::AtomicBool};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{Error, Export, Input, Result, prepare, runtime};
use crate::imaging::Radiograph;

const SPEC: &str = include_str!("../../../training/view-v1.json");

#[derive(Deserialize)]
pub struct Contract {
    #[serde(flatten)]
    pub export: Export,
    thresholds: Thresholds,
}

#[derive(Deserialize)]
struct Thresholds {
    chest: f32,
    other: f32,
    frontal: f32,
    lateral: f32,
    pa: f32,
    ap: f32,
}

#[expect(
    clippy::expect_used,
    reason = "The view contract is embedded and tested with the binary"
)]
pub static CONTRACT: LazyLock<Contract> =
    LazyLock::new(|| serde_json::from_str(SPEC).expect("invalid embedded view contract"));

pub fn contract_digest() -> [u8; 32] {
    Sha256::digest(SPEC.as_bytes()).into()
}

/// The numeric values are used only on the private parity pipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i8)]
pub enum Decision {
    Uncertain = -1,
    Pa = 0,
    Ap = 1,
    Lateral = 2,
    Other = 3,
}

/// Conditional scores for chest, frontal given chest, PA given frontal.
/// A confident descendant cannot override a failed or uncertain parent.
pub struct Output([f32; 3]);

impl Output {
    fn new(values: [f32; 3]) -> Result<Self> {
        if !values.iter().all(|p| (0.0..=1.0).contains(p)) {
            return Err(Error::Failed);
        }
        Ok(Self(values))
    }

    pub fn decision(&self) -> Decision {
        let t = &CONTRACT.thresholds;
        let [chest, frontal, pa] = self.0;
        if chest <= t.other {
            Decision::Other
        } else if chest < t.chest {
            Decision::Uncertain
        } else if frontal <= t.lateral {
            Decision::Lateral
        } else if frontal < t.frontal {
            Decision::Uncertain
        } else if pa >= t.pa {
            Decision::Pa
        } else if pa <= t.ap {
            Decision::Ap
        } else {
            Decision::Uncertain
        }
    }

    /// For the private comparison probe only.
    pub fn probabilities(&self) -> [f32; 3] {
        self.0
    }
}

pub struct Network(runtime::Graph<3>);

impl Network {
    /// # Errors
    /// Rejects missing, incompatible or unreadable local exports and cancellation.
    pub fn installed(cancel: &AtomicBool) -> Result<Self> {
        runtime::Graph::installed(
            &CONTRACT.export,
            "STRATA_VIEW_MODEL",
            "probabilities",
            cancel,
        )
        .map(Self)
    }

    /// # Errors
    /// Rejects invalid shapes, probabilities, execution failures and cancellation.
    pub fn predict(&self, input: &Input, cancel: &AtomicBool) -> Result<Output> {
        Output::new(self.0.predict(input, cancel)?)
    }
}

/// Screen an eligible image without loading or running the quality graph.
///
/// # Errors
/// Returns a preparation, local model, inference or cancellation error. None
/// of these failures is evidence for a particular view or non-chest image.
pub fn screen(image: &Radiograph, cancel: &AtomicBool) -> Result<Decision> {
    let input = prepare(image, cancel)?;
    let model = Network::installed(cancel)?;
    Ok(model.predict(&input, cancel)?.decision())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_score_is_validated_before_short_circuiting() {
        for i in 0..3 {
            for value in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
                let mut values = [0.; 3];
                values[i] = value;
                assert_eq!(Output::new(values).err(), Some(Error::Failed));
            }
        }
    }

    #[test]
    fn each_conditional_decision_has_an_abstention_region() {
        #[derive(Deserialize)]
        struct Cases {
            decisions: Vec<([f32; 3], i8)>,
        }
        let cases: Cases =
            serde_json::from_str(include_str!("../../../training/view-v1-cases.json"))
                .expect("generated cases");
        assert!(!cases.decisions.is_empty());
        for (scores, expected) in cases.decisions {
            let output = Output::new(scores).expect("valid probabilities");
            assert_eq!(output.decision() as i8, expected);
        }
        let t = &CONTRACT.thresholds;
        for (lo, hi) in [(t.other, t.chest), (t.lateral, t.frontal), (t.ap, t.pa)] {
            assert!(0. < lo && lo < 0.5 && 0.5 < hi && hi < 1.);
        }
        assert_eq!(CONTRACT.export.filename, "view-v1.onnx");
        assert_eq!(CONTRACT.export.max_model_bytes, 2 << 20);
    }
}

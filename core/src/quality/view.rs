//! Chest and projection screening on the same original samples as quality v1.
//! A likely PA still requires confirmation of view, age, posture and orientation.

use std::sync::{LazyLock, atomic::AtomicBool};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{Error, Export, Input, Result, prepare, runtime};
use crate::imaging::Radiograph;

/// Absolute override for desktop v1 and the required path for the research probe.
pub const MODEL_VARIABLE: &str = "STRATA_VIEW_MODEL";
const OUTPUT: &str = "probabilities";
const SPEC: &str = include_str!("../../../training/view-v1.json");
#[cfg(any(test, feature = "view-comparison"))]
const CANDIDATE_SPEC: &str = include_str!("../../../training/view2/view-v2.json");

#[derive(Deserialize)]
pub struct Contract {
    #[serde(flatten)]
    pub export: Export,
    thresholds: Thresholds,
    #[serde(skip)]
    digest: [u8; 32],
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
fn embedded(spec: &str) -> Contract {
    let mut contract: Contract =
        serde_json::from_str(spec).expect("invalid embedded view contract");
    contract.digest = Sha256::digest(spec.as_bytes()).into();
    contract
}

pub static CONTRACT: LazyLock<Contract> = LazyLock::new(|| embedded(SPEC));

#[cfg(any(test, feature = "view-comparison"))]
static CANDIDATE: LazyLock<Contract> = LazyLock::new(|| embedded(CANDIDATE_SPEC));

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
pub struct Output {
    probabilities: [f32; 3],
    decision: Decision,
}

impl Output {
    fn new(values: [f32; 3], t: &Thresholds) -> Result<Self> {
        if !values.iter().all(|p| (0.0..=1.0).contains(p)) {
            return Err(Error::Failed);
        }
        let [chest, frontal, pa] = values;
        let decision = if chest <= t.other {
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
        };
        Ok(Self {
            probabilities: values,
            decision,
        })
    }

    pub fn decision(&self) -> Decision {
        self.decision
    }

    /// For the private comparison probe only.
    pub fn probabilities(&self) -> [f32; 3] {
        self.probabilities
    }
}

pub struct Network {
    graph: runtime::Graph<3>,
    contract: &'static Contract,
}

impl Network {
    /// Load the desktop contract, including when comparison support is enabled.
    ///
    /// # Errors
    /// Rejects missing, incompatible or unreadable local exports and cancellation.
    pub fn installed(cancel: &AtomicBool) -> Result<Self> {
        let graph = runtime::Graph::installed(&CONTRACT.export, MODEL_VARIABLE, OUTPUT, cancel)?;
        Ok(Self {
            graph,
            contract: &CONTRACT,
        })
    }

    /// Load the pinned research graph only from the explicitly supplied path.
    ///
    /// # Errors
    /// Rejects missing, incompatible or unreadable local exports and cancellation.
    #[cfg(feature = "view-comparison")]
    pub fn for_comparison(path: &std::path::Path, cancel: &AtomicBool) -> Result<Self> {
        let graph = runtime::Graph::from_path(&CANDIDATE.export, path, OUTPUT, cancel)?;
        Ok(Self {
            graph,
            contract: &CANDIDATE,
        })
    }

    /// Identify the exact embedded rules used by this network on the parity pipe.
    pub fn contract_digest(&self) -> [u8; 32] {
        self.contract.digest
    }

    /// # Errors
    /// Rejects invalid shapes, probabilities, execution failures and cancellation.
    pub fn predict(&self, input: &Input, cancel: &AtomicBool) -> Result<Output> {
        Output::new(
            self.graph.predict(input, cancel)?,
            &self.contract.thresholds,
        )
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
                assert_eq!(
                    Output::new(values, &CONTRACT.thresholds).err(),
                    Some(Error::Failed)
                );
            }
        }
    }

    fn check_boundaries(contract: &Contract, fixture: &str) {
        #[derive(Deserialize)]
        struct Cases {
            decisions: Vec<([f32; 3], i8)>,
        }
        let cases: Cases = serde_json::from_str(fixture).expect("generated cases");
        assert!(!cases.decisions.is_empty());
        for (scores, expected) in cases.decisions {
            let output = Output::new(scores, &contract.thresholds).expect("valid probabilities");
            assert_eq!(output.decision() as i8, expected);
        }
        let t = &contract.thresholds;
        for (lo, hi) in [(t.other, t.chest), (t.lateral, t.frontal), (t.ap, t.pa)] {
            assert!(0. < lo && lo < 0.5 && 0.5 < hi && hi < 1.);
        }
        assert_eq!(contract.export.max_model_bytes, 2 << 20);
    }

    #[test]
    fn each_conditional_decision_has_an_abstention_region() {
        assert_eq!(CONTRACT.export.filename, "view-v1.onnx");
        check_boundaries(
            &CONTRACT,
            include_str!("../../../training/view-v1-cases.json"),
        );
    }

    #[test]
    fn the_research_pin_has_its_own_operating_point() {
        assert_eq!(CANDIDATE.export.filename, "view-v2.onnx");
        check_boundaries(
            &CANDIDATE,
            include_str!("../../../training/view2/view-v2-cases.json"),
        );
    }
}

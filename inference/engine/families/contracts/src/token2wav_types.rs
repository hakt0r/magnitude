//! token2wav synthesis component description data types.

use serde::{Deserialize, Serialize};

/// The MiniCPM-o 5.5 token2wav component: a Conformer encoder, flow-matching
/// estimator and causal HiFT vocoder that turn audio codec tokens into speech.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Token2WavDescription {
    pub encoder_architecture: String,
    pub flow_architecture: String,
    pub extra_architecture: Option<String>,
    pub hift_architecture: String,
    pub prompt_architecture: String,
}

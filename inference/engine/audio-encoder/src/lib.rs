//! Correctness-first pure-Rust CPU encoder for the MiniCPM-o 5.5 Whisper-medium
//! audio input path: mel -> conv stem -> 24-layer Whisper encoder -> projector -> AvgPool1d(5, 5).
//! `AudioEncoder::open` widens and keeps all weights as f32 (~1.2 GB resident).

mod attention;
mod conv;
mod decode;
mod encoder;
mod error;
mod layout;
mod ops;
mod streaming;
mod weights;

#[cfg(test)]
mod tests;

pub use attention::EncoderCache;
pub use encoder::{AudioEncoder, EncodingStages};
pub use error::Error;
pub use layout::EncoderDims;
pub use magnitude_artifacts::Mel;
pub use streaming::{StreamingAudioEncoder, StreamingState, StreamingUnit};

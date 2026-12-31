//! Ordered native Whisper audio encoder: the audio program
//! (`operators::audio`) enqueued over one mel class, one graph per exact
//! mel-frame class.

mod draft;
mod execute;
mod graphs;
mod numbers;

pub use execute::NativeAudioProgram;
pub use graphs::PreparedAudioGraphs;
pub(crate) use graphs::audio_frame_classes;

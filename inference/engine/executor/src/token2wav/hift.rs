//! Causal HiFT vocoder graphs and streaming state: the F0 predictor
//! (`causal_vocoder/f0_predictor.py`), the NSF source
//! (`bounded_vocoder.py::_source`), the causal decoder
//! (`causal_vocoder/generator.py::CausalHiFTGenerator.decode`) and the
//! bounded streaming state (`bounded_vocoder.py::BoundedVocoder`).

mod decode;
mod decode_kernels;
mod f0;
mod source;
mod stream;

pub(crate) use decode::DecodeGraph;
pub(crate) use f0::F0Graph;
pub(crate) use source::SourceGraph;
pub(crate) use stream::HiftStream;

pub(crate) const HIFT_SAMPLE_RATE: usize = 24_000;
pub(crate) const HIFT_HOP: usize = 480;
pub(crate) const HIFT_BLOCK_FRAMES: usize = 16;
pub(crate) const F0_FRAMES: u64 = 27;
pub(crate) const SOURCE_SAMPLES: u64 = HIFT_BLOCK_FRAMES as u64 * HIFT_HOP as u64;
pub(crate) const DECODE_FEATURES: u64 = 52;
pub(crate) const DECODE_SAMPLES: u64 = DECODE_FEATURES * HIFT_HOP as u64;
pub(crate) const STFT_FRAMES: u64 = DECODE_SAMPLES / 4 + 1;
pub(crate) const POST_FRAMES: u64 = STFT_FRAMES;
pub(crate) const MEL_CHANNELS: u64 = 80;
pub(crate) const F0_LEFT: usize = 8;
pub(crate) const F0_RIGHT: usize = 3;
pub(crate) const DECODER_RIGHT: usize = 5;
pub(crate) const HISTORY_FRAMES: usize = 31;

pub(crate) struct HiftGraphs {
    pub(crate) f0: F0Graph,
    pub(crate) source: SourceGraph,
    pub(crate) decode: DecodeGraph,
}

//! Correctness-first CPU decoder for the MiniCPM-o 5.5 token2wav speech
//! pipeline: Conformer encoder, flow-matching DiT, and causal HiFT vocoder.
//!
//! The implementation is a straight port of the validated Python oracle
//! (`token2wav_ref.py`) over the GGUF weight components, intended as the
//! reference path and API contract for a later GPU/Seismic implementation.
//!
//! # Precision notes
//!
//! - All weights are loaded from GGUF F32/F16/BF16/F64 into `f32`; weight_norm
//!   is already folded in the GGUF files.
//! - F0 prediction runs entirely in `f64` (as the reference does), and the
//!   streaming harmonic oscillator keeps its phase accumulator in `f64`
//!   modulo 1. The non-streaming full-source path intentionally reproduces the
//!   reference's `f32` phase arithmetic (sample-and-hold per mel frame) so the
//!   golden waveform matches.
//! - Random tables (`torch.rand`/`torch.randn` with fixed seeds) are generated
//!   with a PyTorch-compatible MT19937 stream (`rng.rs`): uniform floats use
//!   the low 24 bits divided by 2^24, normals use the 16-wide Box-Muller block
//!   fill.
//!
//! # GPU / Seismic portability
//!
//! The public API is weight-agnostic: [`Token2Wav::open`] loads host `f32`
//! weights, and [`Token2Wav::synthesize`], [`Token2Wav::synthesize_mel`],
//! [`Session`] and the per-stage [`CausalHiFT::f0_predict`],
//! [`CausalHiFT::source_from_f0`], [`CausalHiFT::decode`] entry points are the
//! contract. A GPU or Seismic backend can replace the tensor
//! storage and kernel calls behind these methods while preserving:
//! - the streaming cache layouts in [`cache`] (`conformer_cnn_cache`,
//!   `conformer_att_cache`, `estimator_cnn_cache`, `estimator_att_cache`),
//! - the 5-step prompt cache / CFG 0.7 / cosine Euler schedule,
//! - `f64` F0 and streaming phase precision, and
//! - the deterministic RNG streams seeded by [`Token2WavConfig`].

mod cache;
mod conformer;
mod conformer_layer;
mod dit;
mod error;
mod extra;
mod flow;
mod hift;
mod hift_stream;
mod hift_weights;
mod ops;
mod policy;
mod rng;
mod stft;
mod tensor;

#[cfg(test)]
mod tests;

use std::path::Path;

pub use cache::{ConformerAttCache, ConformerCnnCache, DiTAttCache, DiTCnnCache, PromptCache};
pub use error::Error;
pub use hift::CausalHiFT;
pub use hift_stream::StreamingHiFT;
pub use policy::{
    Session, SessionState, T2WPolicy, PRE_LOOKAHEAD_LEN, SOURCE_CACHE_LEN, T2W_CHUNK_SIZE,
    T2W_SILENCE_TOKEN,
};

use conformer::ConformerEncoder;
use extra::FlowExtra;
use flow::FlowMatcher;
use tensor::GgufReader;

pub const SAMPLE_RATE: usize = 24_000;
pub const MEL_FRAMES_PER_TOKEN: usize = 2;
pub const HOP_SAMPLES: usize = 480;
pub const N_TIMESTEPS: usize = 5;
const MEL_CHANNELS: usize = 80;

#[derive(Clone, Debug)]
pub struct Token2WavConfig {
    pub hift_seed: u64,
    pub flow_noise_seed: u64,
    pub n_timesteps: usize,
}

impl Default for Token2WavConfig {
    fn default() -> Self {
        Self {
            hift_seed: 0,
            flow_noise_seed: 0,
            n_timesteps: N_TIMESTEPS,
        }
    }
}

pub struct Token2Wav {
    encoder: ConformerEncoder,
    flow: FlowMatcher,
    extra: FlowExtra,
    hift: CausalHiFT,
    prompt: PromptCache,
    config: Token2WavConfig,
}

impl Token2Wav {
    /// Opens the five GGUF components under `dir`:
    /// `encoder.gguf`, `flow_matching.gguf`, `flow_extra.gguf`,
    /// `causal_hift.gguf`, `prompt_cache.gguf`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with_config(dir, Token2WavConfig::default())
    }

    pub fn open_with_config(dir: impl AsRef<Path>, config: Token2WavConfig) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let encoder_reader = GgufReader::open(dir.join("encoder.gguf"))?;
        let encoder = ConformerEncoder::load(&encoder_reader)?;
        drop(encoder_reader);
        let flow_reader = GgufReader::open(dir.join("flow_matching.gguf"))?;
        let flow = FlowMatcher::load(&flow_reader, config.flow_noise_seed)?;
        drop(flow_reader);
        let extra_reader = GgufReader::open(dir.join("flow_extra.gguf"))?;
        let extra = FlowExtra::load(&extra_reader)?;
        drop(extra_reader);
        let hift_reader = GgufReader::open(dir.join("causal_hift.gguf"))?;
        let hift = CausalHiFT::load(&hift_reader)?;
        drop(hift_reader);
        let prompt_reader = GgufReader::open(dir.join("prompt_cache.gguf"))?;
        let prompt = cache::load_prompt_cache(&prompt_reader)?;
        drop(prompt_reader);
        if prompt.n_timesteps != config.n_timesteps {
            return Err(Error::Invalid(format!(
                "prompt cache has {} Euler steps, config requests {}",
                prompt.n_timesteps, config.n_timesteps
            )));
        }
        Ok(Self {
            encoder,
            flow,
            extra,
            hift,
            prompt,
            config,
        })
    }

    pub fn config(&self) -> &Token2WavConfig {
        &self.config
    }

    pub fn prompt_cache(&self) -> &PromptCache {
        &self.prompt
    }

    /// Runs encoder + flow matching for one final chunk of `tokens` against
    /// the default-voice prompt cache. Returns channel-major mel `[80][2*tokens]`.
    pub fn synthesize_mel(&self, tokens: &[u32]) -> Result<(Vec<f32>, usize), Error> {
        if tokens.is_empty() {
            return Err(Error::Invalid("token sequence is empty".into()));
        }
        let tok_emb = self.extra.embed_tokens(tokens)?;
        let (h, _cnn, _att) = self.encoder.forward_chunk(
            &tok_emb,
            tokens.len(),
            true,
            Some(&self.prompt.conformer_cnn),
            Some(&self.prompt.conformer_att),
        )?;
        let t_mel = h.len() / 512;
        let mu = self.extra.project_encoder(&h, t_mel);
        let spks = self.extra.project_speaker(&self.prompt.spk);
        let cond = vec![0.0f32; MEL_CHANNELS * t_mel];
        let (mel, _ecnn, _eatt) = self.flow.forward_chunk(
            &mu,
            &spks,
            &cond,
            self.config.n_timesteps,
            &self.prompt.estimator_cnn,
            &self.prompt.estimator_att,
        )?;
        Ok((mel, t_mel))
    }

    /// Full causal vocoder over a channel-major mel `[80][mel_frames]`.
    pub fn vocode_mel(&self, mel: &[f32], mel_frames: usize) -> Result<Vec<f32>, Error> {
        let expected = mel_frames
            .checked_mul(MEL_CHANNELS)
            .ok_or_else(|| Error::Invalid("mel frame count overflow".into()))?;
        if mel.len() != expected {
            return Err(Error::Invalid(format!(
                "mel has {} values, expected {expected} for {mel_frames} frames",
                mel.len()
            )));
        }
        self.hift
            .inference_full(mel, mel_frames, self.config.hift_seed)
    }

    /// Complete deterministic default-voice synthesis: prompt cache final
    /// chunk through flow matching, then causal HiFT full vocoding, returning
    /// 24 kHz mono `f32` clamped to +/-0.99.
    pub fn synthesize(&self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        let (mel, t_mel) = self.synthesize_mel(tokens)?;
        self.vocode_mel(&mel, t_mel)
    }

    pub fn synthesize_pcm16(&self, tokens: &[u32]) -> Result<Vec<i16>, Error> {
        let audio = self.synthesize(tokens)?;
        Ok(to_pcm16(&audio))
    }

    pub fn new_session(&self) -> Result<Session<'_>, Error> {
        Session::new(self, T2WPolicy::default())
    }

    pub fn new_session_with_policy(&self, policy: T2WPolicy) -> Result<Session<'_>, Error> {
        Session::new(self, policy)
    }

    /// An owned streaming session state for callers that hold the model and
    /// the state beside each other.
    pub fn new_session_state(&self) -> Result<SessionState, Error> {
        self.new_session_state_with_policy(T2WPolicy::default())
    }

    pub fn new_session_state_with_policy(&self, policy: T2WPolicy) -> Result<SessionState, Error> {
        SessionState::new(self, policy)
    }
}

pub fn to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0) as i16)
        .collect()
}

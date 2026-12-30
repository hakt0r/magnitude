use crate::cache::{ConformerAttCache, ConformerCnnCache, DiTAttCache, DiTCnnCache};
use crate::error::Error;
use crate::hift::SAMPLE_RATE;
use crate::hift_stream::StreamingHiFT;
use crate::Token2Wav;

pub const T2W_SILENCE_TOKEN: u32 = 4218;
pub const T2W_CHUNK_SIZE: usize = 25;
pub const PRE_LOOKAHEAD_LEN: usize = 3;
pub const SOURCE_CACHE_LEN: usize = 8 * 480;
const MEL_CHANNELS: usize = 80;
const HIFT_HISTORY_FRAMES: usize = 100;
const HIFT_BLOCK_FRAMES: usize = 16;

#[derive(Clone, Debug)]
pub struct T2WPolicy {
    pub silence_prefix: usize,
    pub mel_flat_prefix: bool,
    pub mel_flat_frames: usize,
    pub seam_notch_half_ms: f64,
    pub first_flush_min: Option<usize>,
    pub short_turn_pad_to: usize,
    pub left_pad_non_final_to_1s: bool,
    pub flush_empty_final_chunk: bool,
}

impl Default for T2WPolicy {
    fn default() -> Self {
        Self {
            silence_prefix: 3,
            mel_flat_prefix: true,
            mel_flat_frames: 2,
            seam_notch_half_ms: 30.0,
            first_flush_min: Some(10),
            short_turn_pad_to: 8,
            left_pad_non_final_to_1s: true,
            flush_empty_final_chunk: true,
        }
    }
}

impl T2WPolicy {
    fn floor_budget(&self) -> usize {
        if !self.mel_flat_prefix {
            return 0;
        }
        let frames = if self.mel_flat_frames == 0 {
            2 * self.silence_prefix
        } else {
            self.mel_flat_frames
        };
        frames.min(2 * self.silence_prefix)
    }

    fn notch_spec(&self) -> Option<(f64, f64)> {
        if self.silence_prefix == 0 || self.seam_notch_half_ms <= 0.0 {
            return None;
        }
        Some((
            (2 * self.silence_prefix) as f64,
            self.seam_notch_half_ms * 24.0 / 480.0,
        ))
    }

    fn validate(&self) -> Result<(), Error> {
        if !self.seam_notch_half_ms.is_finite() || self.seam_notch_half_ms < 0.0 {
            return Err(Error::Invalid(format!(
                "seam_notch_half_ms ({}) must be finite and non-negative",
                self.seam_notch_half_ms
            )));
        }
        let prefix_ms = self.silence_prefix as f64 * 40.0;
        if self.silence_prefix > 0 && self.seam_notch_half_ms > prefix_ms {
            return Err(Error::Invalid(format!(
                "seam_notch_half_ms ({}) exceeds silence prefix ({} ms)",
                self.seam_notch_half_ms, prefix_ms
            )));
        }
        if let Some(min) = self.first_flush_min {
            if min <= PRE_LOOKAHEAD_LEN {
                return Err(Error::Invalid(format!(
                    "first_flush_min ({min}) must exceed token lookahead ({PRE_LOOKAHEAD_LEN})"
                )));
            }
        }
        Ok(())
    }
}

/// Owned streaming token2wav state, separated from the borrowed model so a
/// caller can hold both without a self-reference.
pub struct SessionState {
    policy: T2WPolicy,
    tokens: Vec<u32>,
    conformer_cnn: ConformerCnnCache,
    conformer_att: ConformerAttCache,
    estimator_cnn: DiTCnnCache,
    estimator_att: DiTAttCache,
    hift_stream: StreamingHiFT,
    first_chunk: bool,
    gate_pos: usize,
    floor_left: usize,
    notch: Option<(f64, f64)>,
    turn_flushed: bool,
    prompt_frames: usize,
}

impl SessionState {
    pub(crate) fn new(model: &Token2Wav, policy: T2WPolicy) -> Result<Self, Error> {
        policy.validate()?;
        let mut state = Self {
            policy,
            tokens: Vec::new(),
            conformer_cnn: ConformerCnnCache::zeros(),
            conformer_att: ConformerAttCache {
                t: 0,
                data: Vec::new(),
            },
            estimator_cnn: DiTCnnCache::new_zero(0, 0),
            estimator_att: DiTAttCache::new_zero(0, 0, 0),
            hift_stream: StreamingHiFT::new(HIFT_BLOCK_FRAMES, model.config.hift_seed),
            first_chunk: true,
            gate_pos: 0,
            floor_left: 0,
            notch: None,
            turn_flushed: false,
            prompt_frames: model.prompt.estimator_att.t,
        };
        state.reset_turn(model);
        Ok(state)
    }

    pub fn reset_turn(&mut self, model: &Token2Wav) {
        self.tokens = vec![T2W_SILENCE_TOKEN; self.policy.silence_prefix];
        self.conformer_cnn = model.prompt.conformer_cnn.clone();
        self.conformer_att = model.prompt.conformer_att.clone();
        self.estimator_cnn = model.prompt.estimator_cnn.clone();
        self.estimator_att = model.prompt.estimator_att.clone();
        self.hift_stream.reset();
        self.first_chunk = true;
        self.gate_pos = 0;
        self.floor_left = self.policy.floor_budget();
        self.notch = self.policy.notch_spec();
        self.turn_flushed = false;
    }

    pub fn push_tokens(
        &mut self,
        model: &Token2Wav,
        new_tokens: &[u32],
        end_of_utterance: bool,
    ) -> Result<Vec<f32>, Error> {
        self.push_tokens_with(model, new_tokens, end_of_utterance, false, &[])
    }

    pub fn finish(&mut self, model: &Token2Wav) -> Result<Vec<f32>, Error> {
        self.push_tokens_with(model, &[], true, false, &[])
    }

    pub fn push_tokens_with(
        &mut self,
        model: &Token2Wav,
        new_tokens: &[u32],
        is_last_chunk: bool,
        force_flush: bool,
        chunk_terminators: &[u32],
    ) -> Result<Vec<f32>, Error> {
        self.tokens.extend_from_slice(new_tokens);
        let has_chunk_eos = !chunk_terminators.is_empty()
            && new_tokens
                .iter()
                .any(|token| chunk_terminators.contains(token));
        let mut pcm: Vec<i16> = Vec::new();
        if self.policy.first_flush_min.is_some() && (has_chunk_eos || force_flush) {
            let min_flush = self.policy.first_flush_min.unwrap_or(0);
            while self.tokens.len() >= min_flush {
                let count = (T2W_CHUNK_SIZE + PRE_LOOKAHEAD_LEN).min(self.tokens.len());
                let chunk = self.tokens[..count].to_vec();
                self.call_stream(model, &chunk, false, &mut pcm)?;
                let step = T2W_CHUNK_SIZE.min(count.saturating_sub(PRE_LOOKAHEAD_LEN));
                self.tokens.drain(0..step);
                self.turn_flushed = true;
            }
        } else {
            while self.tokens.len() >= T2W_CHUNK_SIZE + PRE_LOOKAHEAD_LEN {
                let chunk = self.tokens[..T2W_CHUNK_SIZE + PRE_LOOKAHEAD_LEN].to_vec();
                self.call_stream(model, &chunk, false, &mut pcm)?;
                self.tokens.drain(0..T2W_CHUNK_SIZE);
                self.turn_flushed = true;
            }
        }
        if is_last_chunk {
            let pad_to = self.policy.short_turn_pad_to;
            if pad_to > 0 && !self.turn_flushed && self.tokens.len() < pad_to {
                self.tokens.resize(pad_to, T2W_SILENCE_TOKEN);
            }
            if !self.tokens.is_empty() || self.policy.flush_empty_final_chunk {
                let chunk = self.tokens.clone();
                self.call_stream(model, &chunk, true, &mut pcm)?;
                self.tokens.clear();
            }
            self.turn_flushed = true;
        }
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        let mut audio: Vec<f32> = pcm.iter().map(|&v| f32::from(v) / 32768.0).collect();
        if self.policy.left_pad_non_final_to_1s && !is_last_chunk && audio.len() < SAMPLE_RATE {
            let pad = SAMPLE_RATE - audio.len();
            let mut padded = vec![0.0f32; pad];
            padded.extend_from_slice(&audio);
            audio = padded;
        }
        Ok(audio)
    }

    fn call_stream(
        &mut self,
        model: &Token2Wav,
        tokens: &[u32],
        last_chunk: bool,
        pcm: &mut Vec<i16>,
    ) -> Result<(), Error> {
        let count = tokens.len();
        if !last_chunk && count <= PRE_LOOKAHEAD_LEN {
            return Err(Error::Invalid(
                "non-final chunk requires fresh tokens plus three lookahead tokens".into(),
            ));
        }
        let (mut chunk_mel, mel_frames) = if count > 0 {
            let tok_emb = model.extra.embed_tokens(tokens)?;
            let (h, cnn, att) = model.encoder.forward_chunk(
                &tok_emb,
                count,
                last_chunk,
                Some(&self.conformer_cnn),
                Some(&self.conformer_att),
            )?;
            self.conformer_cnn = cnn;
            self.conformer_att = att;
            let t_mel = h.len() / 512;
            let mu = model.extra.project_encoder(&h, t_mel);
            let spks = model.extra.project_speaker(&model.prompt.spk);
            let cond = vec![0.0f32; MEL_CHANNELS * t_mel];
            let (mel, e_cnn, e_att) = model.flow.forward_chunk(
                &mu,
                &spks,
                &cond,
                model.config.n_timesteps,
                &self.estimator_cnn,
                &self.estimator_att,
            )?;
            self.estimator_cnn = e_cnn;
            self.estimator_att = e_att;
            self.estimator_att
                .trim(self.prompt_frames, HIFT_HISTORY_FRAMES);
            self.conformer_att
                .trim(self.prompt_frames, HIFT_HISTORY_FRAMES);
            (mel, t_mel)
        } else {
            (Vec::new(), 0)
        };
        self.apply_mel_floor(&mut chunk_mel, mel_frames);
        let was_first = self.first_chunk;
        let mut speech =
            self.hift_stream
                .stream(&model.hift, &chunk_mel, mel_frames, last_chunk)?;
        if !speech.is_empty() && was_first {
            self.first_chunk = false;
            if !last_chunk {
                let mut padded = vec![0.0f32; SOURCE_CACHE_LEN];
                padded.extend_from_slice(&speech);
                speech = padded;
            }
        }
        if let Some((centre_frames, half_frames)) = self.notch {
            let n = speech.len();
            if n > 0 {
                let produced = if was_first
                    && !last_chunk
                    && n > SOURCE_CACHE_LEN
                    && speech[..SOURCE_CACHE_LEN].iter().all(|&v| v == 0.0)
                {
                    n - SOURCE_CACHE_LEN
                } else {
                    n
                };
                if produced > 0 {
                    let before = self.gate_pos;
                    self.gate_pos += produced;
                    let centre = centre_frames * 480.0;
                    let half = half_frames * 480.0;
                    if half > 0.0
                        && !((before as f64) >= centre + half
                            || ((before + produced) as f64) <= centre - half)
                    {
                        let start = n - produced;
                        for i in 0..produced {
                            let pos = (before + i) as f64;
                            let norm = ((pos - centre).abs() / half).clamp(0.0, 1.0);
                            let gain = 0.5 - 0.5 * (std::f64::consts::PI * norm).cos();
                            speech[start + i] *= gain as f32;
                        }
                    }
                }
            }
        }
        for &v in speech.iter() {
            let clipped = v.clamp(-1.0, 1.0);
            pcm.push((clipped * 32767.0) as i16);
        }
        Ok(())
    }

    fn apply_mel_floor(&mut self, mel: &mut [f32], frames: usize) {
        if self.floor_left == 0 || frames == 0 {
            return;
        }
        let use_frames = self.floor_left.min(frames);
        for c in 0..MEL_CHANNELS {
            let row = &mut mel[c * frames..(c + 1) * frames];
            let mut min = f32::INFINITY;
            for &v in row.iter() {
                if v < min {
                    min = v;
                }
            }
            row[..use_frames].fill(min);
        }
        self.floor_left -= use_frames;
    }
}

pub struct Session<'a> {
    model: &'a Token2Wav,
    state: SessionState,
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Token2Wav, policy: T2WPolicy) -> Result<Self, Error> {
        Ok(Self {
            model,
            state: SessionState::new(model, policy)?,
        })
    }

    pub fn reset_turn(&mut self) {
        self.state.reset_turn(self.model);
    }

    pub fn push_tokens(
        &mut self,
        new_tokens: &[u32],
        end_of_utterance: bool,
    ) -> Result<Vec<f32>, Error> {
        self.state
            .push_tokens(self.model, new_tokens, end_of_utterance)
    }

    pub fn finish(&mut self) -> Result<Vec<f32>, Error> {
        self.state.finish(self.model)
    }

    pub fn push_tokens_with(
        &mut self,
        new_tokens: &[u32],
        is_last_chunk: bool,
        force_flush: bool,
        chunk_terminators: &[u32],
    ) -> Result<Vec<f32>, Error> {
        self.state.push_tokens_with(
            self.model,
            new_tokens,
            is_last_chunk,
            force_flush,
            chunk_terminators,
        )
    }
}

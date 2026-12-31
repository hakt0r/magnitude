//! Streaming policy and session state for token2wav: the official
//! `token2wav.py` chunking, mel floor, waveform notch and cache trimming,
//! driving the Seismic encoder, flow and HiFT graphs.

use super::encoder::EncoderGraph;
use super::flow::{EulerGraph, FlowGraph, SpeakerGraph, FLOW_FRAMES, MEL_DIM as FLOW_MEL_DIM};
use super::hift::{DecodeGraph, F0Graph, HiftGraphs, HiftStream, SourceGraph, HIFT_SAMPLE_RATE};
use super::rng::torch_randn_1d;
use super::state::{build_caches, load_prompt, Caches, PromptTensors};
use super::weights::{Token2WavArtifacts, WeightBank};
use seismic::{Charges, Device};
use std::time::Instant;

pub(crate) const T2W_SILENCE_TOKEN: u32 = 4218;
pub(crate) const T2W_CHUNK_SIZE: usize = 25;
pub(crate) const PRE_LOOKAHEAD_LEN: usize = 3;
pub(crate) const SOURCE_CACHE_LEN: usize = 8 * 480;
const MEL_CHANNELS: usize = 80;
const CONFORMER_TAIL_FRAMES: usize = 100;
const TOKEN_TAIL_FRAMES: usize = 50;
const RING_CAPACITY: usize = 256;
const FLOW_RING_CAPACITY: usize = 384;
const FLOW_STEPS: usize = 5;
const FLOW_NOISE_FRAMES: usize = 50 * 600;
const ENCODER_GEOMETRY_VALID_TOKENS: usize = 9;
const ENCODER_GEOMETRY_VALID_MEL: usize = 10;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Token2WavConfig {
    pub(crate) hift_seed: u64,
    pub(crate) flow_noise_seed: u64,
    pub(crate) duplex_flush: bool,
}

impl Default for Token2WavConfig {
    fn default() -> Self {
        Self {
            hift_seed: 0,
            flow_noise_seed: 0,
            duplex_flush: false,
        }
    }
}

impl Token2WavConfig {
    /// The duplex runtime's flush policy: no first-flush minimum, no short-turn
    /// padding, no non-final one-second padding and no empty final flush.
    pub(crate) fn duplex() -> Self {
        Self {
            duplex_flush: true,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Policy {
    silence_prefix: usize,
    mel_flat_prefix: bool,
    mel_flat_frames: usize,
    seam_notch_half_ms: f64,
    first_flush_min: Option<usize>,
    short_turn_pad_to: usize,
    left_pad_non_final_to_1s: bool,
    flush_empty_final_chunk: bool,
}

impl Default for Policy {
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

impl Policy {
    fn duplex() -> Self {
        Self {
            first_flush_min: None,
            short_turn_pad_to: 0,
            left_pad_non_final_to_1s: false,
            flush_empty_final_chunk: false,
            ..Self::default()
        }
    }
}

impl Policy {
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
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Token2WavTimings {
    pub encoder_ms: f64,
    pub flow_ms: f64,
    pub hift_ms: f64,
}

pub(crate) struct Token2WavEngine {
    charges: Charges,
    caches: Caches,
    encoder: EncoderGraph,
    flow: FlowGraph,
    euler: EulerGraph,
    hifts: HiftGraphs,
    hift: HiftStream,
    spks: Vec<f32>,
    config: Token2WavConfig,
    policy: Policy,
    flow_noise: Vec<f32>,
    tokens: Vec<u32>,
    encoder_parity: i32,
    token_tail_start: i32,
    token_tail_count: i32,
    mel_tail_start: i32,
    mel_tail_count: i32,
    flow_parity: i32,
    flow_ring_start: i32,
    flow_n_before: i32,
    first_chunk: bool,
    gate_pos: usize,
    floor_left: usize,
    notch: Option<(f64, f64)>,
    turn_flushed: bool,
    timings: Token2WavTimings,
}

impl Token2WavEngine {
    pub(crate) fn open(
        device: &Device,
        charges: &Charges,
        artifacts: &Token2WavArtifacts<'_>,
        config: Token2WavConfig,
    ) -> Result<Self, String> {
        let bank = WeightBank::load(artifacts, charges).map_err(|e| format!("weights: {e}"))?;
        let prompt = load_prompt(artifacts.prompt, charges).map_err(|e| format!("prompt: {e}"))?;
        let caches = build_caches(artifacts.prompt, charges).map_err(|e| format!("caches: {e}"))?;
        let encoder = EncoderGraph::build(device, &bank, &prompt, &caches, charges)
            .map_err(|e| format!("encoder: {e}"))?;
        let flow = FlowGraph::build(device, &bank, &prompt, &caches, charges)
            .map_err(|e| format!("flow: {e}"))?;
        let euler = EulerGraph::build(device, charges).map_err(|e| format!("euler: {e}"))?;
        let mut speaker = SpeakerGraph::build(device, &bank, charges)
            .map_err(|e| format!("speaker build: {e}"))?;
        let f0 = F0Graph::build(device, &bank, charges).map_err(|e| format!("f0: {e}"))?;
        let source =
            SourceGraph::build(device, &bank, charges).map_err(|e| format!("source: {e}"))?;
        let decode =
            DecodeGraph::build(device, &bank, charges).map_err(|e| format!("decode: {e}"))?;
        let prompt_spk = Self::read_prompt_spk(&prompt).map_err(|e| format!("prompt spk: {e}"))?;
        let spks = speaker
            .run(charges, &prompt_spk)
            .map_err(|e| format!("speaker run: {e}"))?;
        if spks.len() != 80 {
            return Err(format!(
                "the speaker projection produced {} values",
                spks.len()
            ));
        }
        let flow_noise = torch_randn_1d(config.flow_noise_seed, 80 * FLOW_NOISE_FRAMES);
        let policy = if config.duplex_flush {
            Policy::duplex()
        } else {
            Policy::default()
        };
        let mut engine = Self {
            charges: charges.share(),
            caches,
            encoder,
            flow,
            euler,
            hifts: HiftGraphs { f0, source, decode },
            hift: HiftStream::new(config.hift_seed),
            spks,
            config,
            policy,
            flow_noise,
            tokens: Vec::new(),
            encoder_parity: 0,
            token_tail_start: 0,
            token_tail_count: 0,
            mel_tail_start: 0,
            mel_tail_count: 0,
            flow_parity: 0,
            flow_ring_start: 0,
            flow_n_before: 0,
            first_chunk: true,
            gate_pos: 0,
            floor_left: 0,
            notch: None,
            turn_flushed: false,
            timings: Token2WavTimings::default(),
        };
        engine.reset_turn()?;
        Ok(engine)
    }

    pub(crate) fn reset_turn(&mut self) -> Result<(), String> {
        self.tokens = vec![T2W_SILENCE_TOKEN; self.policy.silence_prefix];
        self.caches.restore()?;
        self.reset_encoder_flow();
        self.hift.reset(self.config.hift_seed);
        self.first_chunk = true;
        self.gate_pos = 0;
        self.floor_left = self.policy.floor_budget();
        self.notch = self.policy.notch_spec();
        self.turn_flushed = false;
        Ok(())
    }

    fn reset_encoder_flow(&mut self) {
        self.encoder_parity = 0;
        self.token_tail_start = 0;
        self.token_tail_count = 0;
        self.mel_tail_start = 0;
        self.mel_tail_count = 0;
        self.flow_parity = 0;
        self.flow_ring_start = 0;
        self.flow_n_before = 0;
    }

    fn read_prompt_spk(prompt: &PromptTensors) -> Result<Vec<f32>, String> {
        let bytes = prompt
            .spk
            .read_to_host()
            .map_err(|error| error.to_string())?;
        f32_values(&bytes)
    }

    pub(crate) fn synthesize_mel(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize), String> {
        if tokens.is_empty() {
            return Err("the token2wav token sequence is empty".to_owned());
        }
        self.caches.restore()?;
        self.reset_encoder_flow();
        self.run_encoder_flow(tokens, true)
    }

    pub(crate) fn vocode_mel(
        &mut self,
        mel: &[f32],
        frames: usize,
        finalize: bool,
    ) -> Result<Vec<f32>, String> {
        if mel.len() != frames * MEL_CHANNELS {
            return Err(format!(
                "the mel has {} values, expected {} for {frames} frames",
                mel.len(),
                frames * MEL_CHANNELS
            ));
        }
        self.hift.reset(self.config.hift_seed);
        self.hift
            .stream(&mut self.hifts, &self.charges, mel, frames, finalize)
    }

    pub(crate) fn synthesize(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let (mel, frames) = self.synthesize_mel(tokens)?;
        self.vocode_mel(&mel, frames, true)
    }

    pub(crate) fn push_tokens(
        &mut self,
        new_tokens: &[u32],
        end_of_utterance: bool,
    ) -> Result<Vec<f32>, String> {
        self.push_tokens_with(new_tokens, end_of_utterance, false, &[])
    }

    pub(crate) fn finish(&mut self) -> Result<Vec<f32>, String> {
        self.push_tokens_with(&[], true, false, &[])
    }

    pub(crate) fn timings(&self) -> Token2WavTimings {
        self.timings
    }

    pub(crate) fn push_tokens_with(
        &mut self,
        new_tokens: &[u32],
        is_last_chunk: bool,
        force_flush: bool,
        chunk_terminators: &[u32],
    ) -> Result<Vec<f32>, String> {
        self.timings = Token2WavTimings::default();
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
                self.call_stream(&chunk, false, &mut pcm)?;
                let step = T2W_CHUNK_SIZE.min(count.saturating_sub(PRE_LOOKAHEAD_LEN));
                self.tokens.drain(0..step);
                self.turn_flushed = true;
            }
        } else {
            while self.tokens.len() >= T2W_CHUNK_SIZE + PRE_LOOKAHEAD_LEN {
                let chunk = self.tokens[..T2W_CHUNK_SIZE + PRE_LOOKAHEAD_LEN].to_vec();
                self.call_stream(&chunk, false, &mut pcm)?;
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
                self.call_stream(&chunk, true, &mut pcm)?;
                self.tokens.clear();
            }
            self.turn_flushed = true;
        }
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        let mut audio: Vec<f32> = pcm.iter().map(|&v| f32::from(v) / 32768.0).collect();
        if self.policy.left_pad_non_final_to_1s && !is_last_chunk && audio.len() < HIFT_SAMPLE_RATE
        {
            let pad = HIFT_SAMPLE_RATE - audio.len();
            let mut padded = vec![0.0f32; pad];
            padded.extend_from_slice(&audio);
            audio = padded;
        }
        Ok(audio)
    }

    fn call_stream(
        &mut self,
        tokens: &[u32],
        last_chunk: bool,
        pcm: &mut Vec<i16>,
    ) -> Result<(), String> {
        let count = tokens.len();
        if !last_chunk && count <= PRE_LOOKAHEAD_LEN {
            return Err(
                "a non-final chunk requires fresh tokens plus three lookahead tokens".to_owned(),
            );
        }
        let (mut chunk_mel, mel_frames) = if count > 0 {
            let (mel, mel_frames) = self.run_encoder_flow(tokens, last_chunk)?;
            (mel, mel_frames)
        } else {
            (Vec::new(), 0)
        };
        self.apply_mel_floor(&mut chunk_mel, mel_frames);
        let was_first = self.first_chunk;
        let hift_started = Instant::now();
        let mut speech = self.hift.stream(
            &mut self.hifts,
            &self.charges,
            &chunk_mel,
            mel_frames,
            last_chunk,
        )?;
        self.timings.hift_ms += hift_started.elapsed().as_secs_f64() * 1000.0;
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
        for &value in &speech {
            let clipped = value.clamp(-1.0, 1.0);
            pcm.push((clipped * 32767.0) as i16);
        }
        Ok(())
    }

    fn apply_mel_floor(&mut self, mel: &mut [f32], frames: usize) {
        if self.floor_left == 0 || frames == 0 {
            return;
        }
        let use_frames = self.floor_left.min(frames);
        for channel in 0..MEL_CHANNELS {
            let mut minimum = f32::INFINITY;
            for frame in 0..frames {
                let value = mel[frame * MEL_CHANNELS + channel];
                if value < minimum {
                    minimum = value;
                }
            }
            for frame in 0..use_frames {
                mel[frame * MEL_CHANNELS + channel] = minimum;
            }
        }
        self.floor_left -= use_frames;
    }

    fn run_encoder_flow(
        &mut self,
        tokens: &[u32],
        last_chunk: bool,
    ) -> Result<(Vec<f32>, usize), String> {
        let count = tokens.len();
        let token_frames = if last_chunk {
            count
        } else {
            count.saturating_sub(PRE_LOOKAHEAD_LEN)
        };
        if count == 0 || count > 30 || token_frames == 0 {
            return Err(format!("invalid token2wav chunk of {count} tokens"));
        }
        let mel_frames = 2 * token_frames;
        if mel_frames as u64 > FLOW_FRAMES {
            return Err(format!("token2wav chunk has {mel_frames} mel frames"));
        }
        let mut token_ids = vec![0i32; 60];
        for (index, &token) in tokens.iter().enumerate() {
            token_ids[index * 2] = token as i32;
        }
        let mut geometry = [0i32; 16];
        geometry[0] = self.encoder_parity;
        geometry[2] = self.token_tail_start;
        geometry[3] = self.token_tail_count;
        geometry[4] = self.mel_tail_start;
        geometry[5] = self.mel_tail_count;
        geometry[ENCODER_GEOMETRY_VALID_TOKENS] = token_frames as i32;
        geometry[ENCODER_GEOMETRY_VALID_MEL] = mel_frames as i32;
        geometry[11] = count as i32;
        let encoder_started = Instant::now();
        let mu_full = self.encoder.run(&self.charges, &token_ids, &geometry)?;
        self.timings.encoder_ms += encoder_started.elapsed().as_secs_f64() * 1000.0;
        if mu_full.len() < mel_frames * 80 {
            return Err("the token2wav encoder returned too few mel frames".to_owned());
        }
        let mut mu = vec![0.0f32; (FLOW_FRAMES as usize) * (FLOW_MEL_DIM as usize)];
        mu[..mel_frames * 80].copy_from_slice(&mu_full[..mel_frames * 80]);

        let n_before = self.flow_n_before as usize;
        let noise_offset = 302 + n_before.min(100);
        if noise_offset + mel_frames > FLOW_NOISE_FRAMES {
            return Err("the flow noise table is exhausted".to_owned());
        }
        let mut x = vec![0.0f32; (FLOW_FRAMES as usize) * (FLOW_MEL_DIM as usize)];
        for frame in 0..mel_frames {
            for channel in 0..80usize {
                x[frame * 80 + channel] =
                    self.flow_noise[channel * FLOW_NOISE_FRAMES + noise_offset + frame];
            }
        }
        let zero_mu = vec![0.0f32; (FLOW_FRAMES as usize) * (FLOW_MEL_DIM as usize)];
        let zero_spks = vec![0.0f32; 80];
        let t_span = cosine_schedule(FLOW_STEPS);
        let mut dt = t_span[1] - t_span[0];
        let mut t_cur = t_span[0];
        let mut flow_geometry = [0i32; 16];
        flow_geometry[0] = self.flow_parity;
        flow_geometry[6] = self.flow_ring_start;
        flow_geometry[7] = self.flow_n_before.min(302);
        flow_geometry[8] = self.flow_n_before;
        flow_geometry[10] = mel_frames as i32;
        let flow_started = Instant::now();
        for step in 0..FLOW_STEPS {
            flow_geometry[1] = step as i32;
            flow_geometry[12] = 0;
            let phi0 = self.flow.run(
                &self.charges,
                &x,
                &mu,
                &self.spks,
                [t_cur, dt],
                &flow_geometry,
            )?;
            flow_geometry[12] = 1;
            let phi1 = self.flow.run(
                &self.charges,
                &x,
                &zero_mu,
                &zero_spks,
                [t_cur, dt],
                &flow_geometry,
            )?;
            x = self
                .euler
                .run(&self.charges, &x, &phi0, &phi1, [t_cur, dt])?;
            t_cur += dt;
            if step + 1 < FLOW_STEPS {
                dt = t_span[step + 2] - t_cur;
            }
        }
        self.timings.flow_ms += flow_started.elapsed().as_secs_f64() * 1000.0;
        let mut mel = vec![0.0f32; mel_frames * 80];
        mel.copy_from_slice(&x[..mel_frames * 80]);

        self.encoder_parity = 1 - self.encoder_parity;
        let token_keep = self
            .token_tail_count
            .saturating_add(token_frames as i32)
            .min(TOKEN_TAIL_FRAMES as i32);
        let token_advance = self.token_tail_count + token_frames as i32 - token_keep;
        self.token_tail_start =
            (self.token_tail_start + token_advance).rem_euclid(RING_CAPACITY as i32);
        self.token_tail_count = token_keep;
        let mel_keep = self
            .mel_tail_count
            .saturating_add(mel_frames as i32)
            .min(CONFORMER_TAIL_FRAMES as i32);
        let mel_advance = self.mel_tail_count + mel_frames as i32 - mel_keep;
        self.mel_tail_start = (self.mel_tail_start + mel_advance).rem_euclid(RING_CAPACITY as i32);
        self.mel_tail_count = mel_keep;

        self.flow_parity = 1 - self.flow_parity;
        let old_gprev = self.flow_n_before.min(302);
        let new_n_before = self.flow_n_before + mel_frames as i32;
        let new_gprev = new_n_before.min(302);
        let flow_advance = old_gprev + mel_frames as i32 - new_gprev;
        self.flow_ring_start =
            (self.flow_ring_start + flow_advance).rem_euclid(FLOW_RING_CAPACITY as i32);
        self.flow_n_before = new_n_before;
        Ok((mel, mel_frames))
    }
}

fn cosine_schedule(steps: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; steps + 1];
    let step = 1.0f32 / steps as f32;
    let pi = std::f32::consts::PI;
    for (index, value) in out.iter_mut().enumerate() {
        let linear = if index == steps {
            1.0f32
        } else {
            index as f32 * step
        };
        *value = 1.0 - (linear * 0.5f32 * pi).cos();
    }
    out
}

fn f32_values(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err("a token2wav result is not whole F32 words".to_owned());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

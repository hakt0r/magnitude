use crate::error::Error;
use crate::hift::{CausalHiFT, FRAME_HOP, HARMONICS};
use crate::rng::SineNoiseStream;

const MEL_CHANNELS: usize = 80;
const F0_LEFT: usize = 8;
const F0_RIGHT: usize = 3;
const HISTORY: usize = 31;
const DECODER_RIGHT: usize = 5;

pub struct StreamingHiFT {
    block_frames: usize,
    mel: Vec<f32>,
    mel_len: usize,
    mel_offset: usize,
    source: Vec<f32>,
    source_offset: usize,
    source_end: usize,
    speech_offset: usize,
    phase: [f64; HARMONICS],
    finalized: bool,
    noise_seed: u64,
    noise: SineNoiseStream,
}

impl StreamingHiFT {
    pub fn new(block_frames: usize, noise_seed: u64) -> Self {
        Self {
            block_frames,
            mel: Vec::new(),
            mel_len: 0,
            mel_offset: 0,
            source: Vec::new(),
            source_offset: 0,
            source_end: 0,
            speech_offset: 0,
            phase: [0.0; HARMONICS],
            finalized: false,
            noise_seed,
            noise: SineNoiseStream::new(noise_seed),
        }
    }

    pub fn reset(&mut self) {
        self.mel.clear();
        self.mel_len = 0;
        self.mel_offset = 0;
        self.source.clear();
        self.source_offset = 0;
        self.source_end = 0;
        self.speech_offset = 0;
        self.phase = [0.0; HARMONICS];
        self.finalized = false;
        self.noise = SineNoiseStream::new(self.noise_seed);
    }

    fn append_mel_block(&mut self, chunk: &[f32], chunk_frames: usize, start: usize, take: usize) {
        let old_len = self.mel_len;
        let new_len = old_len + take;
        let mut new_mel = vec![0.0f32; MEL_CHANNELS * new_len];
        for c in 0..MEL_CHANNELS {
            let dst = &mut new_mel[c * new_len..(c + 1) * new_len];
            dst[..old_len].copy_from_slice(&self.mel[c * old_len..(c + 1) * old_len]);
            dst[old_len..]
                .copy_from_slice(&chunk[c * chunk_frames + start..c * chunk_frames + start + take]);
        }
        self.mel = new_mel;
        self.mel_len = new_len;
    }

    fn features(&self, start_frame: usize, end_frame: usize) -> Vec<f32> {
        let len = end_frame - start_frame;
        let start = start_frame - self.mel_offset;
        let mut out = vec![0.0f32; MEL_CHANNELS * len];
        for c in 0..MEL_CHANNELS {
            let src = &self.mel[c * self.mel_len + start..c * self.mel_len + start + len];
            out[c * len..(c + 1) * len].copy_from_slice(src);
        }
        out
    }

    fn process(&mut self, hift: &CausalHiFT, finalize: bool) -> Result<Vec<f32>, Error> {
        let hop = FRAME_HOP;
        let received = self.mel_offset + self.mel_len;
        let available_source = if finalize {
            received
        } else {
            received.saturating_sub(F0_RIGHT)
        };
        if available_source > self.source_end {
            let start = self.source_end.saturating_sub(F0_LEFT);
            let features = self.features(start, received);
            let features_len = received - start;
            let f0 = hift.f0_predict(&features, features_len, finalize)?;
            let skip = self.source_end - start;
            if skip > f0.len() {
                return Err(Error::Invalid(
                    "streaming F0 window shorter than history".into(),
                ));
            }
            let new_f0 = &f0[skip..];
            for part in new_f0.chunks(self.block_frames) {
                if part.is_empty() {
                    continue;
                }
                let samples =
                    hift.source_streaming(part, self.source_end, &mut self.phase, &mut self.noise);
                self.source.extend_from_slice(&samples);
                self.source_end += part.len();
            }
        }
        let available_speech = if finalize {
            self.source_end
        } else {
            self.source_end.saturating_sub(DECODER_RIGHT)
        };
        let mut emitted = self.speech_offset / hop;
        let mut speech = Vec::new();
        if available_speech > emitted {
            let start = emitted.saturating_sub(HISTORY);
            let features_len = self.source_end - start;
            let features = self.features(start, self.source_end);
            let source_start = (start - self.source_offset) * hop;
            let source = &self.source[source_start..];
            let decoded = hift.decode(&features, features_len, source, finalize)?;
            let skip_samples = (emitted - start) * hop;
            if skip_samples > decoded.len() {
                return Err(Error::Invalid(
                    "streaming decode produced too few samples".into(),
                ));
            }
            let produced = &decoded[skip_samples..];
            let need = (available_speech - emitted) * hop;
            if produced.len() != need {
                return Err(Error::Invalid(format!(
                    "streaming hift produced {} samples, expected {need}",
                    produced.len()
                )));
            }
            speech = produced.to_vec();
            emitted = available_speech;
            self.speech_offset = emitted * hop;
        }
        let keep_mel = emitted
            .saturating_sub(HISTORY)
            .min(self.source_end.saturating_sub(F0_LEFT));
        let keep_source = emitted.saturating_sub(HISTORY);
        if keep_mel > self.mel_offset {
            let drop_frames = keep_mel - self.mel_offset;
            let new_len = self.mel_len - drop_frames;
            let mut new_mel = vec![0.0f32; MEL_CHANNELS * new_len];
            for c in 0..MEL_CHANNELS {
                new_mel[c * new_len..(c + 1) * new_len].copy_from_slice(
                    &self.mel[c * self.mel_len + drop_frames..(c + 1) * self.mel_len],
                );
            }
            self.mel = new_mel;
            self.mel_len = new_len;
            self.mel_offset = keep_mel;
        }
        if keep_source > self.source_offset {
            let drop_samples = (keep_source - self.source_offset) * hop;
            if drop_samples >= self.source.len() {
                self.source.clear();
            } else {
                self.source.drain(0..drop_samples);
            }
            self.source_offset = keep_source;
        }
        Ok(speech)
    }

    /// `mel_chunk` is channel-major `[80][chunk_frames]`.
    pub fn stream(
        &mut self,
        hift: &CausalHiFT,
        mel_chunk: &[f32],
        chunk_frames: usize,
        finalize: bool,
    ) -> Result<Vec<f32>, Error> {
        if self.block_frames == 0 {
            return Err(Error::Invalid(
                "streaming block size must be positive".into(),
            ));
        }
        let expected = chunk_frames
            .checked_mul(MEL_CHANNELS)
            .ok_or_else(|| Error::Invalid("mel frame count overflow".into()))?;
        if mel_chunk.len() != expected {
            return Err(Error::Invalid(format!(
                "streaming mel chunk has {} values, expected {expected}",
                mel_chunk.len()
            )));
        }
        if self.finalized {
            if chunk_frames != 0 || !finalize {
                return Err(Error::Invalid("stream already finalized".into()));
            }
            return Ok(Vec::new());
        }
        let mut chunks = Vec::new();
        let mut pos = 0usize;
        while pos < chunk_frames {
            let take = (chunk_frames - pos).min(self.block_frames);
            self.append_mel_block(mel_chunk, chunk_frames, pos, take);
            let speech = self.process(hift, false)?;
            chunks.extend(speech);
            pos += take;
        }
        if finalize {
            let speech = self.process(hift, true)?;
            chunks.extend(speech);
            self.finalized = true;
        }
        if chunks.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid(
                "causal vocoder returned non-finite audio".into(),
            ));
        }
        Ok(chunks)
    }
}

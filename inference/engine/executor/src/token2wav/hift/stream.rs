//! Bounded HiFT streaming state and windowing.

use super::{
    HiftGraphs, DECODER_RIGHT, DECODE_FEATURES, DECODE_SAMPLES, F0_FRAMES, F0_LEFT, F0_RIGHT,
    HIFT_BLOCK_FRAMES, HIFT_HOP, HISTORY_FRAMES, MEL_CHANNELS, POST_FRAMES, SOURCE_SAMPLES,
};
use crate::token2wav::rng::SineNoiseStream;
use seismic::Charges;

pub(crate) struct HiftStream {
    seed: u64,
    mel: Vec<f32>,
    mel_offset: usize,
    source: Vec<f32>,
    source_offset: usize,
    source_end: usize,
    speech_offset: usize,
    phase: Vec<f32>,
    noise: SineNoiseStream,
    finalized: bool,
}

impl HiftStream {
    pub(crate) fn new(seed: u64) -> Self {
        let mut stream = Self {
            seed,
            mel: Vec::new(),
            mel_offset: 0,
            source: Vec::new(),
            source_offset: 0,
            source_end: 0,
            speech_offset: 0,
            phase: vec![0.0f32; 18],
            noise: SineNoiseStream::new(seed),
            finalized: false,
        };
        stream.reset(seed);
        stream
    }

    pub(crate) fn reset(&mut self, seed: u64) {
        self.seed = seed;
        self.mel.clear();
        self.mel_offset = 0;
        self.source.clear();
        self.source_offset = 0;
        self.source_end = 0;
        self.speech_offset = 0;
        self.phase.fill(0.0);
        self.noise = SineNoiseStream::new(seed);
        self.finalized = false;
    }

    fn frames(&self) -> usize {
        self.mel.len() / MEL_CHANNELS as usize
    }

    fn window_rows(&self, start: usize, end: usize) -> Result<Vec<f32>, String> {
        if start < self.mel_offset || end > self.mel_offset + self.frames() || start > end {
            return Err("the HiFT mel window is outside the buffer".to_owned());
        }
        let base = (start - self.mel_offset) * MEL_CHANNELS as usize;
        let count = (end - start) * MEL_CHANNELS as usize;
        Ok(self.mel[base..base + count].to_vec())
    }

    fn process(
        &mut self,
        graphs: &mut HiftGraphs,
        charges: &Charges,
        finalize: bool,
    ) -> Result<Vec<f32>, String> {
        let hop = HIFT_HOP;
        let channels = MEL_CHANNELS as usize;
        let received = self.mel_offset + self.frames();
        let available_source = if finalize {
            received
        } else {
            received.saturating_sub(F0_RIGHT)
        };
        if available_source > self.source_end {
            let start = self.source_end.saturating_sub(F0_LEFT);
            let length = received - start;
            if length > F0_FRAMES as usize {
                return Err(format!("the HiFT F0 window has {length} frames"));
            }
            let rows = self.window_rows(start, received)?;
            let mut features = vec![0.0f32; F0_FRAMES as usize * channels];
            features[..rows.len()].copy_from_slice(&rows);
            let f0 = graphs.f0.run(charges, &features)?;
            let skip = self.source_end - start;
            let new_count = available_source - self.source_end;
            let valid_rows = if finalize {
                length
            } else {
                length.saturating_sub(F0_RIGHT)
            };
            if skip + new_count > valid_rows || skip + new_count > f0.len() {
                return Err("the HiFT F0 window is shorter than the requested frames".to_owned());
            }
            let mut position = self.source_end;
            let mut index = skip;
            while index < skip + new_count {
                let count = (skip + new_count - index).min(HIFT_BLOCK_FRAMES);
                let mut f0_part = vec![0.0f32; HIFT_BLOCK_FRAMES];
                for i in 0..count {
                    f0_part[i] = f0[index + i];
                }
                let noise_count = count * hop;
                let rows = self.noise.rows(position * hop, noise_count);
                let mut noise = vec![0.0f32; SOURCE_SAMPLES as usize * 9];
                noise[..rows.len()].copy_from_slice(&rows);
                let (samples, next_phase) =
                    graphs.source.run(charges, &f0_part, &self.phase, &noise)?;
                self.source.extend_from_slice(&samples[..noise_count]);
                if next_phase.len() < 18 {
                    return Err("the HiFT phase update is short".to_owned());
                }
                self.phase.copy_from_slice(&next_phase[..18]);
                position += count;
                index += count;
            }
            self.source_end = position;
        }
        let available_speech = if finalize {
            self.source_end
        } else {
            self.source_end.saturating_sub(DECODER_RIGHT)
        };
        let mut emitted = self.speech_offset / hop;
        let mut speech = Vec::new();
        if available_speech > emitted {
            let start = emitted.saturating_sub(HISTORY_FRAMES);
            let end = self.source_end;
            let length = end - start;
            if length > DECODE_FEATURES as usize {
                return Err(format!("the HiFT decode window has {length} frames"));
            }
            let rows = self.window_rows(start, end)?;
            let mut features = vec![0.0f32; DECODE_FEATURES as usize * channels];
            features[..rows.len()].copy_from_slice(&rows);
            let sample_start = (start - self.source_offset) * hop;
            let count_samples = length * hop;
            if sample_start + count_samples > self.source.len() {
                return Err("the HiFT source window is outside the buffer".to_owned());
            }
            let mut source = vec![0.0f32; DECODE_SAMPLES as usize];
            source[..count_samples]
                .copy_from_slice(&self.source[sample_start..sample_start + count_samples]);
            if count_samples < DECODE_SAMPLES as usize {
                let extend = (count_samples + 8).min(DECODE_SAMPLES as usize);
                for sample in count_samples..extend {
                    let back = count_samples - 2 - (sample - count_samples);
                    source[sample] = self.source[sample_start + back];
                }
            }
            let post_frames = if finalize {
                120 * length + 1
            } else {
                120 * length - 479
            };
            if post_frames < 2 || post_frames as u64 > POST_FRAMES {
                return Err(format!("the HiFT decode has {post_frames} post frames"));
            }
            let mut geometry = [0i32; 16];
            geometry[13] = post_frames as i32;
            let decoded = graphs.decode.run(charges, &features, &source, &geometry)?;
            let skip_samples = (emitted - start) * hop;
            let need = (available_speech - emitted) * hop;
            if skip_samples + need > decoded.len() {
                return Err(format!(
                    "the HiFT decode produced {} samples, needed {}",
                    decoded.len(),
                    skip_samples + need
                ));
            }
            speech.extend_from_slice(&decoded[skip_samples..skip_samples + need]);
            emitted = available_speech;
            self.speech_offset = emitted * hop;
        }
        let keep_mel = emitted
            .saturating_sub(HISTORY_FRAMES)
            .min(self.source_end.saturating_sub(F0_LEFT));
        let keep_source = emitted.saturating_sub(HISTORY_FRAMES);
        if keep_mel > self.mel_offset {
            let drop = (keep_mel - self.mel_offset) * channels;
            self.mel.drain(..drop);
            self.mel_offset = keep_mel;
        }
        if keep_source > self.source_offset {
            let drop = (keep_source - self.source_offset) * hop;
            if drop >= self.source.len() {
                self.source.clear();
            } else {
                self.source.drain(..drop);
            }
            self.source_offset = keep_source;
        }
        Ok(speech)
    }

    pub(crate) fn stream(
        &mut self,
        graphs: &mut HiftGraphs,
        charges: &Charges,
        mel_chunk: &[f32],
        chunk_frames: usize,
        finalize: bool,
    ) -> Result<Vec<f32>, String> {
        let channels = MEL_CHANNELS as usize;
        let _ = self.seed;
        if self.finalized {
            if chunk_frames != 0 || !finalize {
                return Err("the HiFT stream is already finalized".to_owned());
            }
            return Ok(Vec::new());
        }
        let expected = chunk_frames
            .checked_mul(channels)
            .ok_or_else(|| "mel frame count overflow".to_owned())?;
        if mel_chunk.len() != expected {
            return Err(format!(
                "the HiFT mel chunk has {} values, expected {expected}",
                mel_chunk.len()
            ));
        }
        let mut chunks = Vec::new();
        let mut position = 0usize;
        while position < chunk_frames {
            let take = (chunk_frames - position).min(HIFT_BLOCK_FRAMES);
            let base = position * channels;
            self.mel
                .extend_from_slice(&mel_chunk[base..base + take * channels]);
            let speech = self.process(graphs, charges, false)?;
            chunks.extend(speech);
            position += take;
        }
        if finalize {
            let speech = self.process(graphs, charges, true)?;
            chunks.extend(speech);
            self.finalized = true;
        }
        if chunks.iter().any(|value| !value.is_finite()) {
            return Err("the causal vocoder returned non-finite audio".to_owned());
        }
        Ok(chunks)
    }
}

//! Stateful streaming Whisper mel extraction.

use crate::audio::{AudioProcessorConfig, Mel};
use crate::audio_mel::MelTransform;

const MILLIS_PER_SECOND: usize = 1000;

#[derive(Clone, Debug, PartialEq)]
pub struct StreamingMelOutput {
    pub mel: Mel,
    pub chunk_number: usize,
    pub stable_frames: usize,
    pub full_frames: usize,
    pub base_frames: usize,
    pub buffer_samples: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub prefix_frames: usize,
    pub suffix_frames: usize,
    pub position_offset: usize,
}

impl StreamingMelOutput {
    pub fn emitted_frames(&self) -> usize {
        self.mel.frames()
    }
}

pub struct StreamingMel {
    config: AudioProcessorConfig,
    transform: MelTransform,
    buffer: Vec<f32>,
    last_emitted_t: usize,
    total_samples_processed: usize,
    chunk_count: usize,
    is_first: bool,
    left_samples_dropped: usize,
    base_t: usize,
    raw_log_mel: Vec<f64>,
    cached_frames: usize,
}

impl StreamingMel {
    pub fn new(config: AudioProcessorConfig) -> Result<Self, String> {
        config.validate()?;
        let transform = MelTransform::new(config.n_fft, config.hop_length);
        Ok(Self {
            config,
            transform,
            buffer: Vec::new(),
            last_emitted_t: 0,
            total_samples_processed: 0,
            chunk_count: 0,
            is_first: true,
            left_samples_dropped: 0,
            base_t: 0,
            raw_log_mel: Vec::new(),
            cached_frames: 0,
        })
    }

    pub fn reset(&mut self) {
        self.buffer.clear();
        self.last_emitted_t = 0;
        self.total_samples_processed = 0;
        self.chunk_count = 0;
        self.is_first = true;
        self.left_samples_dropped = 0;
        self.base_t = 0;
        self.raw_log_mel.clear();
        self.cached_frames = 0;
    }

    pub fn is_first(&self) -> bool {
        self.is_first
    }

    pub fn chunk_size(&self) -> usize {
        let rate = self.config.sample_rate;
        if self.is_first {
            let raw = millis_to_samples(self.config.streaming.first_chunk_millis, rate);
            let aligned = (raw / self.config.hop_length) * self.config.hop_length;
            aligned.max(self.config.hop_length)
        } else {
            millis_to_samples(self.config.streaming.chunk_millis, rate)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    pub fn push(&mut self, pcm: &[f32]) -> Result<StreamingMelOutput, String> {
        self.process(pcm, false)
    }

    pub fn push_last(&mut self, pcm: &[f32]) -> Result<StreamingMelOutput, String> {
        self.process(pcm, true)
    }

    pub fn finish(&mut self) -> Result<StreamingMelOutput, String> {
        let n_mel = self.config.n_mel;
        if self.buffer.is_empty() {
            return Ok(StreamingMelOutput {
                mel: Mel::empty(n_mel),
                chunk_number: self.chunk_count,
                stable_frames: 0,
                full_frames: 0,
                base_frames: self.base_t,
                buffer_samples: 0,
                core_start: self.last_emitted_t,
                core_end: self.last_emitted_t,
                prefix_frames: 0,
                suffix_frames: 0,
                position_offset: self.last_emitted_t / 2,
            });
        }
        let normalized = self.full_normalized_mel()?;
        let full_frames = normalized.len() / n_mel;
        let global_end = self.base_t + full_frames;
        let offset = self.last_emitted_t / 2;
        let (start, end) = if self.last_emitted_t < global_end {
            let start = self.last_emitted_t.saturating_sub(self.base_t);
            self.last_emitted_t = global_end;
            (start, full_frames)
        } else {
            (full_frames, full_frames)
        };
        let mel = Mel::from_columns(&normalized, n_mel, full_frames, start, end);
        Ok(StreamingMelOutput {
            mel,
            chunk_number: self.chunk_count,
            stable_frames: 0,
            full_frames,
            base_frames: self.base_t,
            buffer_samples: self.buffer.len(),
            core_start: self.base_t + start,
            core_end: global_end,
            prefix_frames: 0,
            suffix_frames: 0,
            position_offset: offset,
        })
    }

    fn process(&mut self, pcm: &[f32], is_last: bool) -> Result<StreamingMelOutput, String> {
        self.chunk_count += 1;
        self.buffer.extend_from_slice(pcm);
        self.maybe_slide_buffer();
        let n_mel = self.config.n_mel;
        let normalized = self.full_normalized_mel()?;
        let full_frames = normalized.len() / n_mel;
        let stable_frames = self.stable_frames_count().min(full_frames);
        let stable_global = self.base_t + stable_frames;
        let chunk_frames = self.chunk_frames();
        let redundancy = self.cnn_redundancy_frames();
        let core_start = self.last_emitted_t;
        let core_end = core_start + chunk_frames;
        let required = core_end + redundancy;
        let (start, end) = if stable_global >= required || is_last {
            let emit_start = clamp_global(
                core_start.saturating_sub(redundancy),
                self.base_t,
                full_frames,
            );
            let emit_end =
                clamp_global(core_end + redundancy, self.base_t, full_frames).max(emit_start);
            self.last_emitted_t = core_end;
            (emit_start, emit_end)
        } else {
            (0, 0)
        };
        let mel = Mel::from_columns(&normalized, n_mel, full_frames, start, end);
        let (prefix_frames, suffix_frames) = if start < end {
            let emit_start = self.base_t + start;
            let emit_end = self.base_t + end;
            (
                core_start.saturating_sub(emit_start),
                emit_end.saturating_sub(core_end),
            )
        } else {
            (0, 0)
        };
        self.total_samples_processed += pcm.len();
        self.is_first = false;
        Ok(StreamingMelOutput {
            mel,
            chunk_number: self.chunk_count,
            stable_frames,
            full_frames,
            base_frames: self.base_t,
            buffer_samples: self.buffer.len(),
            core_start,
            core_end,
            prefix_frames,
            suffix_frames,
            position_offset: core_start / 2,
        })
    }

    fn full_normalized_mel(&mut self) -> Result<Vec<f64>, String> {
        let config = &self.config;
        if self.buffer.len() < config.n_fft {
            return Err(format!(
                "audio buffer length {} is shorter than n_fft {}",
                self.buffer.len(),
                config.n_fft
            ));
        }
        let half = config.n_fft / 2;
        let length = self.buffer.len();
        let mut padded = vec![0.0f32; length + 2 * half];
        padded[half..half + length].copy_from_slice(&self.buffer);
        for distance in 1..=half {
            padded[half - distance] = self.buffer[distance];
        }
        for distance in 0..half {
            padded[half + length + distance] = self.buffer[length - 2 - distance];
        }
        let full_frames = length / config.hop_length;
        let n_mel = config.n_mel;
        self.raw_log_mel.resize(full_frames * n_mel, 0.0);
        let mut frame_values = vec![0.0; n_mel];
        for frame in self.cached_frames..full_frames {
            self.transform.log_mel_frame(
                &padded,
                frame,
                &config.filterbank,
                n_mel,
                config.log_minimum,
                &mut frame_values,
            );
            self.raw_log_mel[frame * n_mel..(frame + 1) * n_mel].copy_from_slice(&frame_values);
        }
        let stable = self.stable_frames_count().min(full_frames);
        let threshold = if length < config.streaming.dynamic_buffer_seconds * config.sample_rate {
            config.log_floor_db
        } else {
            let maximum = self
                .raw_log_mel
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            maximum - config.dynamic_range_db
        };
        let mut normalized = vec![0.0; n_mel * full_frames];
        for frame in 0..full_frames {
            let values = &self.raw_log_mel[frame * n_mel..(frame + 1) * n_mel];
            for (mel, value) in values.iter().enumerate() {
                normalized[mel * full_frames + frame] = (value.max(threshold)
                    + config.normalization_offset)
                    / config.normalization_scale;
            }
        }
        self.cached_frames = stable;
        Ok(normalized)
    }

    fn maybe_slide_buffer(&mut self) {
        if !self.config.streaming.sliding_window {
            return;
        }
        let rate = self.config.sample_rate;
        let hop = self.config.hop_length;
        let length = self.buffer.len();
        if length < self.config.streaming.slide_trigger_seconds * rate {
            return;
        }
        let mut drop = self.config.streaming.slide_stride_seconds * rate;
        let guard = (self.config.streaming.guard_seconds * rate).min(length.saturating_sub(drop));
        drop = drop.min(length.saturating_sub(guard));
        drop = (drop / hop) * hop;
        if drop == 0 {
            return;
        }
        self.buffer.drain(0..drop);
        self.left_samples_dropped += drop;
        self.base_t += drop / hop;
        self.raw_log_mel.clear();
        self.cached_frames = 0;
    }

    fn stable_frames_count(&self) -> usize {
        let length = self.buffer.len();
        let half = self.config.n_fft / 2;
        if length == 0 || length < half {
            return 0;
        }
        (length - half) / self.config.hop_length + 1
    }

    fn chunk_frames(&self) -> usize {
        let samples =
            millis_to_samples(self.config.streaming.chunk_millis, self.config.sample_rate);
        samples / self.config.hop_length
    }

    fn cnn_redundancy_frames(&self) -> usize {
        let samples = self.config.streaming.cnn_redundancy_millis * self.config.sample_rate
            / MILLIS_PER_SECOND;
        samples / self.config.hop_length
    }
}

fn millis_to_samples(millis: usize, sample_rate: usize) -> usize {
    (millis * sample_rate + MILLIS_PER_SECOND / 2) / MILLIS_PER_SECOND
}

fn clamp_global(global: usize, base: usize, full_frames: usize) -> usize {
    let local = global as isize - base as isize;
    if local <= 0 {
        0
    } else {
        (local as usize).min(full_frames)
    }
}

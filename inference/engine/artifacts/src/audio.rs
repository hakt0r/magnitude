//! Host mel preprocessing for the MiniCPM-o Whisper audio front-end.

use crate::audio_mel::MelTransform;
use crate::audio_streaming::StreamingMel;
use crate::media::{DType, PreparedMedia, PreparedTensor, MAX_PREPARED_BYTES};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioWindow {
    HannPeriodic,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioStreamingConfig {
    pub chunk_millis: usize,
    pub first_chunk_millis: usize,
    pub cnn_redundancy_millis: usize,
    pub dynamic_buffer_seconds: usize,
    pub sliding_window: bool,
    pub slide_trigger_seconds: usize,
    pub slide_stride_seconds: usize,
    pub guard_seconds: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioProcessorConfig {
    pub sample_rate: usize,
    pub n_mel: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub window: AudioWindow,
    pub log_minimum: f64,
    pub log_floor_db: f64,
    pub dynamic_range_db: f64,
    pub normalization_offset: f64,
    pub normalization_scale: f64,
    pub filterbank: Vec<f32>,
    pub streaming: AudioStreamingConfig,
}

impl AudioProcessorConfig {
    pub fn validate(&self) -> Result<(), String> {
        let bins = self
            .n_fft
            .checked_div(2)
            .and_then(|half| half.checked_add(1))
            .ok_or("audio processor fft length overflows")?;
        let expected = self
            .n_mel
            .checked_mul(bins)
            .ok_or("audio processor filterbank size overflows")?;
        if self.sample_rate == 0
            || self.n_mel == 0
            || self.n_fft == 0
            || self.n_fft % 2 != 0
            || self.hop_length == 0
            || self.filterbank.len() != expected
            || self.filterbank.iter().any(|value| !value.is_finite())
            || !self.log_minimum.is_finite()
            || self.log_minimum <= 0.0
            || !self.log_floor_db.is_finite()
            || !self.dynamic_range_db.is_finite()
            || self.dynamic_range_db <= 0.0
            || !self.normalization_offset.is_finite()
            || !self.normalization_scale.is_finite()
            || self.normalization_scale == 0.0
            || self.streaming.chunk_millis == 0
            || self.streaming.first_chunk_millis == 0
            || self.streaming.cnn_redundancy_millis == 0
            || self.streaming.dynamic_buffer_seconds == 0
            || (self.streaming.sliding_window
                && (self.streaming.slide_trigger_seconds == 0
                    || self.streaming.slide_stride_seconds == 0
                    || self.streaming.guard_seconds == 0))
        {
            return Err("invalid audio processor configuration".into());
        }
        Ok(())
    }

    fn identity(&self) -> String {
        let mut digest = Sha256::new();
        for field in [
            b"audio-mel:v1:hann-periodic:center-reflect:drop-last".as_slice(),
            b"f32".as_slice(),
        ] {
            digest.update((field.len() as u64).to_le_bytes());
            digest.update(field);
        }
        for value in [
            self.sample_rate,
            self.n_mel,
            self.n_fft,
            self.hop_length,
            self.streaming.chunk_millis,
            self.streaming.first_chunk_millis,
            self.streaming.cnn_redundancy_millis,
            self.streaming.dynamic_buffer_seconds,
            self.streaming.slide_trigger_seconds,
            self.streaming.slide_stride_seconds,
            self.streaming.guard_seconds,
        ] {
            digest.update((value as u64).to_le_bytes());
        }
        digest.update([u8::from(self.streaming.sliding_window)]);
        for value in [
            self.log_minimum,
            self.log_floor_db,
            self.dynamic_range_db,
            self.normalization_offset,
            self.normalization_scale,
        ] {
            digest.update(value.to_bits().to_le_bytes());
        }
        digest.update((self.filterbank.len() as u64).to_le_bytes());
        for value in &self.filterbank {
            digest.update(value.to_bits().to_le_bytes());
        }
        digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mel {
    n_mel: usize,
    frames: usize,
    data: Vec<f32>,
}

impl Mel {
    pub(crate) fn from_columns(
        values: &[f64],
        n_mel: usize,
        total_frames: usize,
        start: usize,
        end: usize,
    ) -> Self {
        let frames = end.saturating_sub(start);
        let mut data = Vec::with_capacity(n_mel * frames);
        for mel in 0..n_mel {
            let row = mel * total_frames;
            for frame in start..end {
                data.push(values[row + frame] as f32);
            }
        }
        Self {
            n_mel,
            frames,
            data,
        }
    }

    pub(crate) fn empty(n_mel: usize) -> Self {
        Self {
            n_mel,
            frames: 0,
            data: Vec::new(),
        }
    }

    pub fn n_mel(&self) -> usize {
        self.n_mel
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn value(&self, mel: usize, frame: usize) -> f32 {
        self.data[mel * self.frames + frame]
    }
}

#[derive(Clone, Debug)]
pub struct AudioProcessor {
    config: AudioProcessorConfig,
    identity: String,
}

impl AudioProcessor {
    pub fn new(config: AudioProcessorConfig) -> Result<Self, String> {
        config.validate()?;
        let identity = config.identity();
        Ok(Self { config, identity })
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub fn config(&self) -> &AudioProcessorConfig {
        &self.config
    }

    pub fn compute_mel(&self, pcm: &[f32]) -> Result<Mel, String> {
        let config = &self.config;
        if pcm.is_empty() {
            return Err("audio input is empty".into());
        }
        let half = config.n_fft / 2;
        let padded_len = config
            .sample_rate
            .checked_mul(30)
            .ok_or("audio padding length overflows")?;
        let length = pcm.len().min(padded_len);
        let mut padded = vec![0.0f32; padded_len + 2 * half];
        padded[half..half + length].copy_from_slice(&pcm[..length]);
        for distance in 1..=half {
            padded[half - distance] = if distance < length {
                pcm[distance]
            } else {
                0.0
            };
        }
        for distance in 0..half {
            let index = padded_len - 2 - distance;
            padded[half + padded_len + distance] = if index < length { pcm[index] } else { 0.0 };
        }
        let full_frames = padded_len / config.hop_length;
        let valid_frames =
            ((pcm.len() + config.hop_length - 1) / config.hop_length).min(full_frames);
        let computed_frames = ((half + length - 1) / config.hop_length + 1).min(full_frames);
        let transform = MelTransform::new(config.n_fft, config.hop_length);
        let log = transform.log_mel(
            &padded,
            computed_frames,
            &config.filterbank,
            config.n_mel,
            config.log_minimum,
        );
        let mut maximum = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if computed_frames < full_frames {
            maximum = maximum.max(config.log_minimum.log10());
        }
        let threshold = maximum - config.dynamic_range_db;
        let mut normalized = vec![0.0; config.n_mel * valid_frames];
        for mel in 0..config.n_mel {
            let source = mel * computed_frames;
            let target = mel * valid_frames;
            for frame in 0..valid_frames {
                let value = if frame < computed_frames {
                    log[source + frame]
                } else {
                    config.log_minimum.log10()
                };
                let clipped = value.max(threshold);
                normalized[target + frame] =
                    (clipped + config.normalization_offset) / config.normalization_scale;
            }
        }
        Ok(Mel::from_columns(
            &normalized,
            config.n_mel,
            valid_frames,
            0,
            valid_frames,
        ))
    }

    pub fn prepare_offline(&self, pcm: &[f32]) -> Result<PreparedMedia, String> {
        let mel = self.compute_mel(pcm)?;
        let bytes = clean_mel_bytes(&mel)?;
        let mel_tensor =
            PreparedTensor::new("mel".into(), DType::F32, vec![mel.n_mel, mel.frames], bytes)?;
        let valid = PreparedTensor::new(
            "valid_frames".into(),
            DType::I64,
            vec![1],
            (mel.frames as i64).to_le_bytes().to_vec(),
        )?;
        PreparedMedia::new(self.identity.clone(), vec![mel_tensor, valid])
    }

    pub fn streaming(&self) -> Result<StreamingMel, String> {
        StreamingMel::new(self.config.clone())
    }
}

fn clean_mel_bytes(mel: &Mel) -> Result<Vec<u8>, String> {
    let bytes = mel
        .data
        .len()
        .checked_mul(4)
        .filter(|bytes| *bytes <= MAX_PREPARED_BYTES)
        .ok_or("prepared mel exceeds capacity")?;
    let mut output = Vec::with_capacity(bytes);
    for value in &mel.data {
        output.extend_from_slice(&value.to_le_bytes());
    }
    Ok(output)
}

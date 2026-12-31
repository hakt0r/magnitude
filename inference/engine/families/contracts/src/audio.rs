//! The audio component: a Whisper-style encoder described as data.

pub use crate::audio_types::*;

use crate::{
    checked_product, expect_shape, DefinitionError, LinearPart, NormPart, WeightDescriptor,
    WeightKind, WeightRole, WeightScope,
};
use magnitude_artifacts::{AudioProcessorConfig, AudioStreamingConfig};

impl AudioDescription {
    /// Encoder rows after the convolution stem, before positional addition.
    pub fn encoder_frames(&self, mel_frames: usize) -> Result<usize, DefinitionError> {
        let first = conv_length(
            mel_frames,
            self.stem.conv1.kernel(),
            self.stem.conv1.stride,
            self.stem.conv1.padding,
        )?;
        let second = conv_length(
            first,
            self.stem.conv2.kernel(),
            self.stem.conv2.stride,
            self.stem.conv2.padding,
        )?;
        if second as u64 > self.stem.positions.rows() {
            return Err(DefinitionError::new(
                "audio encoder frames exceed the position table",
            ));
        }
        Ok(second)
    }

    /// Decoder feature rows emitted for `mel_frames` mel columns.
    pub fn output_rows(&self, mel_frames: usize) -> Result<usize, DefinitionError> {
        let encoder = self.encoder_frames(mel_frames)?;
        let kernel = usize::try_from(self.tail.pool.kernel_size)
            .map_err(|_| DefinitionError::new("invalid audio pool kernel"))?;
        let stride = usize::try_from(self.tail.pool.stride)
            .map_err(|_| DefinitionError::new("invalid audio pool stride"))?;
        Ok(pool_length(encoder, kernel, stride))
    }

    pub fn audio_processor_config(&self) -> Result<AudioProcessorConfig, DefinitionError> {
        self.validate()?;
        let size = |value: u64, what: &str| {
            usize::try_from(value)
                .map_err(|_| DefinitionError::new(format!("audio {what} exceeds host domain")))
        };
        let p = &self.preprocessing;
        let streaming = AudioStreamingConfig {
            chunk_millis: size(p.streaming.chunk_millis, "chunk length")?,
            first_chunk_millis: size(p.streaming.first_chunk_millis, "first chunk length")?,
            cnn_redundancy_millis: size(p.streaming.cnn_redundancy_millis, "redundancy")?,
            dynamic_buffer_seconds: size(p.streaming.dynamic_buffer_seconds, "dynamic buffer")?,
            sliding_window: p.streaming.sliding_window,
            slide_trigger_seconds: size(p.streaming.slide_trigger_seconds, "slide trigger")?,
            slide_stride_seconds: size(p.streaming.slide_stride_seconds, "slide stride")?,
            guard_seconds: size(p.streaming.guard_seconds, "slide guard")?,
        };
        let config = AudioProcessorConfig {
            sample_rate: size(p.sample_rate, "sample rate")?,
            n_mel: size(p.n_mel, "mel bins")?,
            n_fft: size(p.n_fft, "fft length")?,
            hop_length: size(p.hop_length, "hop length")?,
            window: p.window,
            log_minimum: p.log_minimum,
            log_floor_db: p.log_floor_db,
            dynamic_range_db: p.dynamic_range_db,
            normalization_offset: p.normalization_offset,
            normalization_scale: p.normalization_scale,
            filterbank: p.filterbank.clone(),
            streaming,
        };
        config.validate().map_err(DefinitionError::new)?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), DefinitionError> {
        if self.hidden == 0 || self.output_hidden == 0 || self.blocks.is_empty() {
            return Err(DefinitionError::new("invalid audio encoder geometry"));
        }
        self.preprocessing.validate()?;
        let n_mel = self.preprocessing.n_mel;
        let hidden = self.hidden;
        self.stem.conv1.validate(hidden, n_mel, "audio conv1")?;
        self.stem.conv2.validate(hidden, hidden, "audio conv2")?;
        self.stem.positions.validate(hidden)?;
        for block in &self.blocks {
            block
                .pre_attn_norm
                .validate(hidden, "audio attention norm")?;
            let attention = &block.attention;
            let inner = checked_product(&[attention.heads, attention.width])?;
            if attention.heads == 0
                || attention.width == 0
                || inner != hidden
                || !attention.bidirectional
            {
                return Err(DefinitionError::new("invalid audio attention"));
            }
            attention
                .query
                .validate(hidden, hidden, true, "audio query")?;
            attention.key.validate(hidden, hidden, false, "audio key")?;
            if attention.key.bias.is_some() {
                return Err(DefinitionError::new("audio key must have no bias"));
            }
            attention
                .value
                .validate(hidden, hidden, true, "audio value")?;
            attention
                .output
                .validate(hidden, hidden, true, "audio attention output")?;
            block
                .pre_ffn_norm
                .validate(hidden, "audio feed-forward norm")?;
            let feed_forward = &block.feed_forward;
            let intermediate = feed_forward.up.outputs();
            if intermediate == 0 {
                return Err(DefinitionError::new("invalid audio feed-forward width"));
            }
            feed_forward
                .up
                .validate(intermediate, hidden, true, "audio feed-forward up")?;
            feed_forward
                .down
                .validate(hidden, intermediate, true, "audio feed-forward down")?;
        }
        let tail = &self.tail;
        tail.post_norm.validate(hidden, "audio post norm")?;
        if tail.projector.is_empty() {
            return Err(DefinitionError::new(
                "an audio projector needs at least one linear stage",
            ));
        }
        let mut width = hidden;
        for linear in &tail.projector {
            let outputs = linear.outputs();
            if outputs == 0 {
                return Err(DefinitionError::new("invalid audio projector width"));
            }
            linear.validate(outputs, width, true, "audio projector")?;
            width = outputs;
        }
        if width != self.output_hidden {
            return Err(DefinitionError::new(
                "the last audio projector stage must produce the decoder width",
            ));
        }
        if tail.pool.kernel_size == 0 || tail.pool.stride == 0 {
            return Err(DefinitionError::new("invalid audio pool geometry"));
        }
        Ok(())
    }

    pub fn weights(&self) -> Vec<(WeightRole, &WeightDescriptor)> {
        let mut out = Vec::new();
        let stem = WeightScope::AudioStem;
        self.stem
            .conv1
            .weights(stem, AudioConvSite::Stem1, &mut out);
        self.stem
            .conv2
            .weights(stem, AudioConvSite::Stem2, &mut out);
        out.push((
            role(stem, AudioWeight::Position),
            &self.stem.positions.table,
        ));
        for (index, block) in self.blocks.iter().enumerate() {
            let scope = WeightScope::AudioBlock(u32_index(index));
            block
                .pre_attn_norm
                .weights(scope, AudioNormSite::AttentionInput, &mut out);
            let attention = &block.attention;
            attention
                .query
                .weights(scope, AudioLinearSite::Query, &mut out);
            attention.key.weights(scope, AudioLinearSite::Key, &mut out);
            attention
                .value
                .weights(scope, AudioLinearSite::Value, &mut out);
            attention
                .output
                .weights(scope, AudioLinearSite::AttentionOutput, &mut out);
            block
                .pre_ffn_norm
                .weights(scope, AudioNormSite::FeedForwardInput, &mut out);
            block
                .feed_forward
                .up
                .weights(scope, AudioLinearSite::Up, &mut out);
            block
                .feed_forward
                .down
                .weights(scope, AudioLinearSite::Down, &mut out);
        }
        self.tail
            .post_norm
            .weights(WeightScope::Audio, AudioNormSite::Post, &mut out);
        for (index, linear) in self.tail.projector.iter().enumerate() {
            let stage = |part| {
                role(
                    WeightScope::AudioProjector,
                    AudioWeight::Projector {
                        stage: u32_index(index),
                        part,
                    },
                )
            };
            out.push((stage(LinearPart::Weight), &linear.weight));
            if let Some(bias) = &linear.bias {
                out.push((stage(LinearPart::Bias), bias));
            }
        }
        out
    }
}

impl AudioPreprocessing {
    fn validate(&self) -> Result<(), DefinitionError> {
        let bins = checked_product(&[self.n_fft / 2 + 1])?;
        let table = checked_product(&[self.n_mel, bins])?;
        if self.sample_rate == 0
            || self.n_mel == 0
            || self.n_fft == 0
            || self.n_fft % 2 != 0
            || self.hop_length == 0
            || self.filterbank.len() as u64 != table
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
            return Err(DefinitionError::new("invalid audio preprocessing"));
        }
        Ok(())
    }
}

impl AudioConv1d {
    pub fn outputs(&self) -> u64 {
        self.weight.shape.first().copied().unwrap_or(0)
    }

    pub fn inputs(&self) -> u64 {
        self.weight.shape.get(1).copied().unwrap_or(0)
    }

    pub fn kernel(&self) -> u64 {
        self.weight.shape.get(2).copied().unwrap_or(0)
    }

    fn validate(&self, outputs: u64, inputs: u64, role: &str) -> Result<(), DefinitionError> {
        let kernel = self.kernel();
        if kernel == 0 || self.stride == 0 || self.padding > kernel {
            return Err(DefinitionError::new(format!("invalid {role} geometry")));
        }
        expect_shape(&self.weight, &[outputs, inputs, kernel], role)?;
        expect_shape(&self.bias, &[outputs], role)
    }

    fn weights<'a>(&'a self, scope: WeightScope, site: AudioConvSite, out: &mut Roles<'a>) {
        let role = |part| role(scope, AudioWeight::Conv { site, part });
        out.push((role(AudioConvPart::Weight), &self.weight));
        out.push((role(AudioConvPart::Bias), &self.bias));
    }
}

impl AudioPositions {
    pub fn rows(&self) -> u64 {
        self.table.shape.first().copied().unwrap_or(0)
    }

    fn validate(&self, hidden: u64) -> Result<(), DefinitionError> {
        let rows = self.rows();
        if rows == 0 {
            return Err(DefinitionError::new("audio position table has no rows"));
        }
        expect_shape(&self.table, &[rows, hidden], "audio position table")
    }
}

impl AudioNorm {
    fn validate(&self, width: u64, role: &str) -> Result<(), DefinitionError> {
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(DefinitionError::new(format!(
                "{role} epsilon must be finite and positive"
            )));
        }
        expect_shape(&self.weight, &[width], role)?;
        expect_shape(&self.bias, &[width], role)
    }

    fn weights<'a>(&'a self, scope: WeightScope, site: AudioNormSite, out: &mut Roles<'a>) {
        let role = |part| role(scope, AudioWeight::Norm { site, part });
        out.push((role(NormPart::Weight), &self.weight));
        out.push((role(NormPart::Bias), &self.bias));
    }
}

impl AudioLinear {
    pub fn outputs(&self) -> u64 {
        self.weight.shape.first().copied().unwrap_or(0)
    }

    fn validate(
        &self,
        outputs: u64,
        inputs: u64,
        bias: bool,
        role: &str,
    ) -> Result<(), DefinitionError> {
        expect_shape(&self.weight, &[outputs, inputs], role)?;
        if bias && self.bias.is_none() {
            return Err(DefinitionError::new(format!("{role} requires a bias")));
        }
        if let Some(bias) = &self.bias {
            expect_shape(bias, &[outputs], role)?;
        }
        Ok(())
    }

    fn weights<'a>(&'a self, scope: WeightScope, site: AudioLinearSite, out: &mut Roles<'a>) {
        let role = |part| role(scope, AudioWeight::Linear { site, part });
        out.push((role(LinearPart::Weight), &self.weight));
        if let Some(bias) = &self.bias {
            out.push((role(LinearPart::Bias), bias));
        }
    }
}

type Roles<'a> = Vec<(WeightRole, &'a WeightDescriptor)>;

fn role(scope: WeightScope, weight: AudioWeight) -> WeightRole {
    WeightRole {
        scope,
        kind: WeightKind::Audio(weight),
    }
}

fn u32_index(index: usize) -> u32 {
    u32::try_from(index).unwrap_or(u32::MAX)
}

fn conv_length(
    length: usize,
    kernel: u64,
    stride: u64,
    padding: u64,
) -> Result<usize, DefinitionError> {
    if length == 0 {
        return Ok(0);
    }
    let kernel = usize::try_from(kernel)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| DefinitionError::new("invalid audio convolution kernel"))?;
    let stride = usize::try_from(stride)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| DefinitionError::new("invalid audio convolution stride"))?;
    let padding = usize::try_from(padding)
        .map_err(|_| DefinitionError::new("invalid audio convolution padding"))?;
    let padded = length
        .checked_add(
            padding
                .checked_mul(2)
                .ok_or_else(|| DefinitionError::new("audio convolution padding overflows"))?,
        )
        .ok_or_else(|| DefinitionError::new("audio convolution length overflows"))?;
    if padded < kernel {
        return Ok(0);
    }
    Ok((padded - kernel) / stride + 1)
}

fn pool_length(length: usize, kernel: usize, stride: usize) -> usize {
    if length < kernel || kernel == 0 || stride == 0 {
        0
    } else {
        (length - kernel) / stride + 1
    }
}

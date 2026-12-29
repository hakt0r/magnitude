use std::path::Path;

use magnitude_artifacts::{AudioProcessor, Mel, StreamingMel};

use crate::attention::{block_forward, EncoderCache};
use crate::conv::frontend;
use crate::error::{invalid, Error};
use crate::layout::EncoderDims;
use crate::ops::{avg_pool_time, layer_norm, relu_in_place};
use crate::streaming::StreamingAudioEncoder;
use crate::weights::{self, EncoderWeights};

#[derive(Clone, Debug)]
pub struct EncodingStages {
    pub conv: Vec<f32>,
    pub frames: usize,
    pub hidden: Vec<f32>,
    pub projected: Vec<f32>,
    pub embeddings: Vec<f32>,
    pub tokens: usize,
    pub position_offset: usize,
}

/// CPU encoder with every GGUF weight widened to resident f32 (~1.2 GB for
/// the 24-layer MiniCPM-o model); a correctness-first reference, not the
/// production memory layout.
pub struct AudioEncoder {
    dims: EncoderDims,
    weights: EncoderWeights,
    processor: AudioProcessor,
}

impl AudioEncoder {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let loaded = weights::load(path.as_ref())?;
        let processor = AudioProcessor::new(loaded.processor).map_err(Error::Invalid)?;
        Ok(Self {
            dims: loaded.dims,
            weights: loaded.weights,
            processor,
        })
    }

    pub fn dims(&self) -> EncoderDims {
        self.dims
    }

    pub fn audio_processor(&self) -> &AudioProcessor {
        &self.processor
    }

    pub fn compute_mel(&self, pcm: &[f32]) -> Result<Mel, Error> {
        self.processor.compute_mel(pcm).map_err(Error::Invalid)
    }

    pub fn encode_offline(&self, pcm: &[f32]) -> Result<Vec<f32>, Error> {
        let mel = self.compute_mel(pcm)?;
        self.encode_mel(&mel)
    }

    pub fn encode_offline_detailed(&self, pcm: &[f32]) -> Result<EncodingStages, Error> {
        let mel = self.compute_mel(pcm)?;
        self.encode_mel_detailed(&mel)
    }

    pub fn encode_mel(&self, mel: &Mel) -> Result<Vec<f32>, Error> {
        Ok(self.encode_mel_detailed(mel)?.embeddings)
    }

    pub fn encode_mel_detailed(&self, mel: &Mel) -> Result<EncodingStages, Error> {
        let frames = self.validate_mel(mel)?;
        let (conv, conv_frames) = frontend(
            &self.weights.conv1,
            &self.weights.conv2,
            mel.data(),
            self.dims.n_mel,
            frames,
            None,
        )?;
        if conv_frames == 0 {
            return Err(invalid("audio mel produced no encoder frames"));
        }
        let mut hidden = add_positions(
            &conv,
            conv_frames,
            0,
            self.dims.hidden,
            &self.weights.positions,
        )?;
        for block in &self.weights.blocks {
            let (next, _) = block_forward(&hidden, conv_frames, block, self.dims, None);
            hidden = next;
        }
        self.finish(hidden, conv, conv_frames, 0)
    }

    pub fn encode_mel_streaming(
        &self,
        mel: &Mel,
        prefix_extra_frames: usize,
        suffix_extra_frames: usize,
        cache: &mut EncoderCache,
    ) -> Result<EncodingStages, Error> {
        if cache.layer_count() != self.dims.layers {
            return Err(invalid(format!(
                "encoder cache has {} layers, expected {}",
                cache.layer_count(),
                self.dims.layers
            )));
        }
        let frames = self.validate_mel(mel)?;
        let (conv, conv_frames) = frontend(
            &self.weights.conv1,
            &self.weights.conv2,
            mel.data(),
            self.dims.n_mel,
            frames,
            Some((prefix_extra_frames, suffix_extra_frames)),
        )?;
        if conv_frames == 0 {
            return Err(invalid("audio mel produced no encoder frames"));
        }
        let offset = cache.len();
        let mut hidden = add_positions(
            &conv,
            conv_frames,
            offset,
            self.dims.hidden,
            &self.weights.positions,
        )?;
        for layer in 0..self.dims.layers {
            let past = cache.layers()[layer].as_ref();
            let (next, kv) = block_forward(
                &hidden,
                conv_frames,
                &self.weights.blocks[layer],
                self.dims,
                past,
            );
            cache.set_layer(layer, kv);
            hidden = next;
        }
        self.finish(hidden, conv, conv_frames, offset)
    }

    pub fn streaming(&self) -> Result<StreamingAudioEncoder<'_>, Error> {
        StreamingAudioEncoder::new(self)
    }

    pub(crate) fn streaming_mel(&self) -> Result<StreamingMel, Error> {
        self.processor.streaming().map_err(Error::Invalid)
    }

    fn validate_mel(&self, mel: &Mel) -> Result<usize, Error> {
        if mel.n_mel() != self.dims.n_mel {
            return Err(invalid(format!(
                "mel has {} bins, expected {}",
                mel.n_mel(),
                self.dims.n_mel
            )));
        }
        if mel.frames() == 0 {
            return Err(invalid("mel has no frames"));
        }
        let expected = self
            .dims
            .n_mel
            .checked_mul(mel.frames())
            .ok_or_else(|| invalid("mel size overflows"))?;
        if mel.data().len() != expected {
            return Err(invalid("mel data length does not match shape"));
        }
        Ok(mel.frames())
    }

    fn finish(
        &self,
        hidden: Vec<f32>,
        conv: Vec<f32>,
        frames: usize,
        position_offset: usize,
    ) -> Result<EncodingStages, Error> {
        let norm = &self.weights.post_norm;
        let normalized = layer_norm(
            &hidden,
            frames,
            self.dims.hidden,
            &norm.weight,
            &norm.bias,
            norm.epsilon,
        );
        let mut projected = self.weights.projector1.forward(&normalized, frames);
        relu_in_place(&mut projected);
        let projected = self.weights.projector2.forward(&projected, frames);
        let (embeddings, tokens) = avg_pool_time(
            &projected,
            frames,
            self.dims.output_hidden,
            self.dims.pool_kernel,
            self.dims.pool_stride,
        );
        Ok(EncodingStages {
            conv,
            frames,
            hidden: normalized,
            projected,
            embeddings,
            tokens,
            position_offset,
        })
    }
}

pub(crate) fn add_positions(
    conv: &[f32],
    frames: usize,
    offset: usize,
    width: usize,
    positions: &[f32],
) -> Result<Vec<f32>, Error> {
    if width == 0 || !positions.len().is_multiple_of(width) {
        return Err(invalid(
            "positional embedding width does not match hidden width",
        ));
    }
    let position_rows = positions.len() / width;
    let end = offset
        .checked_add(frames)
        .ok_or_else(|| invalid("position offset overflows"))?;
    if end > position_rows {
        return Err(invalid(format!(
            "audio encoder frames {end} exceed positional embedding rows {position_rows}"
        )));
    }
    if conv.len() != frames * width {
        return Err(invalid("convolution output length does not match frames"));
    }
    let mut hidden = vec![0.0f32; frames * width];
    for frame in 0..frames {
        let position_base = (offset + frame) * width;
        let row = frame * width;
        for index in 0..width {
            hidden[row + index] = conv[row + index] + positions[position_base + index];
        }
    }
    Ok(hidden)
}

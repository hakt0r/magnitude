use std::path::Path;

use magnitude_artifacts::gguf::{ByteOrder, Directory, Elements, GgufArtifact, Value};
use magnitude_artifacts::{AudioProcessorConfig, AudioStreamingConfig, AudioWindow};

use crate::conv::Conv1d;
use crate::decode::decode_f32;
use crate::error::{invalid, Error};
use crate::layout::{
    EncoderDims, CHUNK_MILLIS, CNN_REDUNDANCY_MILLIS, DYNAMIC_BUFFER_SECONDS, DYNAMIC_RANGE_DB,
    FIRST_CHUNK_MILLIS, GUARD_SECONDS, HOP_LENGTH, LAYER_NORM_EPSILON, LOG_FLOOR_DB, LOG_MINIMUM,
    NORMALIZATION_OFFSET, NORMALIZATION_SCALE, SAMPLE_RATE, SLIDE_STRIDE_SECONDS,
    SLIDE_TRIGGER_SECONDS,
};
use crate::ops::Linear;

#[derive(Clone, Debug)]
pub(crate) struct NormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub epsilon: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct BlockWeights {
    pub attn_ln: NormWeights,
    pub mlp_ln: NormWeights,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub fc1: Linear,
    pub fc2: Linear,
}

#[derive(Clone, Debug)]
pub(crate) struct EncoderWeights {
    pub conv1: Conv1d,
    pub conv2: Conv1d,
    pub positions: Vec<f32>,
    pub post_norm: NormWeights,
    pub blocks: Vec<BlockWeights>,
    pub projector1: Linear,
    pub projector2: Linear,
}

pub(crate) struct LoadedModel {
    pub dims: EncoderDims,
    pub weights: EncoderWeights,
    pub processor: AudioProcessorConfig,
}

pub(crate) fn load(path: &Path) -> Result<LoadedModel, Error> {
    let artifact = GgufArtifact::open(path)?;
    let directory = artifact.directory();
    directory.require_execution_byte_order()?;
    if directory.byte_order != ByteOrder::Little {
        return Err(invalid("audio GGUF must be little-endian"));
    }
    require_architecture(directory)?;
    let n_mel = metadata_usize(directory, "n_mel")?;
    let mel_bins = metadata_usize(directory, "n_fft")?;
    if mel_bins < 2 || mel_bins % 2 == 0 {
        return Err(invalid("audio metadata n_fft must be an odd mel bin count"));
    }
    let hidden = metadata_usize(directory, "d_model")?;
    let layers = metadata_usize(directory, "encoder_layers")?;
    let heads = metadata_usize(directory, "encoder_attention_heads")?;
    let ffn = metadata_usize(directory, "encoder_ffn_dim")?;
    let pool_step = metadata_usize(directory, "audio_pool_step")?;
    if hidden % heads != 0 {
        return Err(invalid("audio attention heads do not divide d_model"));
    }
    if let Some(value) = directory.value("num_hidden_layers") {
        if value.unsigned() != Some(layers as u64) {
            return Err(invalid("audio num_hidden_layers must match encoder_layers"));
        }
    }
    let expected_tensors = layers
        .checked_mul(15)
        .and_then(|count| count.checked_add(11))
        .ok_or_else(|| invalid("audio tensor count overflows"))?;
    if directory.tensors.len() != expected_tensors {
        return Err(invalid(format!(
            "audio GGUF holds {} tensors, expected {expected_tensors}",
            directory.tensors.len()
        )));
    }
    let stft_length = mel_bins
        .checked_sub(1)
        .and_then(|bins| bins.checked_mul(2))
        .ok_or_else(|| invalid("audio fft length overflows"))?;
    let filterbank = filters(directory, n_mel, mel_bins)?;
    let reader = Reader {
        artifact: &artifact,
        directory,
    };
    let conv1 = reader.conv("encoder.conv1", hidden, n_mel, 3, 1, 1)?;
    let conv2 = reader.conv("encoder.conv2", hidden, hidden, 3, 1, 2)?;
    let position_shape = reader.shape("encoder.positional_embedding")?;
    let position_rows = match position_shape.as_slice() {
        [rows, cols] if *cols == hidden && *rows > 0 => *rows,
        _ => {
            return Err(invalid(format!(
                "encoder.positional_embedding shape {position_shape:?} is not [rows, {hidden}]"
            )))
        }
    };
    let positions =
        reader.tensor_checked("encoder.positional_embedding", &[position_rows, hidden])?;
    let post_norm = reader.norm("encoder.ln_post", hidden)?;
    let mut blocks = Vec::with_capacity(layers);
    for layer in 0..layers {
        let prefix = format!("encoder.blocks.{layer}");
        blocks.push(BlockWeights {
            attn_ln: reader.norm(&format!("{prefix}.attn_ln"), hidden)?,
            mlp_ln: reader.norm(&format!("{prefix}.mlp_ln"), hidden)?,
            q: reader.linear(&format!("{prefix}.attn.query"), hidden, hidden, true)?,
            k: reader.linear(&format!("{prefix}.attn.key"), hidden, hidden, false)?,
            v: reader.linear(&format!("{prefix}.attn.value"), hidden, hidden, true)?,
            o: reader.linear(&format!("{prefix}.attn.out"), hidden, hidden, true)?,
            fc1: reader.linear(&format!("{prefix}.mlp.0"), ffn, hidden, true)?,
            fc2: reader.linear(&format!("{prefix}.mlp.2"), hidden, ffn, true)?,
        });
    }
    let projector_shape = reader.shape("audio_projector.linear1.weight")?;
    let output_hidden = match projector_shape.as_slice() {
        [outputs, inputs] if *inputs == hidden && *outputs > 0 => *outputs,
        _ => {
            return Err(invalid(format!(
            "audio_projector.linear1.weight shape {projector_shape:?} is not [outputs, {hidden}]"
        )))
        }
    };
    let projector1 = reader.linear("audio_projector.linear1", output_hidden, hidden, true)?;
    let projector2 = reader.linear(
        "audio_projector.linear2",
        output_hidden,
        output_hidden,
        true,
    )?;
    let dims = EncoderDims {
        n_mel,
        hidden,
        output_hidden,
        heads,
        head_dim: hidden / heads,
        ffn,
        layers,
        position_rows,
        pool_kernel: pool_step,
        pool_stride: pool_step,
    };
    let processor = AudioProcessorConfig {
        sample_rate: SAMPLE_RATE,
        n_mel,
        n_fft: stft_length,
        hop_length: HOP_LENGTH,
        window: AudioWindow::HannPeriodic,
        log_minimum: LOG_MINIMUM,
        log_floor_db: LOG_FLOOR_DB,
        dynamic_range_db: DYNAMIC_RANGE_DB,
        normalization_offset: NORMALIZATION_OFFSET,
        normalization_scale: NORMALIZATION_SCALE,
        filterbank,
        streaming: AudioStreamingConfig {
            chunk_millis: CHUNK_MILLIS,
            first_chunk_millis: FIRST_CHUNK_MILLIS,
            cnn_redundancy_millis: CNN_REDUNDANCY_MILLIS,
            dynamic_buffer_seconds: DYNAMIC_BUFFER_SECONDS,
            sliding_window: true,
            slide_trigger_seconds: SLIDE_TRIGGER_SECONDS,
            slide_stride_seconds: SLIDE_STRIDE_SECONDS,
            guard_seconds: GUARD_SECONDS,
        },
    };
    Ok(LoadedModel {
        dims,
        weights: EncoderWeights {
            conv1,
            conv2,
            positions,
            post_norm,
            blocks,
            projector1,
            projector2,
        },
        processor,
    })
}

fn require_architecture(directory: &Directory) -> Result<(), Error> {
    match directory
        .value("general.architecture")
        .and_then(Value::string)
    {
        Some("whisper") => Ok(()),
        Some(other) => Err(invalid(format!(
            "unsupported audio architecture {other:?}, expected whisper"
        ))),
        None => Err(invalid("audio GGUF is missing general.architecture")),
    }
}

fn metadata_usize(directory: &Directory, key: &str) -> Result<usize, Error> {
    let value = directory
        .value(key)
        .ok_or_else(|| invalid(format!("audio GGUF is missing metadata {key}")))?;
    let number = value
        .unsigned()
        .filter(|number| *number > 0)
        .ok_or_else(|| invalid(format!("audio metadata {key} must be a positive integer")))?;
    usize::try_from(number).map_err(|_| invalid(format!("audio metadata {key} exceeds host range")))
}

fn filters(directory: &Directory, n_mel: usize, bins: usize) -> Result<Vec<f32>, Error> {
    let Some(value) = directory.value("filters") else {
        return Err(invalid("audio GGUF is missing metadata filters"));
    };
    let Value::Array(array) = value else {
        return Err(invalid(
            "audio metadata filters must be an array of numbers",
        ));
    };
    let elements = array
        .elements()
        .map_err(|error| invalid(format!("audio metadata filters: {error}")))?;
    let Elements::Float(values) = elements else {
        return Err(invalid(
            "audio metadata filters must be an array of numbers",
        ));
    };
    let expected = n_mel
        .checked_mul(bins)
        .ok_or_else(|| invalid("audio filterbank size overflows"))?;
    if values.len() != expected || values.iter().any(|value| !value.is_finite()) {
        return Err(invalid(format!(
            "audio metadata filters holds {} values, expected {expected} finite values",
            values.len()
        )));
    }
    Ok(values.iter().map(|value| *value as f32).collect())
}

struct Reader<'a> {
    artifact: &'a GgufArtifact,
    directory: &'a Directory,
}

impl Reader<'_> {
    fn shape(&self, name: &str) -> Result<Vec<usize>, Error> {
        let tensor = self
            .directory
            .tensor(name)
            .ok_or_else(|| invalid(format!("audio GGUF is missing tensor {name}")))?;
        tensor
            .shape
            .iter()
            .map(|dimension| {
                usize::try_from(*dimension)
                    .map_err(|_| invalid(format!("tensor {name} dimension overflows")))
            })
            .collect()
    }

    fn tensor_checked(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, Error> {
        let slice = self.artifact.tensor(name)?;
        let shape = slice
            .shape
            .iter()
            .map(|dimension| {
                usize::try_from(*dimension)
                    .map_err(|_| invalid(format!("tensor {name} dimension overflows")))
            })
            .collect::<Result<Vec<usize>, Error>>()?;
        if shape != expected {
            return Err(Error::Shape {
                tensor: name.to_owned(),
                expected: expected.to_vec(),
                found: shape,
            });
        }
        let bytes = slice.read()?;
        let values = decode_f32(&bytes, slice.encoding, name)?;
        let count = expected
            .iter()
            .try_fold(1usize, |acc, dimension| acc.checked_mul(*dimension))
            .ok_or_else(|| invalid(format!("tensor {name} element count overflows")))?;
        if values.len() != count {
            return Err(invalid(format!(
                "tensor {name} decoded {} values, expected {count}",
                values.len()
            )));
        }
        Ok(values)
    }

    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>, Error> {
        let slice = self.artifact.tensor(name)?;
        let shape = slice
            .shape
            .iter()
            .map(|dimension| {
                usize::try_from(*dimension)
                    .map_err(|_| invalid(format!("tensor {name} dimension overflows")))
            })
            .collect::<Result<Vec<usize>, Error>>()?;
        let count = shape
            .iter()
            .try_fold(1usize, |acc, dimension| acc.checked_mul(*dimension))
            .ok_or_else(|| invalid(format!("tensor {name} element count overflows")))?;
        if count != len {
            return Err(Error::Shape {
                tensor: name.to_owned(),
                expected: vec![len],
                found: shape,
            });
        }
        let bytes = slice.read()?;
        let values = decode_f32(&bytes, slice.encoding, name)?;
        if values.len() != len {
            return Err(invalid(format!(
                "tensor {name} decoded {} values, expected {len}",
                values.len()
            )));
        }
        Ok(values)
    }

    fn norm(&self, name: &str, width: usize) -> Result<NormWeights, Error> {
        Ok(NormWeights {
            weight: self.vector(&format!("{name}.weight"), width)?,
            bias: self.vector(&format!("{name}.bias"), width)?,
            epsilon: LAYER_NORM_EPSILON,
        })
    }

    fn linear(
        &self,
        name: &str,
        output: usize,
        input: usize,
        with_bias: bool,
    ) -> Result<Linear, Error> {
        let weight = self.tensor_checked(&format!("{name}.weight"), &[output, input])?;
        let bias = if with_bias {
            self.vector(&format!("{name}.bias"), output)?
        } else {
            if self.directory.tensor(&format!("{name}.bias")).is_some() {
                return Err(invalid(format!("unexpected bias tensor {name}.bias")));
            }
            vec![0.0f32; output]
        };
        Ok(Linear::new(output, input, weight, bias))
    }

    fn conv(
        &self,
        name: &str,
        output: usize,
        input: usize,
        kernel: usize,
        padding: usize,
        stride: usize,
    ) -> Result<Conv1d, Error> {
        Ok(Conv1d {
            out_ch: output,
            in_ch: input,
            kernel,
            padding,
            stride,
            weight: self.tensor_checked(&format!("{name}.weight"), &[output, input, kernel])?,
            bias: self.vector(&format!("{name}.bias"), output)?,
        })
    }
}

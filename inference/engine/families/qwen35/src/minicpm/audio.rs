//! Whisper-medium audio encoder interpretation for MiniCPM-o 5.5.

use crate::{Error, invalid};
use magnitude_artifacts::{
    AudioProcessor, AudioWindow,
    gguf::{Directory, Elements, Value},
    media::{DType, PreparedMedia, PreparedTensor},
};
use magnitude_family_common::{Metadata, Tensors, array_elements};
use magnitude_family_contracts::{
    ActivationDType, AudioActivation, AudioAttention, AudioAttentionScale, AudioBlock,
    AudioContextMeta, AudioConv1d, AudioDescription, AudioFeedForward, AudioLinear, AudioNorm,
    AudioPool, AudioPositions, AudioPreprocessing, AudioStem, AudioStreaming, AudioTail,
    InputPreparationError, ModelDefinition, PreparedAudioInput, audio_clip_identity,
};

const WHISPER_ARCHITECTURE: &str = "whisper";
const SAMPLE_RATE: u64 = 16_000;
const STFT_HOP: u64 = 160;
const LAYER_NORM_EPSILON: f64 = 1e-5;
const POSITION_ROWS: u64 = 1500;
const KERNEL_SIZE: u64 = 3;
const KNOWN_METADATA: &[&str] = &[
    "encoder_attention_heads",
    "encoder_ffn_dim",
    "encoder_layers",
    "num_hidden_layers",
    "d_model",
    "audio_pool_step",
    "use_f16",
    "n_mel",
    "n_fft",
    "filters",
];

/// Turn one host-prepared audio clip (mel columns and its valid frame count)
/// into the encoder input and the content identity its span carries.
pub fn prepared_audio_input(
    definition: &ModelDefinition,
    media: &PreparedMedia,
) -> Result<(String, PreparedAudioInput), InputPreparationError> {
    let audio = definition
        .audio
        .as_ref()
        .ok_or(InputPreparationError::UnsupportedMedia)?;
    let config = audio
        .audio_processor_config()
        .map_err(|_| InputPreparationError::AudioGeometry)?;
    let processor =
        AudioProcessor::new(config).map_err(|_| InputPreparationError::AudioGeometry)?;
    if media.processor() != processor.identity() || media.tensors().len() != 2 {
        return Err(InputPreparationError::UnsupportedMedia);
    }
    let mel = tensor(media, "mel")?.clone();
    let valid = tensor(media, "valid_frames")?;
    let valid_frames = valid_frames(valid)?;
    let streaming =
        AudioContextMeta::new(0, 0, None).map_err(|_| InputPreparationError::AudioGeometry)?;
    let input =
        PreparedAudioInput::new(definition, mel.clone(), valid_frames, 0, streaming.clone())?;
    let identity = audio_clip_identity(processor.identity(), &mel, valid_frames, 0, &streaming);
    Ok((identity, input))
}

fn tensor<'a>(
    media: &'a PreparedMedia,
    name: &str,
) -> Result<&'a PreparedTensor, InputPreparationError> {
    media
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == name)
        .ok_or(InputPreparationError::AudioGeometry)
}

fn valid_frames(tensor: &PreparedTensor) -> Result<usize, InputPreparationError> {
    if tensor.dtype() != DType::I64 || tensor.shape() != [1] || tensor.data().len() != 8 {
        return Err(InputPreparationError::AudioGeometry);
    }
    let bytes: [u8; 8] = tensor
        .data()
        .try_into()
        .map_err(|_| InputPreparationError::AudioGeometry)?;
    usize::try_from(i64::from_le_bytes(bytes)).map_err(|_| InputPreparationError::AudioGeometry)
}

/// Interpret a MiniCPM-o Whisper audio encoder GGUF.
pub fn describe_audio(directory: &Directory) -> Result<Box<AudioDescription>, Error> {
    if directory
        .value("general.architecture")
        .and_then(Value::string)
        != Some(WHISPER_ARCHITECTURE)
    {
        return Err(invalid("audio component is not a Whisper encoder"));
    }
    reject_unknown_metadata(directory)?;
    let hidden = integer(directory, "d_model")?;
    let layers = integer(directory, "encoder_layers")?;
    if let Some(stored_layers) = directory.value("num_hidden_layers") {
        if stored_layers.unsigned() != Some(layers) {
            return Err(Error::metadata(
                "num_hidden_layers",
                "num_hidden_layers must match encoder_layers",
            ));
        }
    }
    if let Some(use_f16) = directory.value("use_f16") {
        if use_f16.unsigned().is_none() {
            return Err(Error::metadata(
                "use_f16",
                "use_f16 must be an unsigned integer",
            ));
        }
    }
    let heads = integer(directory, "encoder_attention_heads")?;
    let intermediate = integer(directory, "encoder_ffn_dim")?;
    let pool_step = integer(directory, "audio_pool_step")?;
    let n_mel = integer(directory, "n_mel")?;
    let mel_bins = integer(directory, "n_fft")?;
    if mel_bins < 2 || mel_bins % 2 == 0 {
        return Err(Error::metadata(
            "n_fft",
            "n_fft must be an odd mel bin count",
        ));
    }
    if hidden % heads != 0 {
        return Err(invalid("audio attention heads do not divide d_model"));
    }
    let stft_length = (mel_bins - 1) * 2;
    let filterbank = filters(directory, n_mel, mel_bins)?;
    let metadata = Metadata::new(directory, WHISPER_ARCHITECTURE);
    let mut tensors = Tensors::new(&metadata)?;
    let conv1 = AudioConv1d {
        weight: tensors.bind("encoder.conv1.weight", &[hidden, n_mel, KERNEL_SIZE])?,
        bias: tensors.bind("encoder.conv1.bias", &[hidden])?,
        stride: 1,
        padding: 1,
        activation: AudioActivation::GeluErf,
    };
    let conv2 = AudioConv1d {
        weight: tensors.bind("encoder.conv2.weight", &[hidden, hidden, KERNEL_SIZE])?,
        bias: tensors.bind("encoder.conv2.bias", &[hidden])?,
        stride: 2,
        padding: 1,
        activation: AudioActivation::GeluErf,
    };
    let positions = AudioPositions {
        table: tensors.bind("encoder.positional_embedding", &[POSITION_ROWS, hidden])?,
    };
    let mut blocks = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let prefix = format!("encoder.blocks.{layer}");
        let pre_attn_norm = norm(&mut tensors, &format!("{prefix}.attn_ln"), hidden)?;
        let attention = AudioAttention {
            heads,
            width: hidden / heads,
            query: linear(
                &mut tensors,
                &format!("{prefix}.attn.query"),
                hidden,
                hidden,
                true,
            )?,
            key: linear(
                &mut tensors,
                &format!("{prefix}.attn.key"),
                hidden,
                hidden,
                false,
            )?,
            value: linear(
                &mut tensors,
                &format!("{prefix}.attn.value"),
                hidden,
                hidden,
                true,
            )?,
            output: linear(
                &mut tensors,
                &format!("{prefix}.attn.out"),
                hidden,
                hidden,
                true,
            )?,
            scale: AudioAttentionScale::InverseSqrtWidth,
            bidirectional: true,
        };
        let pre_ffn_norm = norm(&mut tensors, &format!("{prefix}.mlp_ln"), hidden)?;
        let feed_forward = AudioFeedForward {
            up: linear(
                &mut tensors,
                &format!("{prefix}.mlp.0"),
                intermediate,
                hidden,
                true,
            )?,
            activation: AudioActivation::GeluErf,
            down: linear(
                &mut tensors,
                &format!("{prefix}.mlp.2"),
                hidden,
                intermediate,
                true,
            )?,
        };
        blocks.push(AudioBlock {
            pre_attn_norm,
            attention,
            pre_ffn_norm,
            feed_forward,
        });
    }
    let projector_shape = tensors.shape("audio_projector.linear1.weight")?;
    let output_hidden = match projector_shape {
        [outputs, inputs] if *inputs == hidden && *outputs > 0 => *outputs,
        _ => {
            return Err(invalid(
                "audio projector input width differs from the encoder width",
            ));
        }
    };
    let linear1 = linear(
        &mut tensors,
        "audio_projector.linear1",
        output_hidden,
        hidden,
        true,
    )?;
    let linear2 = linear(
        &mut tensors,
        "audio_projector.linear2",
        output_hidden,
        output_hidden,
        true,
    )?;
    let post_norm = norm(&mut tensors, "encoder.ln_post", hidden)?;
    tensors.finish()?;
    metadata.finish()?;
    let preprocessing = AudioPreprocessing {
        sample_rate: SAMPLE_RATE,
        n_mel,
        n_fft: stft_length,
        hop_length: STFT_HOP,
        window: AudioWindow::HannPeriodic,
        log_minimum: 1e-10,
        log_floor_db: -10.0,
        dynamic_range_db: 8.0,
        normalization_offset: 4.0,
        normalization_scale: 4.0,
        filterbank,
        streaming: AudioStreaming {
            chunk_millis: 1000,
            first_chunk_millis: 1035,
            cnn_redundancy_millis: 20,
            dynamic_buffer_seconds: 5,
            sliding_window: true,
            slide_trigger_seconds: 30,
            slide_stride_seconds: 10,
            guard_seconds: 1,
        },
    };
    let description = Box::new(AudioDescription {
        activation_dtype: ActivationDType::BF16,
        hidden,
        output_hidden,
        preprocessing,
        stem: AudioStem {
            conv1,
            conv2,
            positions,
        },
        blocks,
        tail: AudioTail {
            post_norm,
            projector: vec![linear1, linear2],
            projector_activation: AudioActivation::Relu,
            pool: AudioPool {
                kernel_size: pool_step,
                stride: pool_step,
            },
        },
    });
    description
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(description)
}

fn reject_unknown_metadata(directory: &Directory) -> Result<(), Error> {
    for entry in &directory.metadata {
        if entry.name.starts_with("general.") || KNOWN_METADATA.contains(&entry.name.as_str()) {
            continue;
        }
        return Err(Error::metadata(
            &entry.name,
            format!("unknown audio metadata {}", entry.name),
        ));
    }
    Ok(())
}

fn integer(directory: &Directory, key: &str) -> Result<u64, Error> {
    match directory.value(key) {
        Some(value) => value
            .unsigned()
            .filter(|value| *value > 0)
            .ok_or_else(|| Error::metadata(key, format!("{key} must be a positive integer"))),
        None => Err(Error::missing_metadata(key, format!("missing {key}"))),
    }
}

fn filters(directory: &Directory, n_mel: u64, bins: u64) -> Result<Vec<f32>, Error> {
    let value = directory
        .value("filters")
        .ok_or_else(|| Error::missing_metadata("filters", "missing filters"))?;
    let Value::Array(values) = value else {
        return Err(Error::metadata(
            "filters",
            "filters must be an array of finite numbers",
        ));
    };
    let elements = array_elements("filters", values)?;
    let Elements::Float(values) = elements else {
        return Err(Error::metadata(
            "filters",
            "filters must be an array of finite numbers",
        ));
    };
    let expected = n_mel
        .checked_mul(bins)
        .ok_or_else(|| invalid("audio filterbank dimensions overflow"))?;
    if values.len() as u64 != expected || values.iter().any(|value| !value.is_finite()) {
        return Err(Error::metadata(
            "filters",
            "filters must hold n_mel * n_fft_bins finite numbers",
        ));
    }
    Ok(values.iter().map(|value| *value as f32).collect())
}

fn norm(tensors: &mut Tensors, name: &str, width: u64) -> Result<AudioNorm, Error> {
    Ok(AudioNorm {
        weight: tensors.bind(&format!("{name}.weight"), &[width])?,
        bias: tensors.bind(&format!("{name}.bias"), &[width])?,
        epsilon: LAYER_NORM_EPSILON,
    })
}

fn linear(
    tensors: &mut Tensors,
    name: &str,
    outputs: u64,
    inputs: u64,
    bias: bool,
) -> Result<AudioLinear, Error> {
    let weight = tensors.bind(&format!("{name}.weight"), &[outputs, inputs])?;
    let bias = if bias {
        Some(tensors.bind(&format!("{name}.bias"), &[outputs])?)
    } else {
        None
    };
    Ok(AudioLinear { weight, bias })
}

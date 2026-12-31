//! Audio encoder description data types.

use crate::{ActivationDType, LinearPart, NormPart, WeightDescriptor};
use magnitude_artifacts::AudioWindow;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioActivation {
    /// `0.5 x (1 + erf(x / √2))`.
    GeluErf,
    /// `max(x, 0)`.
    Relu,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioStreaming {
    pub chunk_millis: u64,
    pub first_chunk_millis: u64,
    pub cnn_redundancy_millis: u64,
    pub dynamic_buffer_seconds: u64,
    pub sliding_window: bool,
    pub slide_trigger_seconds: u64,
    pub slide_stride_seconds: u64,
    pub guard_seconds: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioPreprocessing {
    pub sample_rate: u64,
    pub n_mel: u64,
    pub n_fft: u64,
    pub hop_length: u64,
    pub window: AudioWindow,
    pub log_minimum: f64,
    pub log_floor_db: f64,
    pub dynamic_range_db: f64,
    pub normalization_offset: f64,
    pub normalization_scale: f64,
    /// `[n_mel, n_fft / 2 + 1]`, row-major mel bins.
    pub filterbank: Vec<f32>,
    pub streaming: AudioStreaming,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioConv1d {
    /// `[outputs, inputs, kernel]`.
    pub weight: WeightDescriptor,
    /// `[outputs]`.
    pub bias: WeightDescriptor,
    pub stride: u64,
    pub padding: u64,
    pub activation: AudioActivation,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioPositions {
    /// `[rows, hidden]`.
    pub table: WeightDescriptor,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioStem {
    pub conv1: AudioConv1d,
    pub conv2: AudioConv1d,
    pub positions: AudioPositions,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioNorm {
    /// `[hidden]`.
    pub weight: WeightDescriptor,
    /// `[hidden]`.
    pub bias: WeightDescriptor,
    pub epsilon: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioLinear {
    /// `[outputs, inputs]`.
    pub weight: WeightDescriptor,
    /// `[outputs]`.
    pub bias: Option<WeightDescriptor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioAttentionScale {
    /// `1 / √width`.
    InverseSqrtWidth,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioAttention {
    pub heads: u64,
    pub width: u64,
    pub query: AudioLinear,
    pub key: AudioLinear,
    pub value: AudioLinear,
    pub output: AudioLinear,
    pub scale: AudioAttentionScale,
    pub bidirectional: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioFeedForward {
    pub up: AudioLinear,
    pub activation: AudioActivation,
    pub down: AudioLinear,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioBlock {
    pub pre_attn_norm: AudioNorm,
    pub attention: AudioAttention,
    pub pre_ffn_norm: AudioNorm,
    pub feed_forward: AudioFeedForward,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioPool {
    pub kernel_size: u64,
    pub stride: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioTail {
    pub post_norm: AudioNorm,
    /// Projector linear stages applied in order, with `projector_activation`
    /// between consecutive stages.
    pub projector: Vec<AudioLinear>,
    pub projector_activation: AudioActivation,
    pub pool: AudioPool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioDescription {
    /// Encoder activation precision; weights are imported from whichever
    /// F16/F32 tensors the component stores. MiniCPM-o runs its bfloat16
    /// model in this precision, so the oracle's bfloat16 tolerances apply.
    pub activation_dtype: ActivationDType,
    pub hidden: u64,
    pub output_hidden: u64,
    pub preprocessing: AudioPreprocessing,
    pub stem: AudioStem,
    pub blocks: Vec<AudioBlock>,
    pub tail: AudioTail,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioConvSite {
    Stem1,
    Stem2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioConvPart {
    Weight,
    Bias,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioNormSite {
    AttentionInput,
    FeedForwardInput,
    Post,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioLinearSite {
    Query,
    Key,
    Value,
    AttentionOutput,
    Up,
    Down,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioWeight {
    Position,
    Conv {
        site: AudioConvSite,
        part: AudioConvPart,
    },
    Norm {
        site: AudioNormSite,
        part: NormPart,
    },
    Linear {
        site: AudioLinearSite,
        part: LinearPart,
    },
    Projector {
        stage: u32,
        part: LinearPart,
    },
}

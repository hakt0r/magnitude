//! The Whisper audio encoder as a program of audio operators: the strided
//! convolution stem, the absolute position table, the centered layer norms,
//! the dense projections with their activations and residuals, the
//! bidirectional multi-head attention and the final projection and average
//! pooling. The norm, linear, attention and pool entries are the vision
//! tower's (`vision.seismic`); the convolution and position entries are the
//! audio-specific ones (`audio.seismic`).

mod build;
mod builder;

pub use build::audio_program;

use crate::programs::graph::facts::Numbers;
use magnitude_family_contracts::{
    AudioActivation, AudioWeight, LinearPart, NormPart, WeightKind, WeightRole, WeightScope,
};
use seismic::Element;

pub const AUDIO_ACTIVATION_NONE: i32 = 0;
pub const AUDIO_ACTIVATION_GELU_ERF: i32 = 2;
pub const AUDIO_ACTIVATION_RELU: i32 = 6;

pub fn audio_activation_code(activation: AudioActivation) -> i32 {
    match activation {
        AudioActivation::GeluErf => AUDIO_ACTIVATION_GELU_ERF,
        AudioActivation::Relu => AUDIO_ACTIVATION_RELU,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioEntry {
    ConvStem,
    Norm,
    Linear,
    Attention,
    Pool,
    Position,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AudioKernel {
    pub entry: AudioEntry,
    pub elements: Vec<(&'static str, Element)>,
    pub statics: Vec<(&'static str, u64)>,
}

impl AudioKernel {
    pub fn dimension(&self, name: &str) -> Option<u64> {
        self.statics
            .iter()
            .find(|(bound, _)| *bound == name)
            .map(|(_, value)| *value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioValue {
    Mel,
    Result(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub enum AudioOperands {
    ConvStem {
        source: AudioValue,
        weight: WeightRole,
        bias: WeightRole,
        stride: u64,
        padding: u64,
        activation: i32,
    },
    Norm {
        source: AudioValue,
        weight: WeightRole,
        bias: WeightRole,
        epsilon: f32,
    },
    Linear {
        x: AudioValue,
        weight: WeightRole,
        bias: Option<WeightRole>,
        residual: Option<AudioValue>,
        activation: i32,
    },
    Attention {
        query: AudioValue,
        key: AudioValue,
        value: AudioValue,
    },
    Pool {
        source: AudioValue,
        weight: f32,
        stride: u64,
    },
    Position {
        source: AudioValue,
        table: WeightRole,
    },
}

impl<R> Numbers<R> for AudioOperands {
    type Of<E> = AudioOperands;
    fn map<E>(self, _f: &mut impl FnMut(R) -> E) -> AudioOperands {
        self
    }
}

impl AudioOperands {
    pub fn weights(&self) -> Vec<WeightRole> {
        match self {
            Self::ConvStem { weight, bias, .. } | Self::Norm { weight, bias, .. } => {
                vec![*weight, *bias]
            }
            Self::Linear { weight, bias, .. } => std::iter::once(*weight).chain(*bias).collect(),
            Self::Position { table, .. } => vec![*table],
            Self::Attention { .. } | Self::Pool { .. } => Vec::new(),
        }
    }

    pub fn values(&self) -> Vec<AudioValue> {
        match self {
            Self::ConvStem { source, .. } => vec![*source],
            Self::Norm { source, .. }
            | Self::Pool { source, .. }
            | Self::Position { source, .. } => vec![*source],
            Self::Linear { x, residual, .. } => std::iter::once(*x).chain(*residual).collect(),
            Self::Attention { query, key, value } => vec![*query, *key, *value],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioOp {
    pub kernel: AudioKernel,
    pub width: u64,
    pub operands: AudioOperands,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioProgram {
    pub ops: Vec<AudioOp>,
    pub mel_channels: u64,
}

impl AudioProgram {
    pub fn kernels(&self) -> Vec<&AudioKernel> {
        let mut kernels: Vec<&AudioKernel> = Vec::new();
        for op in &self.ops {
            if !kernels.contains(&&op.kernel) {
                kernels.push(&op.kernel);
            }
        }
        kernels
    }
}

pub(super) fn role(scope: WeightScope, weight: AudioWeight) -> WeightRole {
    WeightRole {
        scope,
        kind: WeightKind::Audio(weight),
    }
}

pub(super) fn conv_role(
    site: magnitude_family_contracts::AudioConvSite,
    part: magnitude_family_contracts::AudioConvPart,
) -> WeightRole {
    role(WeightScope::AudioStem, AudioWeight::Conv { site, part })
}

pub(super) fn norm_role(
    scope: WeightScope,
    site: magnitude_family_contracts::AudioNormSite,
    part: NormPart,
) -> WeightRole {
    role(scope, AudioWeight::Norm { site, part })
}

pub(super) fn linear_role(
    scope: WeightScope,
    site: magnitude_family_contracts::AudioLinearSite,
    part: LinearPart,
) -> WeightRole {
    role(scope, AudioWeight::Linear { site, part })
}

pub(super) fn projector_role(stage: u32, part: LinearPart) -> WeightRole {
    role(
        WeightScope::AudioProjector,
        AudioWeight::Projector { stage, part },
    )
}

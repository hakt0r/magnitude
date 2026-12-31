//! TTS component description data types.

use crate::{ActivationDType, Token2WavDescription, WeightDescriptor};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TtsLinear {
    /// `[outputs, inputs]`.
    pub weight: WeightDescriptor,
    /// `[outputs]`.
    pub bias: Option<WeightDescriptor>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TtsLayer {
    /// `[hidden]`.
    pub attention_norm: WeightDescriptor,
    /// `[hidden]`.
    pub feed_forward_norm: WeightDescriptor,
    pub query: TtsLinear,
    pub key: TtsLinear,
    pub value: TtsLinear,
    pub output: TtsLinear,
    pub gate: TtsLinear,
    pub up: TtsLinear,
    pub down: TtsLinear,
}

/// The MiniCPM-o 5.5 TTS decoder: a small Llama over three embeddings and a
/// semantic projector that merges companion-LLM hidden rows into text
/// embeddings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TtsDescription {
    pub activation_dtype: ActivationDType,
    pub hidden: u64,
    pub intermediate: u64,
    pub layers: Vec<TtsLayer>,
    pub heads: u64,
    pub head_width: u64,
    pub context_limit: u64,
    /// Companion-LLM hidden width the semantic projector reads.
    pub projector_input: u64,
    pub text_vocabulary: u64,
    pub audio_vocabulary: u64,
    pub rope_base: f64,
    pub rms_epsilon: f64,
    pub condition_epsilon: f64,
    pub text_eos: u64,
    pub audio_bos: u64,
    pub audio_eos: u64,
    pub max_new_tokens: u64,
    pub temperature: f64,
    pub repetition_penalty: f64,
    /// `[hidden]`.
    pub output_norm: WeightDescriptor,
    /// `[text_vocabulary, hidden]`.
    pub text_embedding: WeightDescriptor,
    /// `[audio_vocabulary, hidden]`.
    pub audio_embedding: WeightDescriptor,
    /// `[audio_vocabulary, hidden]`.
    pub audio_head: WeightDescriptor,
    /// Semantic projector stages applied in order, with ReLU between stages:
    /// `projector_input` → hidden.
    pub projector: Vec<TtsLinear>,
    /// The token2wav synthesis component paired with this decoder.
    #[serde(default)]
    pub token2wav: Option<Box<Token2WavDescription>>,
}

mod condition;
mod error;
mod layer;
mod llama;
mod rope;
mod sampling;
mod weights;

use std::path::Path;

pub use error::Error;
pub use sampling::SamplingParams;

use condition::{build_condition, SemanticProjector};
use llama::{LlamaCache, LlamaWeights};
use rope::Rope;
use sampling::Rng;
use weights::{Embedding, GgufReader, Linear};

pub const HIDDEN: usize = 768;
pub const LLM_DIM: usize = 2048;
pub const NUM_LAYERS: usize = 20;
pub const NUM_HEADS: usize = 12;
pub const HEAD_DIM: usize = 64;
pub const INTERMEDIATE: usize = 3072;
pub const NUM_TEXT_TOKENS: usize = 248_144;
pub const NUM_AUDIO_TOKENS: usize = 6562;
pub const TEXT_EOS: u32 = 248_101;
pub const AUDIO_BOS: u32 = 248_100;
pub const AUDIO_EOS: u16 = 6561;
pub const RMS_EPS: f32 = 1e-6;
pub const PROJECTOR_EPS: f32 = 1e-12;
pub const ROPE_THETA: f32 = 10_000.0;

pub struct TtsModel {
    llama: LlamaWeights,
    emb_text: Embedding,
    emb_code: Embedding,
    head_code: Linear,
    projector: SemanticProjector,
    rope: Rope,
    cache: LlamaCache,
    text_start_pos: usize,
}

impl TtsModel {
    /// Opens the TTS GGUF and, optionally, verifies the projector GGUF.
    /// When `projector_gguf` is given its `linear1`/`linear2` tensors must
    /// match `projector_semantic.*` in the TTS file exactly.
    pub fn open(tts_gguf: impl AsRef<Path>, projector_gguf: Option<&Path>) -> Result<Self, Error> {
        let reader = GgufReader::open(tts_gguf)?;
        let llama = LlamaWeights::load(&reader)?;
        let emb_text = reader.embedding("emb_text.weight", NUM_TEXT_TOKENS, HIDDEN)?;
        let emb_code = reader.embedding("emb_code.0.weight", NUM_AUDIO_TOKENS, HIDDEN)?;
        let head_code = reader.linear_no_bias("head_code.0", NUM_AUDIO_TOKENS, HIDDEN)?;
        let projector = SemanticProjector::load(&reader, "projector_semantic")?;
        if let Some(path) = projector_gguf {
            let proj_reader = GgufReader::open(path)?;
            let provided = SemanticProjector::load(&proj_reader, "")?;
            if !projector.same_params(&provided) {
                return Err(Error::Invalid(
                    "projector GGUF tensors differ from tts projector_semantic".to_string(),
                ));
            }
        }
        Ok(Self {
            llama,
            emb_text,
            emb_code,
            head_code,
            projector,
            rope: Rope::new(HEAD_DIM, ROPE_THETA),
            cache: LlamaCache::new(),
            text_start_pos: 0,
        })
    }

    /// Builds `[merged_text | text_eos? | audio_bos]` as `[T, 768]` row-major.
    /// `text_eos` is emitted only when both `end_of_turn` and
    /// `append_text_eos` are true, matching `build_tts_condition`.
    pub fn condition(
        &self,
        text_ids: &[u32],
        llm_hidden: &[f32],
        end_of_turn: bool,
        append_text_eos: bool,
    ) -> Result<Vec<f32>, Error> {
        build_condition(
            &self.emb_text,
            &self.projector,
            text_ids,
            llm_hidden,
            end_of_turn,
            append_text_eos,
        )
    }

    /// Generates one duplex chunk from a prebuilt condition. KV cache and
    /// `text_start_pos` persist across calls until [`Self::reset_turn`].
    pub fn generate_chunk(
        &mut self,
        condition: &[f32],
        params: &SamplingParams,
    ) -> Result<Vec<u16>, Error> {
        validate_params(params)?;
        if condition.is_empty() || !condition.len().is_multiple_of(HIDDEN) {
            return Err(Error::Invalid(format!(
                "condition has {} values, expected a positive multiple of {HIDDEN}",
                condition.len()
            )));
        }
        if self.cache.seq_len() != self.text_start_pos {
            return Err(Error::Invalid(format!(
                "KV cache length {} does not match text_start_pos {}",
                self.cache.seq_len(),
                self.text_start_pos
            )));
        }
        let condition_len = condition.len() / HIDDEN;
        if params.max_new_token == 0 {
            return Ok(Vec::new());
        }
        let base_pos = self.text_start_pos;
        let mut generated: Vec<u16> = Vec::new();
        let mut rng = Rng::new(params.seed);
        let mut stopped_on_eos = false;
        for step in 0..params.max_new_token {
            let hidden = if step == 0 {
                let out = self.forward_tokens(condition, condition_len, base_pos)?;
                out[(condition_len - 1) * HIDDEN..].to_vec()
            } else {
                let previous = *generated
                    .last()
                    .ok_or_else(|| Error::Invalid("missing previous audio token".to_string()))?;
                let embedding = self.emb_code.row(previous as u32)?.to_vec();
                let position = base_pos + condition_len + step - 1;
                self.forward_tokens(&embedding, 1, position)?
            };
            let last_hidden = &hidden[hidden.len() - HIDDEN..];
            let mut logits = self.head_code.forward_row(last_hidden);
            let token = sampling::select_token(&mut logits, &generated, step, params, &mut rng);
            if token == AUDIO_EOS as usize {
                stopped_on_eos = true;
                break;
            }
            generated.push(token as u16);
        }
        if !stopped_on_eos && generated.len() == params.max_new_token {
            if let Some(&last) = generated.last() {
                let embedding = self.emb_code.row(last as u32)?.to_vec();
                let position = base_pos + condition_len + generated.len() - 1;
                let _ = self.forward_tokens(&embedding, 1, position)?;
            }
        }
        self.text_start_pos += condition_len + generated.len();
        Ok(generated)
    }

    /// Builds the condition from text tokens and LLM hidden rows, generates a
    /// chunk, and resets the turn state when `end_of_turn` is true.
    pub fn generate_chunk_with_inputs(
        &mut self,
        text_ids: &[u32],
        llm_hidden: &[f32],
        end_of_turn: bool,
        append_text_eos: bool,
        params: &SamplingParams,
    ) -> Result<Vec<u16>, Error> {
        let condition = self.condition(text_ids, llm_hidden, end_of_turn, append_text_eos)?;
        let tokens = self.generate_chunk(&condition, params)?;
        if end_of_turn {
            self.reset_turn();
        }
        Ok(tokens)
    }

    pub fn reset_turn(&mut self) {
        self.cache.clear();
        self.text_start_pos = 0;
    }

    pub fn reset_session(&mut self) {
        self.reset_turn();
    }

    fn forward_tokens(
        &mut self,
        x: &[f32],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<Vec<f32>, Error> {
        let Self {
            llama, cache, rope, ..
        } = self;
        llama.forward(x, seq_len, start_pos, cache, rope)
    }
}

fn validate_params(params: &SamplingParams) -> Result<(), Error> {
    if !params.temperature.is_finite() {
        return Err(Error::Invalid(format!(
            "temperature {} is not finite",
            params.temperature
        )));
    }
    if !(params.repetition_penalty.is_finite() && params.repetition_penalty > 0.0) {
        return Err(Error::Invalid(format!(
            "repetition_penalty {} must be finite and positive",
            params.repetition_penalty
        )));
    }
    if let Some(top_p) = params.top_p {
        if !(top_p.is_finite() && top_p > 0.0 && top_p <= 1.0) {
            return Err(Error::Invalid(format!("top_p {top_p} must be in (0, 1]")));
        }
    }
    if let Some(min_p) = params.min_p {
        if !(min_p.is_finite() && (0.0..=1.0).contains(&min_p)) {
            return Err(Error::Invalid(format!("min_p {min_p} must be in [0, 1]")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{select_token, Rng};

    #[test]
    fn validate_params_rejects_non_finite_and_out_of_range() {
        assert!(validate_params(&SamplingParams::default()).is_ok());
        assert!(validate_params(&SamplingParams::duplex()).is_ok());
        let bad_temperature = SamplingParams {
            temperature: f32::NAN,
            ..SamplingParams::default()
        };
        assert!(validate_params(&bad_temperature).is_err());
        let bad_penalty = SamplingParams {
            repetition_penalty: 0.0,
            ..SamplingParams::default()
        };
        assert!(validate_params(&bad_penalty).is_err());
        let bad_top_p = SamplingParams {
            top_p: Some(0.0),
            ..SamplingParams::default()
        };
        assert!(validate_params(&bad_top_p).is_err());
        let bad_min_p = SamplingParams {
            min_p: Some(1.5),
            ..SamplingParams::default()
        };
        assert!(validate_params(&bad_min_p).is_err());
    }

    #[test]
    fn eos_mask_applies_before_top_p_filtering() {
        let params = SamplingParams {
            greedy: false,
            temperature: 1.0,
            top_p: Some(0.5),
            top_k: None,
            min_p: None,
            min_tokens_to_keep: 1,
            force_no_stop: true,
            ..SamplingParams::default()
        };
        let mut logits = vec![f32::NEG_INFINITY; NUM_AUDIO_TOKENS];
        logits[0] = 1.0;
        logits[1] = 0.9;
        logits[AUDIO_EOS as usize] = 100.0;
        let token = select_token(&mut logits, &[], 0, &params, &mut Rng::new(0));
        assert_eq!(token, 0);
        assert!(logits[0].is_finite());
    }
}

//! The TTS decoder component: MiniCPM-o's speech-token generator described as
//! data.

pub use crate::tts_types::*;

use crate::{checked_product, expect_shape, DefinitionError};

impl TtsDescription {
    /// The input width of the first semantic projector stage.
    pub fn projector_inputs(&self) -> u64 {
        self.projector
            .first()
            .and_then(|stage| stage.weight.shape.get(1).copied())
            .unwrap_or(0)
    }

    pub fn validate(&self) -> Result<(), DefinitionError> {
        if self.hidden == 0 || self.intermediate == 0 || self.layers.is_empty() {
            return Err(DefinitionError::new("invalid TTS decoder geometry"));
        }
        let inner = checked_product(&[self.heads, self.head_width])?;
        if self.heads == 0
            || self.head_width == 0
            || !self.head_width.is_multiple_of(2)
            || inner != self.hidden
        {
            return Err(DefinitionError::new("invalid TTS attention geometry"));
        }
        if self.context_limit == 0
            || self.projector_input == 0
            || self.text_vocabulary == 0
            || self.audio_vocabulary == 0
            || self.max_new_tokens == 0
        {
            return Err(DefinitionError::new("invalid TTS sequence geometry"));
        }
        if !self.rope_base.is_finite()
            || self.rope_base <= 0.0
            || !self.rms_epsilon.is_finite()
            || self.rms_epsilon <= 0.0
            || !self.condition_epsilon.is_finite()
            || self.condition_epsilon <= 0.0
            || !self.temperature.is_finite()
            || self.temperature < 0.0
            || !self.repetition_penalty.is_finite()
            || self.repetition_penalty <= 0.0
        {
            return Err(DefinitionError::new("invalid TTS numerical settings"));
        }
        if self.text_eos >= self.text_vocabulary
            || self.audio_bos >= self.text_vocabulary
            || self.audio_eos >= self.audio_vocabulary
        {
            return Err(DefinitionError::new("TTS special token outside vocabulary"));
        }
        let hidden = self.hidden;
        let intermediate = self.intermediate;
        for layer in &self.layers {
            expect_shape(&layer.attention_norm, &[hidden], "TTS attention norm")?;
            expect_shape(&layer.feed_forward_norm, &[hidden], "TTS feed-forward norm")?;
            layer.query.validate(hidden, hidden, false, "TTS query")?;
            layer.key.validate(hidden, hidden, false, "TTS key")?;
            layer.value.validate(hidden, hidden, false, "TTS value")?;
            layer
                .output
                .validate(hidden, hidden, false, "TTS attention output")?;
            layer
                .gate
                .validate(intermediate, hidden, false, "TTS gate")?;
            layer.up.validate(intermediate, hidden, false, "TTS up")?;
            layer
                .down
                .validate(hidden, intermediate, false, "TTS down")?;
        }
        expect_shape(&self.output_norm, &[hidden], "TTS output norm")?;
        expect_shape(
            &self.text_embedding,
            &[self.text_vocabulary, hidden],
            "TTS text embedding",
        )?;
        expect_shape(
            &self.audio_embedding,
            &[self.audio_vocabulary, hidden],
            "TTS audio embedding",
        )?;
        expect_shape(
            &self.audio_head,
            &[self.audio_vocabulary, hidden],
            "TTS audio head",
        )?;
        if self.projector.is_empty() {
            return Err(DefinitionError::new(
                "a TTS semantic projector needs at least one stage",
            ));
        }
        let mut width = self.projector_input;
        for stage in &self.projector {
            let outputs = stage.weight.shape.first().copied().unwrap_or(0);
            if outputs == 0 {
                return Err(DefinitionError::new("invalid TTS projector width"));
            }
            stage.validate(outputs, width, true, "TTS projector")?;
            width = outputs;
        }
        if width != hidden {
            return Err(DefinitionError::new(
                "the last TTS projector stage must produce the decoder width",
            ));
        }
        if let Some(token2wav) = &self.token2wav {
            token2wav.validate()?;
        }
        Ok(())
    }
}

impl TtsLinear {
    pub fn outputs(&self) -> u64 {
        self.weight.shape.first().copied().unwrap_or(0)
    }

    pub fn inputs(&self) -> u64 {
        self.weight.shape.get(1).copied().unwrap_or(0)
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
}

//! The MiniCPM-o TTS decoder component: Seismic graphs on the session device,
//! persistent KV across duplex units and audio-token sampling.

mod condition;
mod decoder;
mod decoder_build;
mod decoder_kernels;
mod graph;

use condition::{ConditionGraph, EmbedGraph};
use decoder::DecoderGraph;
use magnitude_artifacts::gguf::GgufArtifact;
use magnitude_family_contracts::TtsDescription;
use seismic::{Charges, Device};

/// One text token in a TTS condition: a spoken token carries the companion
/// LLM's hidden row the semantic projector merges into its embedding.
pub struct TtsConditionToken<'a> {
    pub token: u32,
    pub hidden: Option<&'a [f32]>,
}

/// The condition tokens of one TTS unit and whether the turn ends here.
pub struct TtsChunkInput<'a> {
    pub tokens: &'a [TtsConditionToken<'a>],
    pub end_of_turn: bool,
}

/// Audio-token sampling settings. `seed` 0 keeps the session's stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TtsSampling {
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

/// The audio tokens a TTS unit produced and the decoder's last hidden row.
#[derive(Clone, Debug, PartialEq)]
pub struct TtsChunk {
    pub audio_tokens: Vec<u32>,
    pub hidden: Vec<f32>,
}

pub(crate) struct TtsEngine {
    description: TtsDescription,
    charges: Charges,
    condition: ConditionGraph,
    embed: EmbedGraph,
    decoder: DecoderGraph,
    position: u64,
    rng: u64,
}

impl TtsEngine {
    pub(crate) fn open(
        device: &Device,
        charges: &Charges,
        artifact: &GgufArtifact,
        description: &TtsDescription,
    ) -> Result<Box<Self>, String> {
        let condition = ConditionGraph::build(device, artifact, description, charges)?;
        let embed = EmbedGraph::build(device, artifact, description, charges)?;
        let decoder = DecoderGraph::build(device, artifact, description, charges)?;
        Ok(Box::new(Self {
            description: description.clone(),
            charges: charges.share(),
            condition,
            embed,
            decoder,
            position: 0,
            rng: 0x9E37_79B9_7F4A_7C15,
        }))
    }

    pub(crate) fn reset(&mut self) {
        self.position = 0;
    }

    pub(crate) fn run_chunk(
        &mut self,
        input: &TtsChunkInput<'_>,
        sampling: Option<TtsSampling>,
    ) -> Result<TtsChunk, String> {
        let sampling = sampling.unwrap_or(TtsSampling {
            temperature: self.description.temperature as f32,
            repetition_penalty: self.description.repetition_penalty as f32,
            seed: 0,
        });
        if sampling.seed != 0 {
            self.rng = sampling.seed;
        }
        let turn_start = self.position == 0;
        let hidden_dim = self.description.projector_input as usize;
        let zeros = vec![0.0f32; hidden_dim];
        let mut condition_rows = Vec::with_capacity(input.tokens.len() + 2);
        for row in input.tokens {
            let (hidden, spoken) = match row.hidden {
                Some(hidden) => (hidden, true),
                None => (zeros.as_slice(), false),
            };
            condition_rows.push(
                self.condition
                    .run(&self.charges, hidden, row.token, spoken)?,
            );
        }
        if input.end_of_turn {
            condition_rows.push(self.condition.run(
                &self.charges,
                &zeros,
                self.description.text_eos as u32,
                false,
            )?);
        }
        condition_rows.push(self.condition.run(
            &self.charges,
            &zeros,
            self.description.audio_bos as u32,
            false,
        )?);
        self.run_condition_rows(&condition_rows, input.end_of_turn, turn_start, sampling)
    }

    /// Run one chunk from fully materialized condition rows: prefill them, then
    /// sample and feed audio tokens up to the unit budget.
    fn run_condition_rows(
        &mut self,
        condition_rows: &[Vec<f32>],
        end_of_turn: bool,
        turn_start: bool,
        sampling: TtsSampling,
    ) -> Result<TtsChunk, String> {
        let needed = condition_rows.len() as u64;
        if self.position.saturating_add(needed) > self.description.context_limit {
            return Err("the TTS decoder context is exhausted".to_owned());
        }
        let mut logits = Vec::new();
        let mut hidden = Vec::new();
        for row in condition_rows {
            let position = self.position as u32;
            self.position += 1;
            let (row_logits, row_hidden) = self.decoder.run(&self.charges, row, position)?;
            logits = row_logits;
            hidden = row_hidden;
        }
        let eos = self.description.audio_eos as usize;
        let max_new = self.description.max_new_tokens as usize;
        let min_new = if end_of_turn || turn_start {
            0
        } else {
            max_new
        };
        let mut generated = Vec::new();
        for step in 0..max_new {
            let token = self.sample(&logits, &generated, &sampling, eos, step < min_new);
            if token as usize == eos || step + 1 >= max_new {
                break;
            }
            if self.position >= self.description.context_limit {
                break;
            }
            let embedding = self.embed.run(&self.charges, token)?;
            let position = self.position as u32;
            self.position += 1;
            let (next_logits, next_hidden) =
                self.decoder.run(&self.charges, &embedding, position)?;
            generated.push(token);
            logits = next_logits;
            hidden = next_hidden;
        }
        if end_of_turn {
            self.position = 0;
        }
        Ok(TtsChunk {
            audio_tokens: generated,
            hidden,
        })
    }

    fn sample(
        &mut self,
        logits: &[f32],
        generated: &[u32],
        sampling: &TtsSampling,
        eos: usize,
        suppress_eos: bool,
    ) -> u32 {
        // The duplex chunk policy (official `generate_chunk` / `TTSGraphRunner`):
        // temperature scaling, then `RepetitionPenaltyLogitsProcessor` over the
        // unique tokens this chunk generated, then a full-vocabulary multinomial.
        // No top-k/top-p warpers apply on the streaming path.
        let mut adjusted = logits.to_vec();
        if sampling.temperature > 0.0 {
            let scale = 1.0 / sampling.temperature;
            for value in &mut adjusted {
                *value *= scale;
            }
        }
        let penalty = sampling.repetition_penalty;
        if penalty != 1.0 {
            for (index, &token) in generated.iter().enumerate() {
                if generated[..index].contains(&token) {
                    continue;
                }
                if let Some(value) = adjusted.get_mut(token as usize) {
                    if *value < 0.0 {
                        *value *= penalty;
                    } else {
                        *value /= penalty;
                    }
                }
            }
        }
        if suppress_eos {
            if let Some(value) = adjusted.get_mut(eos) {
                *value = f32::NEG_INFINITY;
            }
        }
        if sampling.temperature <= 0.0 {
            return adjusted
                .iter()
                .enumerate()
                .fold((0u32, f32::NEG_INFINITY), |best, (index, &value)| {
                    if value > best.1 {
                        (index as u32, value)
                    } else {
                        best
                    }
                })
                .0;
        }
        let maximum = adjusted.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total = adjusted
            .iter()
            .map(|&value| (value - maximum).exp())
            .sum::<f32>();
        let target = self.next_random() * total;
        let mut accumulated = 0.0f32;
        for (index, &value) in adjusted.iter().enumerate() {
            accumulated += (value - maximum).exp();
            if accumulated >= target {
                return index as u32;
            }
        }
        adjusted.len().saturating_sub(1) as u32
    }

    fn next_random(&mut self) -> f32 {
        let mut value = self.rng;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.rng = value;
        let bits = value.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((bits >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
}

#[cfg(test)]
mod tests;

use crate::error::Error;
use crate::ops::{embedding_lookup, l2_normalize_in_place, to_channel_major};
use crate::tensor::{GgufReader, Linear};

pub const INPUT_EMBEDDING_ROWS: usize = 6561;
pub const INPUT_EMBEDDING_DIM: usize = 512;
pub const SPEAKER_DIM: usize = 192;
pub const MEL_DIM: usize = 80;

pub struct FlowExtra {
    input_embedding: Vec<f32>,
    spk_affine: Linear,
    encoder_proj: Linear,
}

impl FlowExtra {
    pub fn load(reader: &GgufReader) -> Result<Self, Error> {
        Ok(Self {
            input_embedding: reader.tensor_checked(
                "input_embedding.weight",
                &[INPUT_EMBEDDING_ROWS, INPUT_EMBEDDING_DIM],
            )?,
            spk_affine: reader.linear("spk_embed_affine_layer", MEL_DIM, SPEAKER_DIM)?,
            encoder_proj: reader.linear("encoder_proj", MEL_DIM, INPUT_EMBEDDING_DIM)?,
        })
    }

    pub fn embed_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        embedding_lookup(
            tokens,
            INPUT_EMBEDDING_ROWS,
            INPUT_EMBEDDING_DIM,
            &self.input_embedding,
        )
    }

    pub fn project_speaker(&self, spk: &[f32]) -> Vec<f32> {
        let mut normalized = spk.to_vec();
        l2_normalize_in_place(&mut normalized, 1e-12);
        self.spk_affine.forward_one(&normalized)
    }

    pub fn project_encoder(&self, h: &[f32], t: usize) -> Vec<f32> {
        let time_major = self.encoder_proj.forward(h, t);
        to_channel_major(&time_major, t, MEL_DIM)
    }
}

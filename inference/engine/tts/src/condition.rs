use crate::error::Error;
use crate::weights::{Embedding, GgufReader, Linear};
use crate::{AUDIO_BOS, HIDDEN, LLM_DIM, PROJECTOR_EPS, TEXT_EOS};

pub(crate) struct SemanticProjector {
    linear1: Linear,
    linear2: Linear,
}

impl SemanticProjector {
    pub(crate) fn load(reader: &GgufReader, prefix: &str) -> Result<Self, Error> {
        let name = |leaf: &str| {
            if prefix.is_empty() {
                leaf.to_string()
            } else {
                format!("{prefix}.{leaf}")
            }
        };
        Ok(Self {
            linear1: reader.linear(&name("linear1"), HIDDEN, LLM_DIM)?,
            linear2: reader.linear(&name("linear2"), HIDDEN, HIDDEN)?,
        })
    }

    pub(crate) fn forward_rows(&self, hidden: &[f32], rows: usize) -> Vec<f32> {
        project_semantic(&self.linear1, &self.linear2, hidden, rows)
    }

    pub(crate) fn same_params(&self, other: &Self) -> bool {
        self.linear1.same_params(&other.linear1) && self.linear2.same_params(&other.linear2)
    }
}

pub(crate) fn project_semantic(
    linear1: &Linear,
    linear2: &Linear,
    hidden: &[f32],
    rows: usize,
) -> Vec<f32> {
    let mut activated = linear1.forward(hidden, rows);
    for value in activated.iter_mut() {
        if *value < 0.0 {
            *value = 0.0;
        }
    }
    let mut out = linear2.forward(&activated, rows);
    l2_normalize_rows(&mut out, linear2.out, PROJECTOR_EPS);
    out
}

pub(crate) fn l2_normalize_rows(x: &mut [f32], dim: usize, eps: f32) {
    for row in x.chunks_exact_mut(dim) {
        let mut sum_sq = 0.0f32;
        for &value in row.iter() {
            sum_sq += value * value;
        }
        let norm = sum_sq.sqrt().max(eps);
        let inv = 1.0 / norm;
        for value in row.iter_mut() {
            *value *= inv;
        }
    }
}

pub(crate) fn assemble_condition(
    merged: Option<&[f32]>,
    text_eos: &[f32],
    audio_bos: &[f32],
    end_of_turn: bool,
    append_text_eos: bool,
) -> Vec<f32> {
    let mut out = Vec::new();
    if let Some(merged) = merged {
        out.extend_from_slice(merged);
    }
    if end_of_turn && append_text_eos {
        out.extend_from_slice(text_eos);
    }
    out.extend_from_slice(audio_bos);
    out
}

pub(crate) fn build_condition(
    emb_text: &Embedding,
    projector: &SemanticProjector,
    text_ids: &[u32],
    llm_hidden: &[f32],
    end_of_turn: bool,
    append_text_eos: bool,
) -> Result<Vec<f32>, Error> {
    let mut merged = Vec::new();
    if !text_ids.is_empty() {
        for &id in text_ids {
            emb_text.row(id)?;
        }
        if !llm_hidden.len().is_multiple_of(LLM_DIM) {
            return Err(Error::Invalid(format!(
                "llm hidden has {} values, not a multiple of {LLM_DIM}",
                llm_hidden.len()
            )));
        }
        let hidden_rows = llm_hidden.len() / LLM_DIM;
        if hidden_rows == 0 {
            return Err(Error::Invalid(
                "text tokens require at least one LLM hidden row".to_string(),
            ));
        }
        let rows = hidden_rows.min(text_ids.len());
        let projected = projector.forward_rows(&llm_hidden[..rows * LLM_DIM], rows);
        merged = vec![0.0f32; rows * HIDDEN];
        for row in 0..rows {
            let token = emb_text.row(text_ids[row])?;
            let merged_row = &mut merged[row * HIDDEN..(row + 1) * HIDDEN];
            let projected_row = &projected[row * HIDDEN..(row + 1) * HIDDEN];
            for d in 0..HIDDEN {
                merged_row[d] = token[d] + projected_row[d];
            }
        }
    }
    let text_eos = emb_text.row(TEXT_EOS)?;
    let audio_bos = emb_text.row(AUDIO_BOS)?;
    Ok(assemble_condition(
        if merged.is_empty() {
            None
        } else {
            Some(&merged)
        },
        text_eos,
        audio_bos,
        end_of_turn,
        append_text_eos,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 1e-5, "{a} vs {e}");
        }
    }

    #[test]
    fn l2_normalize_matches_torch_semantics() {
        let mut x = vec![3.0, 4.0, 0.0, 0.0];
        l2_normalize_rows(&mut x, 2, 1e-12);
        assert_close(&x, &[0.6, 0.8, 0.0, 0.0]);
        let mut zero = vec![0.0, 0.0];
        l2_normalize_rows(&mut zero, 2, 1e-12);
        assert_close(&zero, &[0.0, 0.0]);
    }

    #[test]
    fn projector_relu_then_l2_normalize() {
        let linear1 = Linear {
            out: 2,
            inp: 3,
            weight: vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            bias: vec![0.0, 0.0],
        };
        let linear2 = Linear {
            out: 2,
            inp: 2,
            weight: vec![1.0, 0.0, 0.0, 1.0],
            bias: vec![0.0, 0.0],
        };
        let out = project_semantic(&linear1, &linear2, &[3.0, 0.0, 0.0], 1);
        assert_close(&out, &[1.0, 0.0]);
    }

    #[test]
    fn assemble_condition_layout_matches_oracle() {
        let merged = vec![1.0, 2.0];
        let text_eos = vec![3.0];
        let audio_bos = vec![4.0];
        let non_final = assemble_condition(Some(&merged), &text_eos, &audio_bos, false, true);
        assert_eq!(non_final, vec![1.0, 2.0, 4.0]);
        let final_turn = assemble_condition(Some(&merged), &text_eos, &audio_bos, true, true);
        assert_eq!(final_turn, vec![1.0, 2.0, 3.0, 4.0]);
        let suppressed = assemble_condition(Some(&merged), &text_eos, &audio_bos, true, false);
        assert_eq!(suppressed, vec![1.0, 2.0, 4.0]);
        let empty = assemble_condition(None, &text_eos, &audio_bos, true, true);
        assert_eq!(empty, vec![3.0, 4.0]);
    }
}

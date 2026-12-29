use crate::error::Error;
use crate::rope::Rope;
use crate::weights::{GgufReader, Linear};
use crate::{HEAD_DIM, HIDDEN, INTERMEDIATE, NUM_HEADS, RMS_EPS};

pub(crate) struct LayerCache {
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
}

impl LayerCache {
    pub(crate) fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
    }
}

pub(crate) struct LlamaLayer {
    attn_norm: Vec<f32>,
    attn_q: Linear,
    attn_k: Linear,
    attn_v: Linear,
    attn_output: Linear,
    ffn_norm: Vec<f32>,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
}

impl LlamaLayer {
    pub(crate) fn load(reader: &GgufReader, index: usize) -> Result<Self, Error> {
        let prefix = format!("blk.{index}");
        Ok(Self {
            attn_norm: reader.vec(&format!("{prefix}.attn_norm.weight"), HIDDEN)?,
            attn_q: reader.linear_no_bias(&format!("{prefix}.attn_q"), HIDDEN, HIDDEN)?,
            attn_k: reader.linear_no_bias(&format!("{prefix}.attn_k"), HIDDEN, HIDDEN)?,
            attn_v: reader.linear_no_bias(&format!("{prefix}.attn_v"), HIDDEN, HIDDEN)?,
            attn_output: reader.linear_no_bias(&format!("{prefix}.attn_output"), HIDDEN, HIDDEN)?,
            ffn_norm: reader.vec(&format!("{prefix}.ffn_norm.weight"), HIDDEN)?,
            ffn_gate: reader.linear_no_bias(&format!("{prefix}.ffn_gate"), INTERMEDIATE, HIDDEN)?,
            ffn_up: reader.linear_no_bias(&format!("{prefix}.ffn_up"), INTERMEDIATE, HIDDEN)?,
            ffn_down: reader.linear_no_bias(&format!("{prefix}.ffn_down"), HIDDEN, INTERMEDIATE)?,
        })
    }

    pub(crate) fn forward(
        &self,
        hidden: &mut [f32],
        seq_len: usize,
        start_pos: usize,
        cache: &mut LayerCache,
        rope: &Rope,
    ) {
        let norm = rms_norm_rows(hidden, seq_len, HIDDEN, &self.attn_norm, RMS_EPS);
        let mut q = self.attn_q.forward(&norm, seq_len);
        let mut k = self.attn_k.forward(&norm, seq_len);
        let v = self.attn_v.forward(&norm, seq_len);
        for i in 0..seq_len {
            let position = start_pos + i;
            let token_range = i * HIDDEN..(i + 1) * HIDDEN;
            rope.apply(&mut q[token_range.clone()], NUM_HEADS, HEAD_DIM, position);
            rope.apply(&mut k[token_range], NUM_HEADS, HEAD_DIM, position);
        }
        let old_len = cache.keys.len() / HIDDEN;
        cache.keys.extend_from_slice(&k);
        cache.values.extend_from_slice(&v);
        let attn = causal_attention(
            &q,
            &cache.keys,
            &cache.values,
            old_len,
            seq_len,
            NUM_HEADS,
            HEAD_DIM,
        );
        let projected = self.attn_output.forward(&attn, seq_len);
        for (value, delta) in hidden.iter_mut().zip(projected) {
            *value += delta;
        }
        let norm = rms_norm_rows(hidden, seq_len, HIDDEN, &self.ffn_norm, RMS_EPS);
        let mut gate = self.ffn_gate.forward(&norm, seq_len);
        let up = self.ffn_up.forward(&norm, seq_len);
        swiglu(&mut gate, &up);
        let down = self.ffn_down.forward(&gate, seq_len);
        for (value, delta) in hidden.iter_mut().zip(down) {
            *value += delta;
        }
    }
}

pub(crate) fn rms_norm_rows(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f32;
        for &value in row {
            sum_sq += value * value;
        }
        let inv = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
        let out_row = &mut out[r * dim..(r + 1) * dim];
        for d in 0..dim {
            out_row[d] = row[d] * inv * weight[d];
        }
    }
    out
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (g, u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * *u;
    }
}

pub(crate) fn causal_attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    old_len: usize,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let hidden = heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * hidden];
    for i in 0..seq_len {
        let n_keys = old_len + i + 1;
        let q_token = &q[i * hidden..(i + 1) * hidden];
        for h in 0..heads {
            let head_off = h * head_dim;
            let qh = &q_token[head_off..head_off + head_dim];
            let mut scores = vec![0.0f32; n_keys];
            let mut max = f32::NEG_INFINITY;
            for (j, score_slot) in scores.iter_mut().enumerate() {
                let k_off = j * hidden + head_off;
                let kh = &keys[k_off..k_off + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * kh[d];
                }
                let score = dot * scale;
                if score > max {
                    max = score;
                }
                *score_slot = score;
            }
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                let exp = (*score - max).exp();
                *score = exp;
                sum += exp;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let out_off = i * hidden + head_off;
            for (j, &score) in scores.iter().enumerate() {
                let weight = score * inv;
                let v_off = j * hidden + head_off;
                let vh = &values[v_off..v_off + head_dim];
                for d in 0..head_dim {
                    out[out_off + d] += weight * vh[d];
                }
            }
        }
    }
    out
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
    fn rms_norm_matches_reference_formula() {
        let x = vec![3.0, 4.0];
        let weight = vec![1.0, 2.0];
        let out = rms_norm_rows(&x, 1, 2, &weight, 1e-6);
        let inv = 1.0 / (12.5f32 + 1e-6).sqrt();
        assert_close(&out, &[3.0 * inv, 4.0 * inv * 2.0]);
    }

    #[test]
    fn silu_and_swiglu_match_reference() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-5);
        let mut gate = vec![0.0, 1.0, -1.0];
        let up = vec![2.0, 3.0, 4.0];
        swiglu(&mut gate, &up);
        assert_close(&gate, &[0.0, 3.0 * silu(1.0), 4.0 * silu(-1.0)]);
    }

    #[test]
    fn attention_is_causal_over_cache() {
        let q = vec![1.0, 0.0, 0.0, 1.0];
        let keys = vec![1.0, 0.0, 0.0, 1.0];
        let values = vec![10.0, 20.0, 30.0, 40.0];
        let out = causal_attention(&q, &keys, &values, 0, 2, 1, 2);
        assert_close(&out[0..2], &[10.0, 20.0]);
        assert!(out[2] > 10.0 && out[2] < 30.0);
        assert!(out[3] > 20.0 && out[3] < 40.0);
    }

    #[test]
    fn attention_uses_cached_keys() {
        let q = vec![1.0, 0.0];
        let keys = vec![1.0, 0.0, 0.0, 1.0];
        let values = vec![5.0, 6.0, 7.0, 8.0];
        let out = causal_attention(&q, &keys, &values, 1, 1, 1, 2);
        let w0 = 1.0f32;
        let w1 = (-1.0f32 / 2.0f32.sqrt()).exp();
        let sum = w0 + w1;
        assert_close(
            &out,
            &[(w0 * 5.0 + w1 * 7.0) / sum, (w0 * 6.0 + w1 * 8.0) / sum],
        );
    }
}

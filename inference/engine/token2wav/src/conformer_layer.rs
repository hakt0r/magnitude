use crate::error::Error;
use crate::ops::{dot, layer_norm_in_place, silu, softmax_in_place};
use crate::tensor::{GgufReader, Linear};

pub(crate) const D_MODEL: usize = 512;
pub(crate) const EPS_EMBED: f32 = 1e-5;
const HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const EPS_NORM: f32 = 1e-12;

pub(crate) struct ConformerLayer {
    norm_mha_w: Vec<f32>,
    norm_mha_b: Vec<f32>,
    linear_q: Linear,
    linear_k: Linear,
    linear_v: Linear,
    linear_out: Linear,
    linear_pos: Linear,
    pos_bias_u: Vec<f32>,
    pos_bias_v: Vec<f32>,
    norm_ff_w: Vec<f32>,
    norm_ff_b: Vec<f32>,
    w_1: Linear,
    w_2: Linear,
}

impl ConformerLayer {
    pub(crate) fn load(reader: &GgufReader, prefix: &str) -> Result<Self, Error> {
        let attn = format!("{prefix}.self_attn");
        Ok(Self {
            norm_mha_w: reader.vec(&format!("{prefix}.norm_mha.weight"), D_MODEL)?,
            norm_mha_b: reader.vec(&format!("{prefix}.norm_mha.bias"), D_MODEL)?,
            linear_q: reader.linear(&format!("{attn}.linear_q"), D_MODEL, D_MODEL)?,
            linear_k: reader.linear(&format!("{attn}.linear_k"), D_MODEL, D_MODEL)?,
            linear_v: reader.linear(&format!("{attn}.linear_v"), D_MODEL, D_MODEL)?,
            linear_out: reader.linear(&format!("{attn}.linear_out"), D_MODEL, D_MODEL)?,
            linear_pos: reader.linear_no_bias(&format!("{attn}.linear_pos"), D_MODEL, D_MODEL)?,
            pos_bias_u: reader.tensor_checked(&format!("{attn}.pos_bias_u"), &[HEADS, HEAD_DIM])?,
            pos_bias_v: reader.tensor_checked(&format!("{attn}.pos_bias_v"), &[HEADS, HEAD_DIM])?,
            norm_ff_w: reader.vec(&format!("{prefix}.norm_ff.weight"), D_MODEL)?,
            norm_ff_b: reader.vec(&format!("{prefix}.norm_ff.bias"), D_MODEL)?,
            w_1: reader.linear(&format!("{prefix}.feed_forward.w_1"), 2048, D_MODEL)?,
            w_2: reader.linear(&format!("{prefix}.feed_forward.w_2"), D_MODEL, 2048)?,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &[f32],
        pos_emb: &[f32],
        old_cache: Option<(&[f32], usize, usize)>,
    ) -> (Vec<f32>, Vec<f32>) {
        let t = x.len() / D_MODEL;
        let mut h = x.to_vec();
        layer_norm_in_place(
            &mut h,
            t,
            D_MODEL,
            Some(&self.norm_mha_w),
            Some(&self.norm_mha_b),
            EPS_NORM,
        );
        let (attn_out, new_cache) = self.attention(&h, pos_emb, old_cache);
        let mut out = vec![0.0f32; t * D_MODEL];
        for i in 0..out.len() {
            out[i] = x[i] + attn_out[i];
        }
        let mut h = out.clone();
        layer_norm_in_place(
            &mut h,
            t,
            D_MODEL,
            Some(&self.norm_ff_w),
            Some(&self.norm_ff_b),
            EPS_NORM,
        );
        let mut ff = self.w_1.forward(&h, t);
        ff.iter_mut().for_each(|v| *v = silu(*v));
        let ff = self.w_2.forward(&ff, t);
        for i in 0..out.len() {
            out[i] += ff[i];
        }
        (out, new_cache)
    }

    fn attention(
        &self,
        h: &[f32],
        pos_emb: &[f32],
        old_cache: Option<(&[f32], usize, usize)>,
    ) -> (Vec<f32>, Vec<f32>) {
        let t_new = h.len() / D_MODEL;
        let q = self.linear_q.forward(h, t_new);
        let k_new = self.linear_k.forward(h, t_new);
        let v_new = self.linear_v.forward(h, t_new);
        let pos_len = pos_emb.len() / D_MODEL;
        let p = self.linear_pos.forward(pos_emb, pos_len);
        let (old_slice, old_stride_t, old_used_t) = match old_cache {
            Some((slice, stride, used)) => (slice, stride, used),
            None => (&[][..], 0, 0),
        };
        let total = old_used_t + t_new;
        let mut out = vec![0.0f32; t_new * D_MODEL];
        let mut new_cache = vec![0.0f32; HEADS * total * (2 * HEAD_DIM)];
        let mut k_total = vec![0.0f32; total * HEAD_DIM];
        let mut v_total = vec![0.0f32; total * HEAD_DIM];
        let mut q_u = vec![0.0f32; t_new * HEAD_DIM];
        let mut q_v = vec![0.0f32; t_new * HEAD_DIM];
        let mut bd = vec![0.0f32; t_new * pos_len];
        let mut scores = vec![0.0f32; total];
        let mut padded = vec![0.0f32; t_new * (pos_len + 1)];
        for head in 0..HEADS {
            for j in 0..old_used_t {
                let base = (head * old_stride_t + j) * (2 * HEAD_DIM);
                for d in 0..HEAD_DIM {
                    k_total[j * HEAD_DIM + d] = old_slice[base + d];
                    v_total[j * HEAD_DIM + d] = old_slice[base + HEAD_DIM + d];
                }
            }
            for i in 0..t_new {
                let base = i * D_MODEL + head * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    k_total[(old_used_t + i) * HEAD_DIM + d] = k_new[base + d];
                    v_total[(old_used_t + i) * HEAD_DIM + d] = v_new[base + d];
                    let bu = self.pos_bias_u[head * HEAD_DIM + d];
                    let bv = self.pos_bias_v[head * HEAD_DIM + d];
                    q_u[i * HEAD_DIM + d] = q[base + d] + bu;
                    q_v[i * HEAD_DIM + d] = q[base + d] + bv;
                }
            }
            for i in 0..t_new {
                let qv = &q_v[i * HEAD_DIM..(i + 1) * HEAD_DIM];
                for j in 0..pos_len {
                    let base = j * D_MODEL + head * HEAD_DIM;
                    let pj = &p[base..base + HEAD_DIM];
                    bd[i * pos_len + j] = dot(qv, pj);
                }
            }
            if total != pos_len {
                for i in 0..t_new {
                    let base = i * (pos_len + 1);
                    padded[base] = 0.0;
                    padded[base + 1..base + 1 + pos_len]
                        .copy_from_slice(&bd[i * pos_len..(i + 1) * pos_len]);
                }
            }
            for i in 0..t_new {
                let qu = &q_u[i * HEAD_DIM..(i + 1) * HEAD_DIM];
                let mut ac_row = vec![0.0f32; total];
                for j in 0..total {
                    let kj = &k_total[j * HEAD_DIM..(j + 1) * HEAD_DIM];
                    ac_row[j] = dot(qu, kj);
                }
                if total != pos_len {
                    for j in 0..total {
                        let index = t_new + i * pos_len + j;
                        let row = index / (pos_len + 1);
                        let col = index % (pos_len + 1);
                        let bd_val = if col == 0 {
                            0.0
                        } else {
                            padded[row * (pos_len + 1) + col]
                        };
                        scores[j] = (ac_row[j] + bd_val) * 0.125;
                    }
                } else {
                    for j in 0..total {
                        scores[j] = (ac_row[j] + bd[i * pos_len + j]) * 0.125;
                    }
                }
                softmax_in_place(&mut scores);
                for j in 0..total {
                    let w = scores[j];
                    let vj = &v_total[j * HEAD_DIM..(j + 1) * HEAD_DIM];
                    let dst = &mut out
                        [i * D_MODEL + head * HEAD_DIM..i * D_MODEL + (head + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        dst[d] += w * vj[d];
                    }
                }
            }
            for j in 0..total {
                let base = (head * total + j) * (2 * HEAD_DIM);
                for d in 0..HEAD_DIM {
                    new_cache[base + d] = k_total[j * HEAD_DIM + d];
                    new_cache[base + HEAD_DIM + d] = v_total[j * HEAD_DIM + d];
                }
            }
        }
        let out = self.linear_out.forward(&out, t_new);
        (out, new_cache)
    }
}

pub(crate) fn position_encoding(size: usize) -> Vec<f32> {
    let max_len = 5000usize.max(size);
    let half = max_len - 1;
    let start = half - size + 1;
    let rows = 2 * size - 1;
    let factor = -(10000.0f64.ln() / D_MODEL as f64) as f32;
    let mut div_term = [0.0f32; D_MODEL / 2];
    for (d2, term) in div_term.iter_mut().enumerate() {
        *term = ((2 * d2) as f32 * factor).exp();
    }
    let mut out = vec![0.0f32; rows * D_MODEL];
    for r in 0..rows {
        let global = start + r;
        let (pos, sign) = if global < max_len {
            (max_len - 1 - global, 1.0f32)
        } else {
            (global - max_len + 1, -1.0f32)
        };
        let signed = sign * pos as f32;
        let row = &mut out[r * D_MODEL..(r + 1) * D_MODEL];
        for d2 in 0..D_MODEL / 2 {
            let angle = signed * div_term[d2];
            row[2 * d2] = angle.sin();
            row[2 * d2 + 1] = angle.cos();
        }
    }
    out
}

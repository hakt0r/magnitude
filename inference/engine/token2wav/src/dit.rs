use crate::error::Error;
use crate::ops::{
    dot, gelu_slice, layer_norm, layer_norm_in_place, mish_slice, silu_slice, softmax_in_place,
    to_channel_major, to_time_major,
};
use crate::tensor::{Conv1d, GgufReader, Linear};

pub const DIIT_HIDDEN: usize = 512;
pub const DIIT_HEADS: usize = 8;
pub const DIIT_HEAD_DIM: usize = 64;
const MLP_HIDDEN: usize = 2048;
const ADA_DIM: usize = 9 * DIIT_HIDDEN;

pub struct DiTBlockWeights {
    adaln: Linear,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    proj: Linear,
    q_norm_w: Vec<f32>,
    q_norm_b: Vec<f32>,
    k_norm_w: Vec<f32>,
    k_norm_b: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
    conv1: Conv1d,
    conv2: Conv1d,
    conv_norm_w: Vec<f32>,
    conv_norm_b: Vec<f32>,
}

impl DiTBlockWeights {
    fn load(reader: &GgufReader, index: usize) -> Result<Self, Error> {
        let prefix = format!("estimator.blocks.{index}");
        let attn = format!("{prefix}.attn");
        Ok(Self {
            adaln: reader.linear(
                &format!("{prefix}.adaLN_modulation.1"),
                ADA_DIM,
                DIIT_HIDDEN,
            )?,
            to_q: reader.linear(&format!("{attn}.to_q"), DIIT_HIDDEN, DIIT_HIDDEN)?,
            to_k: reader.linear(&format!("{attn}.to_k"), DIIT_HIDDEN, DIIT_HIDDEN)?,
            to_v: reader.linear(&format!("{attn}.to_v"), DIIT_HIDDEN, DIIT_HIDDEN)?,
            proj: reader.linear(&format!("{attn}.proj"), DIIT_HIDDEN, DIIT_HIDDEN)?,
            q_norm_w: reader.vec(&format!("{attn}.q_norm.weight"), DIIT_HEAD_DIM)?,
            q_norm_b: reader.vec(&format!("{attn}.q_norm.bias"), DIIT_HEAD_DIM)?,
            k_norm_w: reader.vec(&format!("{attn}.k_norm.weight"), DIIT_HEAD_DIM)?,
            k_norm_b: reader.vec(&format!("{attn}.k_norm.bias"), DIIT_HEAD_DIM)?,
            fc1: reader.linear(&format!("{prefix}.mlp.fc1"), MLP_HIDDEN, DIIT_HIDDEN)?,
            fc2: reader.linear(&format!("{prefix}.mlp.fc2"), DIIT_HIDDEN, MLP_HIDDEN)?,
            conv1: reader.conv(
                &format!("{prefix}.conv.block.1"),
                DIIT_HIDDEN,
                DIIT_HIDDEN,
                3,
            )?,
            conv2: reader.conv(
                &format!("{prefix}.conv.block.6"),
                DIIT_HIDDEN,
                DIIT_HIDDEN,
                3,
            )?,
            conv_norm_w: reader.vec(&format!("{prefix}.conv.block.3.weight"), DIIT_HIDDEN)?,
            conv_norm_b: reader.vec(&format!("{prefix}.conv.block.3.bias"), DIIT_HIDDEN)?,
        })
    }
}

pub struct DiTWeights {
    t_mlp0: Linear,
    t_mlp2: Linear,
    in_proj: Linear,
    blocks: Vec<DiTBlockWeights>,
    final_adaln: Linear,
    final_linear: Linear,
}

impl DiTWeights {
    pub fn load(reader: &GgufReader) -> Result<Self, Error> {
        let mut blocks = Vec::with_capacity(crate::cache::DIT_DEPTH);
        for index in 0..crate::cache::DIT_DEPTH {
            blocks.push(DiTBlockWeights::load(reader, index)?);
        }
        Ok(Self {
            t_mlp0: reader.linear("estimator.t_embedder.mlp.0", DIIT_HIDDEN, 256)?,
            t_mlp2: reader.linear("estimator.t_embedder.mlp.2", DIIT_HIDDEN, DIIT_HIDDEN)?,
            in_proj: reader.linear("estimator.in_proj", DIIT_HIDDEN, 320)?,
            blocks,
            final_adaln: reader.linear(
                "estimator.final_layer.adaLN_modulation.1",
                2 * DIIT_HIDDEN,
                DIIT_HIDDEN,
            )?,
            final_linear: reader.linear("estimator.final_layer.linear", 80, DIIT_HIDDEN)?,
        })
    }

    pub fn t_embed(&self, t: f32) -> Vec<f32> {
        const HALF: usize = 128;
        let mut emb = vec![0.0f32; 2 * HALF];
        let t_scaled = t * 1000.0f32;
        let ln10000 = -(10_000.0f64.ln() as f32);
        for i in 0..HALF {
            let freq = ((i as f32 * ln10000) / HALF as f32).exp();
            let arg = t_scaled * freq;
            emb[i] = arg.cos();
            emb[HALF + i] = arg.sin();
        }
        let mut h = self.t_mlp0.forward_one(&emb);
        silu_slice(&mut h);
        self.t_mlp2.forward_one(&h)
    }

    pub fn in_proj(&self, packed: &[f32], t: usize) -> Vec<f32> {
        self.in_proj.forward(packed, t)
    }

    pub fn finalize(&self, h: &[f32], t: usize, c_emb: &[f32]) -> Vec<f32> {
        let mut c_silu = c_emb.to_vec();
        silu_slice(&mut c_silu);
        let ada = self.final_adaln.forward_one(&c_silu);
        let shift = &ada[..DIIT_HIDDEN];
        let scale = &ada[DIIT_HIDDEN..];
        let mut normed = layer_norm(h, t, DIIT_HIDDEN, None, None, 1e-6);
        modulate_in_place(&mut normed, t, DIIT_HIDDEN, shift, scale);
        let time_major = self.final_linear.forward(&normed, t);
        to_channel_major(&time_major, t, 80)
    }

    /// Runs one DiT block on time-major `h` (`[t][512]`), returning the new
    /// conv cache `[1024][2]` and attention cache `[head][new_t][128]`.
    pub fn forward_block(
        &self,
        depth: usize,
        h: &mut [f32],
        t: usize,
        c_emb: &[f32],
        old_cnn: Option<&[f32]>,
        old_att: Option<(&[f32], usize)>,
    ) -> (Vec<f32>, Vec<f32>) {
        let block = &self.blocks[depth];
        let mut c_silu = c_emb.to_vec();
        silu_slice(&mut c_silu);
        let ada = block.adaln.forward_one(&c_silu);
        let shift_msa = &ada[0..512];
        let scale_msa = &ada[512..1024];
        let gate_msa = &ada[1024..1536];
        let shift_mlp = &ada[1536..2048];
        let scale_mlp = &ada[2048..2560];
        let gate_mlp = &ada[2560..3072];
        let shift_conv = &ada[3072..3584];
        let scale_conv = &ada[3584..4096];
        let gate_conv = &ada[4096..4608];

        let mut normed = layer_norm(h, t, DIIT_HIDDEN, None, None, 1e-6);
        modulate_in_place(&mut normed, t, DIIT_HIDDEN, shift_msa, scale_msa);
        let (attn_out, new_att) = block_attention(block, &normed, t, old_att);
        add_gated(h, &attn_out, t, gate_msa);

        let mut normed = layer_norm(h, t, DIIT_HIDDEN, None, None, 1e-6);
        modulate_in_place(&mut normed, t, DIIT_HIDDEN, shift_conv, scale_conv);
        let (conv_out, new_cnn) = block_conv(block, &normed, t, old_cnn);
        add_gated(h, &conv_out, t, gate_conv);

        let mut normed = layer_norm(h, t, DIIT_HIDDEN, None, None, 1e-6);
        modulate_in_place(&mut normed, t, DIIT_HIDDEN, shift_mlp, scale_mlp);
        let mut mlp = block.fc1.forward(&normed, t);
        gelu_slice(&mut mlp);
        let mlp = block.fc2.forward(&mlp, t);
        add_gated(h, &mlp, t, gate_mlp);
        (new_cnn, new_att)
    }
}

fn modulate_in_place(x: &mut [f32], t: usize, channels: usize, shift: &[f32], scale: &[f32]) {
    for ti in 0..t {
        let row = &mut x[ti * channels..(ti + 1) * channels];
        for c in 0..channels {
            row[c] = row[c] * (1.0 + scale[c]) + shift[c];
        }
    }
}

fn add_gated(h: &mut [f32], delta: &[f32], t: usize, gate: &[f32]) {
    for ti in 0..t {
        let row = &mut h[ti * DIIT_HIDDEN..(ti + 1) * DIIT_HIDDEN];
        let drow = &delta[ti * DIIT_HIDDEN..(ti + 1) * DIIT_HIDDEN];
        for c in 0..DIIT_HIDDEN {
            row[c] += gate[c] * drow[c];
        }
    }
}

fn block_attention(
    block: &DiTBlockWeights,
    x: &[f32],
    t: usize,
    old_att: Option<(&[f32], usize)>,
) -> (Vec<f32>, Vec<f32>) {
    let mut q = block.to_q.forward(x, t);
    let mut k = block.to_k.forward(x, t);
    let v = block.to_v.forward(x, t);
    for ti in 0..t {
        for head in 0..DIIT_HEADS {
            let start = ti * DIIT_HIDDEN + head * DIIT_HEAD_DIM;
            layer_norm_in_place(
                &mut q[start..start + DIIT_HEAD_DIM],
                1,
                DIIT_HEAD_DIM,
                Some(&block.q_norm_w),
                Some(&block.q_norm_b),
                1e-5,
            );
            layer_norm_in_place(
                &mut k[start..start + DIIT_HEAD_DIM],
                1,
                DIIT_HEAD_DIM,
                Some(&block.k_norm_w),
                Some(&block.k_norm_b),
                1e-5,
            );
        }
    }
    let (old_slice, old_t) = match old_att {
        Some((slice, old_t)) => (slice, old_t),
        None => (&[][..], 0),
    };
    let new_t = old_t + t;
    let mut out = vec![0.0f32; t * DIIT_HIDDEN];
    let mut new_att = vec![0.0f32; DIIT_HEADS * new_t * 128];
    let mut k_comb = vec![0.0f32; new_t * DIIT_HEAD_DIM];
    let mut v_comb = vec![0.0f32; new_t * DIIT_HEAD_DIM];
    let mut scores = vec![0.0f32; new_t];
    for head in 0..DIIT_HEADS {
        for i in 0..t {
            let base = i * DIIT_HIDDEN + head * DIIT_HEAD_DIM;
            let row = i * DIIT_HEAD_DIM;
            k_comb[row..row + DIIT_HEAD_DIM].copy_from_slice(&k[base..base + DIIT_HEAD_DIM]);
            v_comb[row..row + DIIT_HEAD_DIM].copy_from_slice(&v[base..base + DIIT_HEAD_DIM]);
        }
        for ti in 0..old_t {
            let base = (head * old_t + ti) * 128;
            let row = (t + ti) * DIIT_HEAD_DIM;
            k_comb[row..row + DIIT_HEAD_DIM]
                .copy_from_slice(&old_slice[base..base + DIIT_HEAD_DIM]);
            v_comb[row..row + DIIT_HEAD_DIM]
                .copy_from_slice(&old_slice[base + DIIT_HEAD_DIM..base + 128]);
        }
        for i in 0..t {
            let qbase = i * DIIT_HIDDEN + head * DIIT_HEAD_DIM;
            let qi = &q[qbase..qbase + DIIT_HEAD_DIM];
            for j in 0..new_t {
                let kj = &k_comb[j * DIIT_HEAD_DIM..(j + 1) * DIIT_HEAD_DIM];
                scores[j] = dot(qi, kj) * 0.125;
            }
            softmax_in_place(&mut scores);
            let dst = &mut out[qbase..qbase + DIIT_HEAD_DIM];
            for j in 0..new_t {
                let w = scores[j];
                let vj = &v_comb[j * DIIT_HEAD_DIM..(j + 1) * DIIT_HEAD_DIM];
                for d in 0..DIIT_HEAD_DIM {
                    dst[d] += w * vj[d];
                }
            }
        }
        for j in 0..new_t {
            let base = (head * new_t + j) * 128;
            new_att[base..base + DIIT_HEAD_DIM]
                .copy_from_slice(&k_comb[j * DIIT_HEAD_DIM..(j + 1) * DIIT_HEAD_DIM]);
            new_att[base + DIIT_HEAD_DIM..base + 128]
                .copy_from_slice(&v_comb[j * DIIT_HEAD_DIM..(j + 1) * DIIT_HEAD_DIM]);
        }
    }
    let out = block.proj.forward(&out, t);
    (out, new_att)
}

fn block_conv(
    block: &DiTBlockWeights,
    x: &[f32],
    t: usize,
    old_cnn: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let channels = DIIT_HIDDEN;
    let mut cache1 = vec![0.0f32; channels * 2];
    let mut cache2 = vec![0.0f32; channels * 2];
    let x_cm = to_channel_major(x, t, channels);
    let combined_len = t + 2;
    let mut combined = vec![0.0f32; channels * combined_len];
    for c in 0..channels {
        if let Some(cache) = old_cnn {
            combined[c * combined_len] = cache[c * 2];
            combined[c * combined_len + 1] = cache[c * 2 + 1];
        }
        combined[c * combined_len + 2..(c + 1) * combined_len]
            .copy_from_slice(&x_cm[c * t..(c + 1) * t]);
        cache1[c * 2] = combined[c * combined_len + combined_len - 2];
        cache1[c * 2 + 1] = combined[c * combined_len + combined_len - 1];
    }
    let (conv1_out, _) = block.conv1.forward(&combined, combined_len, 1, 1, 0, 0);
    let mut h1 = to_time_major(&conv1_out, channels, t);
    layer_norm_in_place(
        &mut h1,
        t,
        channels,
        Some(&block.conv_norm_w),
        Some(&block.conv_norm_b),
        1e-5,
    );
    mish_slice(&mut h1);
    let h1_cm = to_channel_major(&h1, t, channels);
    let mut combined2 = vec![0.0f32; channels * combined_len];
    for c in 0..channels {
        if let Some(cache) = old_cnn {
            combined2[c * combined_len] = cache[(channels + c) * 2];
            combined2[c * combined_len + 1] = cache[(channels + c) * 2 + 1];
        }
        combined2[c * combined_len + 2..(c + 1) * combined_len]
            .copy_from_slice(&h1_cm[c * t..(c + 1) * t]);
        cache2[c * 2] = combined2[c * combined_len + combined_len - 2];
        cache2[c * 2 + 1] = combined2[c * combined_len + combined_len - 1];
    }
    let (conv2_out, _) = block.conv2.forward(&combined2, combined_len, 1, 1, 0, 0);
    let out_tm = to_time_major(&conv2_out, channels, t);
    let mut new_cnn = vec![0.0f32; 2 * channels * 2];
    new_cnn[..channels * 2].copy_from_slice(&cache1);
    new_cnn[channels * 2..].copy_from_slice(&cache2);
    (out_tm, new_cnn)
}

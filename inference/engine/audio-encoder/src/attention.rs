use crate::ops::softmax_in_place;
use crate::weights::BlockWeights;

#[derive(Clone, Debug)]
pub(crate) struct LayerKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
}

#[derive(Clone, Debug)]
pub struct EncoderCache {
    layers: Vec<Option<LayerKv>>,
}

impl EncoderCache {
    pub fn new(layers: usize) -> Self {
        Self {
            layers: vec![None; layers],
        }
    }

    pub fn clear(&mut self) {
        for layer in self.layers.iter_mut() {
            *layer = None;
        }
    }

    pub fn len(&self) -> usize {
        self.layers
            .first()
            .and_then(|layer| layer.as_ref().map(|kv| kv.len))
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn layers(&self) -> &[Option<LayerKv>] {
        &self.layers
    }

    pub(crate) fn set_layer(&mut self, index: usize, kv: LayerKv) {
        self.layers[index] = Some(kv);
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }
}

pub(crate) fn attention_layer(
    normed: &[f32],
    frames: usize,
    block: &BlockWeights,
    heads: usize,
    head_dim: usize,
    scale: f32,
    past: Option<&LayerKv>,
) -> (Vec<f32>, LayerKv) {
    let hidden = heads * head_dim;
    let mut q = block.q.forward(normed, frames);
    for value in q.iter_mut() {
        *value *= scale;
    }
    let k = block.k.forward(normed, frames);
    let v = block.v.forward(normed, frames);
    let current_k = split_heads(&k, frames, heads, head_dim);
    let current_v = split_heads(&v, frames, heads, head_dim);
    let kv = match past {
        Some(past) => concatenate(past, current_k, current_v, heads, head_dim, frames),
        None => LayerKv {
            k: current_k,
            v: current_v,
            len: frames,
        },
    };
    let attended = attend(&q, frames, &kv, heads, head_dim, hidden);
    let output = block.o.forward(&attended, frames);
    (output, kv)
}

pub(crate) fn block_forward(
    hidden_input: &[f32],
    frames: usize,
    block: &BlockWeights,
    dims: crate::layout::EncoderDims,
    past: Option<&LayerKv>,
) -> (Vec<f32>, LayerKv) {
    let width = dims.hidden;
    let normed = crate::ops::layer_norm(
        hidden_input,
        frames,
        width,
        &block.attn_ln.weight,
        &block.attn_ln.bias,
        block.attn_ln.epsilon,
    );
    let scale = 1.0 / (dims.head_dim as f32).sqrt();
    let (attention, kv) = attention_layer(
        &normed,
        frames,
        block,
        dims.heads,
        dims.head_dim,
        scale,
        past,
    );
    let mut hidden = add_in_place(hidden_input, &attention);
    let normed = crate::ops::layer_norm(
        &hidden,
        frames,
        width,
        &block.mlp_ln.weight,
        &block.mlp_ln.bias,
        block.mlp_ln.epsilon,
    );
    let mut up = block.fc1.forward(&normed, frames);
    crate::ops::gelu_in_place(&mut up);
    let down = block.fc2.forward(&up, frames);
    for (slot, value) in hidden.iter_mut().zip(&down) {
        *slot += *value;
    }
    (hidden, kv)
}

fn split_heads(values: &[f32], frames: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let hidden = heads * head_dim;
    let mut output = vec![0.0f32; heads * frames * head_dim];
    for head in 0..heads {
        for frame in 0..frames {
            let source =
                &values[frame * hidden + head * head_dim..frame * hidden + (head + 1) * head_dim];
            let target = &mut output
                [(head * frames + frame) * head_dim..(head * frames + frame + 1) * head_dim];
            target.copy_from_slice(source);
        }
    }
    output
}

fn concatenate(
    past: &LayerKv,
    current_k: Vec<f32>,
    current_v: Vec<f32>,
    heads: usize,
    head_dim: usize,
    frames: usize,
) -> LayerKv {
    let past_len = past.len;
    let total = past_len + frames;
    let mut k = vec![0.0f32; heads * total * head_dim];
    let mut v = vec![0.0f32; heads * total * head_dim];
    for head in 0..heads {
        let past_range = head * past_len * head_dim..(head + 1) * past_len * head_dim;
        let current_range = head * frames * head_dim..(head + 1) * frames * head_dim;
        let total_base = head * total * head_dim;
        k[total_base..total_base + past_len * head_dim]
            .copy_from_slice(&past.k[past_range.clone()]);
        v[total_base..total_base + past_len * head_dim].copy_from_slice(&past.v[past_range]);
        k[total_base + past_len * head_dim..total_base + total * head_dim]
            .copy_from_slice(&current_k[current_range.clone()]);
        v[total_base + past_len * head_dim..total_base + total * head_dim]
            .copy_from_slice(&current_v[current_range]);
    }
    LayerKv { k, v, len: total }
}

fn attend(
    q: &[f32],
    frames: usize,
    kv: &LayerKv,
    heads: usize,
    head_dim: usize,
    hidden: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; frames * hidden];
    let mut scores = vec![0.0f32; kv.len];
    for head in 0..heads {
        let key_base = head * kv.len * head_dim;
        let value_base = head * kv.len * head_dim;
        for frame in 0..frames {
            let q_row =
                &q[frame * hidden + head * head_dim..frame * hidden + (head + 1) * head_dim];
            for (key_index, score) in scores.iter_mut().enumerate() {
                let k_row =
                    &kv.k[key_base + key_index * head_dim..key_base + (key_index + 1) * head_dim];
                let mut dot = 0.0f32;
                for index in 0..head_dim {
                    dot += q_row[index] * k_row[index];
                }
                *score = dot;
            }
            softmax_in_place(&mut scores);
            let out_row = &mut output
                [frame * hidden + head * head_dim..frame * hidden + (head + 1) * head_dim];
            for value in out_row.iter_mut() {
                *value = 0.0;
            }
            for (key_index, probability) in scores.iter().enumerate() {
                let v_row = &kv.v
                    [value_base + key_index * head_dim..value_base + (key_index + 1) * head_dim];
                for index in 0..head_dim {
                    out_row[index] += *probability * v_row[index];
                }
            }
        }
    }
    output
}

fn add_in_place(base: &[f32], addend: &[f32]) -> Vec<f32> {
    base.iter().zip(addend).map(|(a, b)| a + b).collect()
}

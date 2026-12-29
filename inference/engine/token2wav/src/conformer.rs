use crate::cache::{ConformerAttCache, ConformerCnnCache};
use crate::conformer_layer::{position_encoding, ConformerLayer, D_MODEL, EPS_EMBED};
use crate::error::Error;
use crate::ops::{
    layer_norm_in_place, leaky_relu_in_place, to_channel_major, to_time_major, upsample_nearest,
    SQRT_HIDDEN,
};
use crate::tensor::{Conv1d, GgufReader, Linear};

const HEADS: usize = 8;
const HEAD_DIM: usize = 64;

pub struct ConformerEncoder {
    embed: Linear,
    embed_norm_w: Vec<f32>,
    embed_norm_b: Vec<f32>,
    pre_conv1: Conv1d,
    pre_conv2: Conv1d,
    encoders: Vec<ConformerLayer>,
    up_conv: Conv1d,
    up_embed: Linear,
    up_embed_norm_w: Vec<f32>,
    up_embed_norm_b: Vec<f32>,
    up_encoders: Vec<ConformerLayer>,
    after_norm_w: Vec<f32>,
    after_norm_b: Vec<f32>,
}

impl ConformerEncoder {
    pub fn load(reader: &GgufReader) -> Result<Self, Error> {
        let mut encoders = Vec::with_capacity(6);
        for index in 0..6 {
            encoders.push(ConformerLayer::load(reader, &format!("encoders.{index}"))?);
        }
        let mut up_encoders = Vec::with_capacity(4);
        for index in 0..4 {
            up_encoders.push(ConformerLayer::load(
                reader,
                &format!("up_encoders.{index}"),
            )?);
        }
        Ok(Self {
            embed: reader.linear("embed.out.0", D_MODEL, D_MODEL)?,
            embed_norm_w: reader.vec("embed.out.1.weight", D_MODEL)?,
            embed_norm_b: reader.vec("embed.out.1.bias", D_MODEL)?,
            pre_conv1: reader.conv("pre_lookahead_layer.conv1", D_MODEL, D_MODEL, 4)?,
            pre_conv2: reader.conv("pre_lookahead_layer.conv2", D_MODEL, D_MODEL, 3)?,
            encoders,
            up_conv: reader.conv("up_layer.conv", D_MODEL, D_MODEL, 5)?,
            up_embed: reader.linear("up_embed.out.0", D_MODEL, D_MODEL)?,
            up_embed_norm_w: reader.vec("up_embed.out.1.weight", D_MODEL)?,
            up_embed_norm_b: reader.vec("up_embed.out.1.bias", D_MODEL)?,
            up_encoders,
            after_norm_w: reader.vec("after_norm.weight", D_MODEL)?,
            after_norm_b: reader.vec("after_norm.bias", D_MODEL)?,
        })
    }

    fn embed_block(
        x: &[f32],
        t: usize,
        linear: &Linear,
        norm_w: &[f32],
        norm_b: &[f32],
    ) -> Vec<f32> {
        let mut h = linear.forward(x, t);
        layer_norm_in_place(&mut h, t, D_MODEL, Some(norm_w), Some(norm_b), EPS_EMBED);
        for v in h.iter_mut() {
            *v *= SQRT_HIDDEN;
        }
        h
    }

    pub fn forward_chunk(
        &self,
        xs: &[f32],
        tokens: usize,
        last_chunk: bool,
        cnn_cache: Option<&ConformerCnnCache>,
        att_cache: Option<&ConformerAttCache>,
    ) -> Result<(Vec<f32>, ConformerCnnCache, ConformerAttCache), Error> {
        let offset1 = att_cache.map_or(0, |cache| cache.t / 2);
        let old_t = att_cache.map_or(0, |cache| cache.t);
        let mut x = Self::embed_block(
            xs,
            tokens,
            &self.embed,
            &self.embed_norm_w,
            &self.embed_norm_b,
        );
        let mut len = tokens;
        if last_chunk {
            len += 3;
            x.resize(len * D_MODEL, 0.0f32);
        }
        let (mut h, new_cnn1, pre_len) = self.pre_lookahead_chunk(&x, len, cnn_cache);
        let pos_tok = position_encoding(offset1 + pre_len);
        let mut token_caches = Vec::with_capacity(self.encoders.len());
        for (layer_index, layer) in self.encoders.iter().enumerate() {
            let old = att_cache.map(|cache| {
                let slice = cache.layer_slice(layer_index);
                (slice, old_t, old_t / 2)
            });
            let (next, cache) = layer.forward(&h, &pos_tok, old);
            h = next;
            token_caches.push(cache);
        }
        let (up, new_cnn2) = self.up_layer_chunk(&h, pre_len, cnn_cache);
        let t_mel = up.len() / D_MODEL;
        let h = Self::embed_block(
            &up,
            t_mel,
            &self.up_embed,
            &self.up_embed_norm_w,
            &self.up_embed_norm_b,
        );
        let pos_mel = position_encoding(old_t + t_mel);
        let mut mel_caches = Vec::with_capacity(self.up_encoders.len());
        let mut h = h;
        for (layer_index, layer) in self.up_encoders.iter().enumerate() {
            let old = att_cache.map(|cache| {
                let slice = cache.layer_slice(self.encoders.len() + layer_index);
                (slice, old_t, old_t)
            });
            let (next, cache) = layer.forward(&h, &pos_mel, old);
            h = next;
            mel_caches.push(cache);
        }
        layer_norm_in_place(
            &mut h,
            t_mel,
            D_MODEL,
            Some(&self.after_norm_w),
            Some(&self.after_norm_b),
            EPS_EMBED,
        );
        let new_t = old_t + t_mel;
        let token_half_t = offset1 + pre_len;
        let mut cache_data = vec![0.0f32; 10 * HEADS * new_t * (2 * HEAD_DIM)];
        for (layer_index, token_cache) in token_caches.iter().enumerate() {
            let base = layer_index * HEADS * new_t * (2 * HEAD_DIM);
            for head in 0..HEADS {
                for ti in 0..new_t {
                    let src_ti = ti % token_half_t;
                    let src = &token_cache[(head * token_half_t + src_ti) * (2 * HEAD_DIM)
                        ..(head * token_half_t + src_ti + 1) * (2 * HEAD_DIM)];
                    let dst = base + (head * new_t + ti) * (2 * HEAD_DIM);
                    cache_data[dst..dst + 2 * HEAD_DIM].copy_from_slice(src);
                }
            }
        }
        for (layer_index, mel_cache) in mel_caches.iter().enumerate() {
            let base = (self.encoders.len() + layer_index) * HEADS * new_t * (2 * HEAD_DIM);
            let count = HEADS * new_t * (2 * HEAD_DIM);
            cache_data[base..base + count].copy_from_slice(&mel_cache[..count]);
        }
        let mut cnn_data = vec![0.0f32; D_MODEL * 6];
        for c in 0..D_MODEL {
            cnn_data[c * 6] = new_cnn1[c * 2];
            cnn_data[c * 6 + 1] = new_cnn1[c * 2 + 1];
            cnn_data[c * 6 + 2..c * 6 + 6].copy_from_slice(&new_cnn2[c * 4..(c + 1) * 4]);
        }
        Ok((
            h,
            ConformerCnnCache { data: cnn_data },
            ConformerAttCache {
                t: new_t,
                data: cache_data,
            },
        ))
    }

    fn pre_lookahead_chunk(
        &self,
        x: &[f32],
        len: usize,
        cnn_cache: Option<&ConformerCnnCache>,
    ) -> (Vec<f32>, Vec<f32>, usize) {
        let x_cm = to_channel_major(x, len, D_MODEL);
        let (mut o, o_len) = self.pre_conv1.forward(&x_cm, len, 1, 1, 0, 0);
        leaky_relu_in_place(&mut o, 0.01);
        let mut new_cache = vec![0.0f32; D_MODEL * 2];
        if o_len >= 2 {
            for c in 0..D_MODEL {
                new_cache[c * 2] = o[c * o_len + o_len - 2];
                new_cache[c * 2 + 1] = o[c * o_len + o_len - 1];
            }
        } else if o_len == 1 {
            for c in 0..D_MODEL {
                new_cache[c * 2 + 1] = o[c];
            }
        }
        let combined_len = 2 + o_len;
        let mut combined = vec![0.0f32; D_MODEL * combined_len];
        for c in 0..D_MODEL {
            if let Some(cache) = cnn_cache {
                combined[c * combined_len] = cache.data[c * 6];
                combined[c * combined_len + 1] = cache.data[c * 6 + 1];
            }
            let dst = &mut combined[c * combined_len + 2..(c + 1) * combined_len];
            dst.copy_from_slice(&o[c * o_len..(c + 1) * o_len]);
        }
        let (o2, _) = self.pre_conv2.forward(&combined, combined_len, 1, 1, 0, 0);
        let mut out = to_time_major(&o2, D_MODEL, o_len);
        for i in 0..out.len() {
            out[i] += x[i];
        }
        (out, new_cache, o_len)
    }

    fn up_layer_chunk(
        &self,
        x: &[f32],
        len: usize,
        cnn_cache: Option<&ConformerCnnCache>,
    ) -> (Vec<f32>, Vec<f32>) {
        let x_cm = to_channel_major(x, len, D_MODEL);
        let up = upsample_nearest(&x_cm, D_MODEL, len, 2);
        let up_len = len * 2;
        let combined_len = up_len + 4;
        let mut combined = vec![0.0f32; D_MODEL * combined_len];
        for c in 0..D_MODEL {
            if let Some(cache) = cnn_cache {
                combined[c * combined_len..c * combined_len + 4]
                    .copy_from_slice(&cache.data[c * 6 + 2..c * 6 + 6]);
            }
            combined[c * combined_len + 4..(c + 1) * combined_len]
                .copy_from_slice(&up[c * up_len..(c + 1) * up_len]);
        }
        let mut new_cache = vec![0.0f32; D_MODEL * 4];
        for c in 0..D_MODEL {
            new_cache[c * 4..(c + 1) * 4].copy_from_slice(
                &combined[c * combined_len + combined_len - 4..(c + 1) * combined_len],
            );
        }
        let (o, out_len) = self.up_conv.forward(&combined, combined_len, 1, 1, 0, 0);
        (to_time_major(&o, D_MODEL, out_len), new_cache)
    }
}

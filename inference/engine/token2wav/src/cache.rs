use crate::error::Error;
use crate::tensor::GgufReader;

pub const CONFORMER_LAYERS: usize = 10;
pub const CONFORMER_TOKEN_LAYERS: usize = 6;
pub const CONFORMER_HEADS: usize = 8;
pub const CONFORMER_DK2: usize = 128;
pub const DIT_DEPTH: usize = 16;
const DIT_CNN_CACHE: usize = 1024 * 2;

#[derive(Clone)]
pub struct ConformerCnnCache {
    /// `[channel][time]`, 512 channels x 6 frames (2 lookahead + 4 up-layer).
    pub data: Vec<f32>,
}

impl ConformerCnnCache {
    pub fn zeros() -> Self {
        Self {
            data: vec![0.0f32; 512 * 6],
        }
    }
}

#[derive(Clone)]
pub struct ConformerAttCache {
    pub t: usize,
    /// `[layer][head][time][128]`; first 64 are key, last 64 value.
    pub data: Vec<f32>,
}

impl ConformerAttCache {
    pub fn layer_slice(&self, layer: usize) -> &[f32] {
        let len = CONFORMER_HEADS * self.t * CONFORMER_DK2;
        let start = layer * len;
        &self.data[start..start + len]
    }

    pub fn trim(&mut self, prompt_frames: usize, tail_frames: usize) {
        if self.t <= prompt_frames + tail_frames {
            return;
        }
        let old_t = self.t;
        let token_half = old_t / 2;
        let token_keep = prompt_frames / 2 + tail_frames / 2;
        let mel_keep = prompt_frames + tail_frames;
        let new_t = token_keep * 2;
        let mut out = vec![0.0f32; CONFORMER_LAYERS * CONFORMER_HEADS * new_t * CONFORMER_DK2];
        let old_layer = CONFORMER_HEADS * old_t * CONFORMER_DK2;
        let new_layer = CONFORMER_HEADS * new_t * CONFORMER_DK2;
        for layer in 0..CONFORMER_TOKEN_LAYERS {
            let src = &self.data[layer * old_layer..(layer + 1) * old_layer];
            for head in 0..CONFORMER_HEADS {
                for ti in 0..token_keep {
                    let src_t = if ti < prompt_frames / 2 {
                        ti
                    } else {
                        token_half - (tail_frames / 2) + (ti - prompt_frames / 2)
                    };
                    let src_off = (head * old_t + src_t) * CONFORMER_DK2;
                    let dst_layer = layer * new_layer;
                    for copy in 0..2 {
                        let dst_t = copy * token_keep + ti;
                        let dst_off = dst_layer + (head * new_t + dst_t) * CONFORMER_DK2;
                        out[dst_off..dst_off + CONFORMER_DK2]
                            .copy_from_slice(&src[src_off..src_off + CONFORMER_DK2]);
                    }
                }
            }
        }
        for layer in CONFORMER_TOKEN_LAYERS..CONFORMER_LAYERS {
            let src = &self.data[layer * old_layer..(layer + 1) * old_layer];
            for head in 0..CONFORMER_HEADS {
                for ti in 0..mel_keep {
                    let src_t = if ti < prompt_frames {
                        ti
                    } else {
                        old_t - tail_frames + (ti - prompt_frames)
                    };
                    let src_off = (head * old_t + src_t) * CONFORMER_DK2;
                    let dst_off = layer * new_layer + (head * new_t + ti) * CONFORMER_DK2;
                    out[dst_off..dst_off + CONFORMER_DK2]
                        .copy_from_slice(&src[src_off..src_off + CONFORMER_DK2]);
                }
            }
        }
        self.t = new_t;
        self.data = out;
    }
}

#[derive(Clone)]
pub struct DiTCnnCache {
    pub steps: usize,
    pub depth: usize,
    /// `[step][depth][batch][c=1024][t=2]`.
    pub data: Vec<f32>,
}

impl DiTCnnCache {
    pub fn new_zero(steps: usize, depth: usize) -> Self {
        Self {
            steps,
            depth,
            data: vec![0.0f32; steps * depth * 2 * DIT_CNN_CACHE],
        }
    }

    pub fn entry(&self, step: usize, depth: usize, batch: usize) -> &[f32] {
        let index = ((step * self.depth + depth) * 2 + batch) * DIT_CNN_CACHE;
        &self.data[index..index + DIT_CNN_CACHE]
    }

    pub fn entry_mut(&mut self, step: usize, depth: usize, batch: usize) -> &mut [f32] {
        let index = ((step * self.depth + depth) * 2 + batch) * DIT_CNN_CACHE;
        &mut self.data[index..index + DIT_CNN_CACHE]
    }
}

#[derive(Clone)]
pub struct DiTAttCache {
    pub steps: usize,
    pub depth: usize,
    pub t: usize,
    /// `[step][depth][batch][head=8][time][128]`.
    pub data: Vec<f32>,
}

impl DiTAttCache {
    pub fn new_zero(steps: usize, depth: usize, t: usize) -> Self {
        Self {
            steps,
            depth,
            t,
            data: vec![0.0f32; steps * depth * 2 * 8 * t * 128],
        }
    }

    pub fn entry(&self, step: usize, depth: usize, batch: usize) -> &[f32] {
        let stride = 8 * self.t * 128;
        let index = ((step * self.depth + depth) * 2 + batch) * stride;
        &self.data[index..index + stride]
    }

    pub fn entry_mut(&mut self, step: usize, depth: usize, batch: usize) -> &mut [f32] {
        let stride = 8 * self.t * 128;
        let index = ((step * self.depth + depth) * 2 + batch) * stride;
        &mut self.data[index..index + stride]
    }

    pub fn trim(&mut self, prompt_frames: usize, tail_frames: usize) {
        if self.t <= prompt_frames + tail_frames {
            return;
        }
        let old_t = self.t;
        let new_t = prompt_frames + tail_frames;
        let blocks = self.steps * self.depth * 2 * 8;
        let old_stride = old_t * 128;
        let new_stride = new_t * 128;
        let mut out = vec![0.0f32; blocks * new_stride];
        for block in 0..blocks {
            let src = &self.data[block * old_stride..(block + 1) * old_stride];
            let dst = &mut out[block * new_stride..(block + 1) * new_stride];
            dst[..prompt_frames * 128].copy_from_slice(&src[..prompt_frames * 128]);
            let tail_src = (old_t - tail_frames) * 128;
            dst[prompt_frames * 128..]
                .copy_from_slice(&src[tail_src..tail_src + tail_frames * 128]);
        }
        self.t = new_t;
        self.data = out;
    }
}

pub struct PromptCache {
    pub conformer_cnn: ConformerCnnCache,
    pub conformer_att: ConformerAttCache,
    pub estimator_cnn: DiTCnnCache,
    pub estimator_att: DiTAttCache,
    pub spk: Vec<f32>,
    pub n_timesteps: usize,
}

pub fn load_prompt_cache(reader: &GgufReader) -> Result<PromptCache, Error> {
    let pc_cnn = reader.tensor_checked("prompt_cache.conformer_cnn_cache", &[1, 6, 512])?;
    let pc_att = reader.tensor_checked("prompt_cache.conformer_att_cache", &[10, 8, 302, 128])?;
    let pc_ecnn = reader.tensor_checked("prompt_cache.estimator_cnn_cache", &[2, 80, 2, 1024])?;
    let pc_eatt = reader.tensor_checked("prompt_cache.estimator_att_cache", &[2, 640, 302, 128])?;
    let spk = reader.tensor_checked("prompt_cache.spk_cb", &[1, 192])?;
    let mut conformer_cnn = vec![0.0f32; 512 * 6];
    for t in 0..6 {
        for c in 0..512 {
            conformer_cnn[c * 6 + t] = pc_cnn[t * 512 + c];
        }
    }
    let conformer_att = ConformerAttCache {
        t: 302,
        data: pc_att,
    };
    let steps = 5usize;
    let depth = DIT_DEPTH;
    let mut estimator_cnn = vec![0.0f32; steps * depth * 2 * DIT_CNN_CACHE];
    for step in 0..steps {
        for d in 0..depth {
            let sd = step * depth + d;
            for b in 0..2 {
                let dst_base = ((sd * 2 + b) * 1024) * 2;
                for t in 0..2 {
                    for c in 0..1024 {
                        let src = (((b * 80 + sd) * 2 + t) * 1024) + c;
                        estimator_cnn[dst_base + c * 2 + t] = pc_ecnn[src];
                    }
                }
            }
        }
    }
    let mut estimator_att = vec![0.0f32; steps * depth * 2 * 8 * 302 * 128];
    let block = 8 * 302 * 128;
    for sd in 0..(steps * depth) {
        for b in 0..2 {
            let dst = (sd * 2 + b) * block;
            let src = b * 80 * block + sd * block;
            estimator_att[dst..dst + block].copy_from_slice(&pc_eatt[src..src + block]);
        }
    }
    Ok(PromptCache {
        conformer_cnn: ConformerCnnCache {
            data: conformer_cnn,
        },
        conformer_att,
        estimator_cnn: DiTCnnCache {
            steps,
            depth,
            data: estimator_cnn,
        },
        estimator_att: DiTAttCache {
            steps,
            depth,
            t: 302,
            data: estimator_att,
        },
        spk,
        n_timesteps: steps,
    })
}

use crate::cache::{DiTAttCache, DiTCnnCache, DIT_DEPTH};
use crate::dit::DiTWeights;
use crate::error::Error;
use crate::rng::torch_randn_1d;

pub const CFG_RATE: f32 = 0.7;
const NOISE_FRAMES: usize = 50 * 600;
const MEL_DIM: usize = 80;

pub struct FlowMatcher {
    dit: DiTWeights,
    noise: Vec<f32>,
}

impl FlowMatcher {
    pub fn load(reader: &crate::tensor::GgufReader, noise_seed: u64) -> Result<Self, Error> {
        let dit = DiTWeights::load(reader)?;
        let noise = torch_randn_1d(noise_seed, MEL_DIM * NOISE_FRAMES);
        Ok(Self { dit, noise })
    }

    pub fn forward_chunk(
        &self,
        mu: &[f32],
        spks: &[f32],
        cond: &[f32],
        n_timesteps: usize,
        cnn_cache: &DiTCnnCache,
        att_cache: &DiTAttCache,
    ) -> Result<(Vec<f32>, DiTCnnCache, DiTAttCache), Error> {
        let t = mu.len() / MEL_DIM;
        if !mu.len().is_multiple_of(MEL_DIM) || cond.len() != mu.len() || spks.len() != MEL_DIM {
            return Err(Error::Invalid("flow matching input shape mismatch".into()));
        }
        if n_timesteps == 0
            || n_timesteps != cnn_cache.steps
            || n_timesteps != att_cache.steps
            || cnn_cache.depth != DIT_DEPTH
            || att_cache.depth != DIT_DEPTH
        {
            return Err(Error::Invalid(
                "flow cache timestep/depth does not match the prompt cache (5 steps required)"
                    .into(),
            ));
        }
        let offset = att_cache.t;
        if offset + t > NOISE_FRAMES {
            return Err(Error::Invalid(
                "flow noise table exhausted (stream longer than 600 s)".into(),
            ));
        }
        let mut x = vec![0.0f32; MEL_DIM * t];
        for c in 0..MEL_DIM {
            let src = c * NOISE_FRAMES + offset;
            x[c * t..(c + 1) * t].copy_from_slice(&self.noise[src..src + t]);
        }
        let t_span = cosine_schedule(n_timesteps);
        let mut new_cnn = DiTCnnCache::new_zero(n_timesteps, DIT_DEPTH);
        let new_t = offset + t;
        let mut new_att = DiTAttCache::new_zero(n_timesteps, DIT_DEPTH, new_t);
        let mut dt = t_span[1] - t_span[0];
        let mut t_cur = t_span[0];
        for step in 0..n_timesteps {
            let c_emb = self.dit.t_embed(t_cur);
            let dphi0 = self.estimate(
                &x,
                mu,
                spks,
                cond,
                t,
                &c_emb,
                step,
                0,
                cnn_cache,
                att_cache,
                offset,
                &mut new_cnn,
                &mut new_att,
            );
            let zeros = vec![0.0f32; mu.len()];
            let zero_spk = vec![0.0f32; MEL_DIM];
            let dphi1 = self.estimate(
                &x,
                &zeros,
                &zero_spk,
                &zeros,
                t,
                &c_emb,
                step,
                1,
                cnn_cache,
                att_cache,
                offset,
                &mut new_cnn,
                &mut new_att,
            );
            for ((value, &phi0), &phi1) in x.iter_mut().zip(&dphi0).zip(&dphi1) {
                *value += dt * ((1.0 + CFG_RATE) * phi0 - CFG_RATE * phi1);
            }
            t_cur += dt;
            if step + 1 < n_timesteps {
                dt = t_span[step + 2] - t_cur;
            }
        }
        Ok((x, new_cnn, new_att))
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate(
        &self,
        x: &[f32],
        mu: &[f32],
        spks: &[f32],
        cond: &[f32],
        t: usize,
        c_emb: &[f32],
        step: usize,
        branch: usize,
        cnn_cache: &DiTCnnCache,
        att_cache: &DiTAttCache,
        old_t: usize,
        new_cnn: &mut DiTCnnCache,
        new_att: &mut DiTAttCache,
    ) -> Vec<f32> {
        let mut packed = vec![0.0f32; t * 320];
        for ti in 0..t {
            let base = ti * 320;
            for c in 0..MEL_DIM {
                packed[base + c] = x[c * t + ti];
                packed[base + 80 + c] = mu[c * t + ti];
                packed[base + 160 + c] = spks[c];
                packed[base + 240 + c] = cond[c * t + ti];
            }
        }
        let mut h = self.dit.in_proj(&packed, t);
        for depth in 0..DIT_DEPTH {
            let old_cnn = cnn_cache.entry(step, depth, branch);
            let old_att = att_cache.entry(step, depth, branch);
            let (block_cnn, block_att) = self.dit.forward_block(
                depth,
                &mut h,
                t,
                c_emb,
                Some(old_cnn),
                Some((old_att, old_t)),
            );
            new_cnn
                .entry_mut(step, depth, branch)
                .copy_from_slice(&block_cnn);
            new_att
                .entry_mut(step, depth, branch)
                .copy_from_slice(&block_att);
        }
        self.dit.finalize(&h, t, c_emb)
    }
}

fn cosine_schedule(n_timesteps: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_timesteps + 1];
    let step = 1.0f32 / n_timesteps as f32;
    let pi = std::f32::consts::PI;
    for (i, value) in out.iter_mut().enumerate() {
        let linear = if i == n_timesteps {
            1.0f32
        } else {
            i as f32 * step
        };
        *value = 1.0 - (linear * 0.5f32 * pi).cos();
    }
    out
}

use crate::error::Error;

pub const SQRT_HIDDEN: f32 = 22.627_417;

pub fn layer_norm_in_place(
    x: &mut [f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    let inv_dim = 1.0 / dim as f32;
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut sum = 0.0f32;
        for &v in row.iter() {
            sum += v;
        }
        let mean = sum * inv_dim;
        let mut var = 0.0f32;
        for &v in row.iter() {
            let d = v - mean;
            var += d * d;
        }
        let rstd = 1.0 / (var * inv_dim + eps).sqrt();
        for d in 0..dim {
            let mut v = (row[d] - mean) * rstd;
            if let Some(w) = weight {
                v *= w[d];
            }
            if let Some(b) = bias {
                v += b[d];
            }
            row[d] = v;
        }
    }
}

pub fn layer_norm(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    layer_norm_in_place(&mut out, rows, dim, weight, bias, eps);
    out
}

pub fn l2_normalize_in_place(x: &mut [f32], eps: f32) {
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let norm = sum.sqrt().max(eps);
    let inv = 1.0 / norm;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn gelu_tanh(x: f32) -> f32 {
    let inner = 0.797_884_6f32 * (x + 0.044715f32 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

pub fn mish(x: f32) -> f32 {
    let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
    x * softplus.tanh()
}

pub fn leaky_relu_in_place(x: &mut [f32], slope: f32) {
    for v in x.iter_mut() {
        if *v <= 0.0 {
            *v *= slope;
        }
    }
}

pub fn silu_slice(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

pub fn gelu_slice(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu_tanh(*v);
    }
}

pub fn mish_slice(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = mish(*v);
    }
}

pub fn softmax_in_place(row: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        a0 += a[i] * b[i];
        a1 += a[i + 1] * b[i + 1];
        a2 += a[i + 2] * b[i + 2];
        a3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        a0 += a[i] * b[i];
        i += 1;
    }
    (a0 + a1) + (a2 + a3)
}

/// Time-major `[t][c]` to channel-major `[c][t]`.
pub fn to_channel_major(x: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t * c];
    for ti in 0..t {
        let row = &x[ti * c..(ti + 1) * c];
        for ci in 0..c {
            out[ci * t + ti] = row[ci];
        }
    }
    out
}

/// Channel-major `[c][t]` to time-major `[t][c]`.
pub fn to_time_major(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t * c];
    for ti in 0..t {
        let row = &mut out[ti * c..(ti + 1) * c];
        for ci in 0..c {
            row[ci] = x[ci * t + ti];
        }
    }
    out
}

/// Nearest-neighbour repeat along time for channel-major input.
pub fn upsample_nearest(x: &[f32], ch: usize, len: usize, factor: usize) -> Vec<f32> {
    let out_len = len * factor;
    let mut out = vec![0.0f32; ch * out_len];
    for c in 0..ch {
        let src = &x[c * len..(c + 1) * len];
        let dst = &mut out[c * out_len..(c + 1) * out_len];
        for (i, &value) in src.iter().enumerate() {
            dst[i * factor..(i + 1) * factor].fill(value);
        }
    }
    out
}

pub fn embedding_lookup(
    tokens: &[u32],
    rows: usize,
    dim: usize,
    table: &[f32],
) -> Result<Vec<f32>, Error> {
    let mut out = vec![0.0f32; tokens.len() * dim];
    for (ti, &token) in tokens.iter().enumerate() {
        let row = token as usize;
        if row >= rows {
            return Err(Error::Invalid(format!(
                "audio token {token} out of range 0..{rows}"
            )));
        }
        out[ti * dim..(ti + 1) * dim].copy_from_slice(&table[row * dim..(row + 1) * dim]);
    }
    Ok(out)
}

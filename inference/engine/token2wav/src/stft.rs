pub const N_FFT: usize = 16;
pub const HOP: usize = 4;
pub const BINS: usize = N_FFT / 2 + 1;

pub fn hann_window() -> [f32; N_FFT] {
    let mut window = [0.0f32; N_FFT];
    let pi = std::f32::consts::PI;
    for (n, value) in window.iter_mut().enumerate() {
        *value = 0.5 - 0.5 * (2.0 * pi * n as f32 / N_FFT as f32).cos();
    }
    window
}

fn dft_tables() -> ([f32; BINS * N_FFT], [f32; BINS * N_FFT]) {
    let mut cos = [0.0f32; BINS * N_FFT];
    let mut sin = [0.0f32; BINS * N_FFT];
    let two_pi = std::f64::consts::TAU;
    for k in 0..BINS {
        for n in 0..N_FFT {
            let angle = two_pi * (k as f64) * (n as f64) / (N_FFT as f64);
            cos[k * N_FFT + n] = angle.cos() as f32;
            sin[k * N_FFT + n] = angle.sin() as f32;
        }
    }
    (cos, sin)
}

/// `torch.stft(x, 16, 4, 16, window=hann_window(16), center=True,
/// pad_mode='reflect', normalized=False, onesided=True)`.
/// Returns real and imag as `[BINS][frames]` and the frame count.
pub fn stft(x: &[f32]) -> (Vec<f32>, Vec<f32>, usize) {
    let n = x.len();
    let pad = N_FFT / 2;
    if n == 0 {
        return (Vec::new(), Vec::new(), 0);
    }
    let mut padded = vec![0.0f32; n + 2 * pad];
    for i in 0..pad {
        padded[i] = x[pad - i];
    }
    padded[pad..pad + n].copy_from_slice(x);
    for i in 0..pad {
        padded[pad + n + i] = x[n - 2 - i];
    }
    let window = hann_window();
    let (cos, sin) = dft_tables();
    let frames = 1 + (n + 2 * pad - N_FFT) / HOP;
    let mut real = vec![0.0f32; BINS * frames];
    let mut imag = vec![0.0f32; BINS * frames];
    for t in 0..frames {
        let base = t * HOP;
        for k in 0..BINS {
            let mut acc_re = 0.0f32;
            let mut acc_im = 0.0f32;
            for n0 in 0..N_FFT {
                let v = padded[base + n0] * window[n0];
                acc_re += v * cos[k * N_FFT + n0];
                acc_im -= v * sin[k * N_FFT + n0];
            }
            real[k * frames + t] = acc_re;
            imag[k * frames + t] = acc_im;
        }
    }
    (real, imag, frames)
}

/// Inverse of `stft` matching `torch.istft(..., center=True)` for hop 4.
pub fn istft(real: &[f32], imag: &[f32], frames: usize) -> Vec<f32> {
    if frames == 0 {
        return Vec::new();
    }
    let window = hann_window();
    let (cos, sin) = dft_tables();
    let full_len = (frames - 1) * HOP + N_FFT;
    let mut buffer = vec![0.0f32; full_len];
    let mut envelope = vec![0.0f32; full_len];
    let inv_n = 1.0 / N_FFT as f32;
    for t in 0..frames {
        let base = t * HOP;
        let mut frame = [0.0f32; N_FFT];
        for (n, value) in frame.iter_mut().enumerate() {
            let mut acc = real[t];
            let sign = if n % 2 == 0 { 1.0f32 } else { -1.0f32 };
            acc += real[(N_FFT / 2) * frames + t] * sign;
            for k in 1..N_FFT / 2 {
                let theta_idx = k * N_FFT + n;
                let c = cos[theta_idx];
                let s = sin[theta_idx];
                acc += 2.0 * (real[k * frames + t] * c - imag[k * frames + t] * s);
            }
            *value = acc * inv_n;
        }
        for n in 0..N_FFT {
            let w = window[n];
            buffer[base + n] += frame[n] * w;
            envelope[base + n] += w * w;
        }
    }
    for i in 0..full_len {
        if envelope[i] > 1e-8 {
            buffer[i] /= envelope[i];
        }
    }
    let pad = N_FFT / 2;
    buffer[pad..full_len - pad].to_vec()
}

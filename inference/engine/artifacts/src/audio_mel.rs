//! Pure-Rust centered STFT and mel projection for the Whisper audio front-end.

use std::f64::consts::PI;

#[derive(Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
}

pub(crate) struct MelTransform {
    n_fft: usize,
    n_bins: usize,
    hop_length: usize,
    window: Vec<f64>,
    root_cos: Vec<f64>,
    root_sin: Vec<f64>,
}

impl MelTransform {
    pub(crate) fn new(n_fft: usize, hop_length: usize) -> Self {
        let n_bins = n_fft / 2 + 1;
        let phase = |index: usize| 2.0 * PI * index as f64 / n_fft as f64;
        let root_cos: Vec<f64> = (0..n_fft).map(|index| phase(index).cos()).collect();
        let root_sin: Vec<f64> = (0..n_fft).map(|index| phase(index).sin()).collect();
        let window = (0..n_fft)
            .map(|index| 0.5 * (1.0 - root_cos[index]))
            .collect();
        Self {
            n_fft,
            n_bins,
            hop_length,
            window,
            root_cos,
            root_sin,
        }
    }

    /// `log10(max(mel, log_minimum))` of `frames` frames, row-major `[n_mel, frames]`.
    pub(crate) fn log_mel(
        &self,
        padded: &[f32],
        frames: usize,
        filterbank: &[f32],
        n_mel: usize,
        log_minimum: f64,
    ) -> Vec<f64> {
        let mut output = vec![0.0; n_mel * frames];
        let mut frame_values = vec![0.0; n_mel];
        for frame in 0..frames {
            self.log_mel_frame(
                padded,
                frame,
                filterbank,
                n_mel,
                log_minimum,
                &mut frame_values,
            );
            for mel in 0..n_mel {
                output[mel * frames + frame] = frame_values[mel];
            }
        }
        output
    }

    pub(crate) fn log_mel_frame(
        &self,
        padded: &[f32],
        frame: usize,
        filterbank: &[f32],
        n_mel: usize,
        log_minimum: f64,
        output: &mut [f64],
    ) {
        let start = frame * self.hop_length;
        let source = &padded[start..start + self.n_fft];
        let mut segment = vec![Complex::ZERO; self.n_fft];
        for (slot, (sample, window)) in segment.iter_mut().zip(source.iter().zip(&self.window)) {
            *slot = Complex {
                re: f64::from(*sample) * window,
                im: 0.0,
            };
        }
        let spectrum = self.fft(&segment);
        let power: Vec<f64> = spectrum[..self.n_bins]
            .iter()
            .map(|value| value.re * value.re + value.im * value.im)
            .collect();
        for (mel, slot) in output.iter_mut().enumerate().take(n_mel) {
            let filters = &filterbank[mel * self.n_bins..(mel + 1) * self.n_bins];
            let energy: f64 = filters
                .iter()
                .zip(&power)
                .map(|(filter, value)| f64::from(*filter) * value)
                .sum();
            *slot = energy.max(log_minimum).log10();
        }
    }

    fn fft(&self, input: &[Complex]) -> Vec<Complex> {
        dft(input, &self.root_cos, &self.root_sin)
    }
}

fn dft(input: &[Complex], root_cos: &[f64], root_sin: &[f64]) -> Vec<Complex> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    let radix = smallest_factor(n);
    if radix == n {
        return naive_dft(input, root_cos, root_sin);
    }
    let sub_len = n / radix;
    let parts: Vec<Vec<Complex>> = (0..radix)
        .map(|r| {
            (0..sub_len)
                .map(|j| input[j * radix + r])
                .collect::<Vec<_>>()
        })
        .map(|part| dft(&part, root_cos, root_sin))
        .collect();
    let root_len = root_cos.len();
    let step = root_len / n;
    let mut output = vec![Complex::ZERO; n];
    for (k, slot) in output.iter_mut().enumerate() {
        let mut sum = Complex::ZERO;
        for (r, part) in parts.iter().enumerate() {
            let index = ((r * k) % n) * step;
            let cos = root_cos[index];
            let sin = root_sin[index];
            let value = part[k % sub_len];
            sum.re += value.re * cos + value.im * sin;
            sum.im += value.im * cos - value.re * sin;
        }
        *slot = sum;
    }
    output
}

fn naive_dft(input: &[Complex], root_cos: &[f64], root_sin: &[f64]) -> Vec<Complex> {
    let n = input.len();
    let root_len = root_cos.len();
    let step = root_len / n;
    let mut output = vec![Complex::ZERO; n];
    for (k, slot) in output.iter_mut().enumerate() {
        let mut sum = Complex::ZERO;
        for (j, value) in input.iter().enumerate() {
            let index = ((j * k) % n) * step;
            let cos = root_cos[index];
            let sin = root_sin[index];
            sum.re += value.re * cos + value.im * sin;
            sum.im += value.im * cos - value.re * sin;
        }
        *slot = sum;
    }
    output
}

fn smallest_factor(n: usize) -> usize {
    let mut factor = 2;
    while factor * factor <= n {
        if n % factor == 0 {
            return factor;
        }
        factor += 1;
    }
    n
}

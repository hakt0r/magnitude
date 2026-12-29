use crate::error::Error;
use crate::hift_weights::{HiFTWeights, ResBlockWeights};
use crate::ops::{leaky_relu_in_place, upsample_nearest};
use crate::rng::SineNoiseStream;
use crate::stft::{istft, stft, BINS, N_FFT};

pub const SAMPLE_RATE: usize = 24_000;
pub const FRAME_HOP: usize = 480;
pub const HARMONICS: usize = 9;
pub const AUDIO_LIMIT: f32 = 0.99;
const LRELU_SLOPE: f32 = 0.1;
const SINE_AMP: f32 = 0.1;
const NOISE_STD: f32 = 0.003;
const VOICED_THRESHOLD: f32 = 10.0;
const UPSAMPLE_RATES: [usize; 3] = [8, 5, 3];
const DILATIONS: [usize; 3] = [1, 3, 5];
const MEL_CHANNELS: usize = 80;

pub struct CausalHiFT {
    pub weights: HiFTWeights,
}

impl CausalHiFT {
    pub fn load(reader: &crate::tensor::GgufReader) -> Result<Self, Error> {
        Ok(Self {
            weights: HiFTWeights::load(reader)?,
        })
    }

    pub fn f0_predict(
        &self,
        mel: &[f32],
        mel_len: usize,
        finalize: bool,
    ) -> Result<Vec<f32>, Error> {
        let expected = mel_value_count(mel_len)?;
        if mel.len() != expected {
            return Err(Error::Invalid(format!(
                "f0_predict mel has {} values, expected {expected}",
                mel.len()
            )));
        }
        let mut x: Vec<f64> = mel.iter().map(|&v| f64::from(v)).collect();
        let mut len = mel_len;
        let pad_right = if finalize { 3 } else { 0 };
        let (y, out_len) = self.weights.f0.condnet[0].forward(&x, len, 0, pad_right);
        x = y;
        len = out_len;
        for v in x.iter_mut() {
            *v = elu64(*v);
        }
        for conv in self.weights.f0.condnet.iter().skip(1) {
            let (y, out_len) = conv.forward(&x, len, 2, 0);
            x = y;
            len = out_len;
            for v in x.iter_mut() {
                *v = elu64(*v);
            }
        }
        let mut f0 = vec![0.0f32; len];
        let channels = 512;
        for t in 0..len {
            let mut acc = self.weights.f0.classifier_b;
            for c in 0..channels {
                acc += x[c * len + t] * self.weights.f0.classifier_w[c];
            }
            f0[t] = (acc.abs()) as f32;
        }
        Ok(f0)
    }

    pub fn source_from_f0(&self, f0: &[f32], seed: u64) -> Vec<f32> {
        let t_frames = f0.len();
        let n = t_frames * FRAME_HOP;
        let mut noise = SineNoiseStream::new(seed);
        let harmonics: [f32; HARMONICS] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mut rad = vec![0.0f32; t_frames * HARMONICS];
        for f in 0..t_frames {
            for k in 0..HARMONICS {
                let fnv = f0[f] * harmonics[k];
                rad[f * HARMONICS + k] = (fnv / SAMPLE_RATE as f32) % 1.0f32;
            }
        }
        let mut cumsum = vec![0.0f32; t_frames * HARMONICS];
        let mut running = [0.0f32; HARMONICS];
        for f in 0..t_frames {
            for k in 0..HARMONICS {
                running[k] += rad[f * HARMONICS + k];
                cumsum[f * HARMONICS + k] = running[k];
            }
        }
        let pi = std::f32::consts::PI;
        let mut out = vec![0.0f32; n];
        for f in 0..t_frames {
            let uv = if f0[f] > VOICED_THRESHOLD {
                1.0f32
            } else {
                0.0f32
            };
            let noise_amp = uv * NOISE_STD + ((1.0 - uv) * SINE_AMP) / 3.0;
            let mut sine = [0.0f32; HARMONICS];
            for k in 0..HARMONICS {
                let p = ((cumsum[f * HARMONICS + k] * 2.0) * pi) * FRAME_HOP as f32;
                sine[k] = p.sin();
            }
            let frame_noise = noise.rows(f * FRAME_HOP, FRAME_HOP);
            for s in 0..FRAME_HOP {
                let sample = f * FRAME_HOP + s;
                let mut acc = self.weights.source_b;
                for k in 0..HARMONICS {
                    let noise_val = frame_noise[s * HARMONICS + k];
                    let wave = (sine[k] * SINE_AMP * uv) + noise_amp * noise_val;
                    acc += wave * self.weights.source_w[k];
                }
                out[sample] = acc.tanh();
            }
        }
        out
    }

    pub fn source_streaming(
        &self,
        f0: &[f32],
        frame_offset: usize,
        phase: &mut [f64; HARMONICS],
        noise: &mut SineNoiseStream,
    ) -> Vec<f32> {
        let t_frames = f0.len();
        if t_frames == 0 {
            return Vec::new();
        }
        let n = t_frames * FRAME_HOP;
        let table = noise.rows(frame_offset * FRAME_HOP, n);
        let mut cycles = vec![0.0f64; t_frames * HARMONICS];
        let mut running = [0.0f64; HARMONICS];
        for f in 0..t_frames {
            for k in 0..HARMONICS {
                let harmonic = (k + 1) as f32;
                let inc = ((f0[f] * harmonic) / SAMPLE_RATE as f32) % 1.0f32;
                running[k] += f64::from(inc);
                cycles[f * HARMONICS + k] = running[k] * FRAME_HOP as f64 + phase[k];
            }
        }
        let last = (t_frames - 1) * HARMONICS;
        for k in 0..HARMONICS {
            phase[k] = cycles[last + k].rem_euclid(1.0);
        }
        let mut out = vec![0.0f32; n];
        for f in 0..t_frames {
            let uv = if f0[f] > VOICED_THRESHOLD {
                1.0f32
            } else {
                0.0f32
            };
            let noise_amp = uv * NOISE_STD + ((1.0 - uv) * SINE_AMP) / 3.0;
            let mut sine = [0.0f32; HARMONICS];
            for k in 0..HARMONICS {
                let cycles_mod = cycles[f * HARMONICS + k].rem_euclid(1.0);
                sine[k] = (cycles_mod * std::f64::consts::TAU).sin() as f32;
            }
            for s in 0..FRAME_HOP {
                let sample = f * FRAME_HOP + s;
                let mut acc = self.weights.source_b;
                for k in 0..HARMONICS {
                    let noise_val = table[sample * HARMONICS + k];
                    let wave = (sine[k] * SINE_AMP * uv) + noise_amp * noise_val;
                    acc += wave * self.weights.source_w[k];
                }
                out[sample] = acc.tanh();
            }
        }
        out
    }

    fn resblock(&self, rb: &ResBlockWeights, x: &[f32], channels: usize, len: usize) -> Vec<f32> {
        let mut out = x.to_vec();
        for (index, dilation) in DILATIONS.iter().copied().enumerate() {
            let mut xt = out.clone();
            snake_in_place(&mut xt, channels, len, &rb.activations1[index]);
            let k1 = rb.convs1[index].k;
            let pad1 = (k1 - 1) * dilation;
            let (mut conv1, _) = rb.convs1[index].forward(&xt, len, 1, dilation, pad1, 0);
            snake_in_place(&mut conv1, channels, len, &rb.activations2[index]);
            let k2 = rb.convs2[index].k;
            let (conv2, _) = rb.convs2[index].forward(&conv1, len, 1, 1, k2 - 1, 0);
            for i in 0..out.len() {
                out[i] += conv2[i];
            }
        }
        out
    }

    pub fn decode(
        &self,
        mel: &[f32],
        mel_len: usize,
        source: &[f32],
        finalize: bool,
    ) -> Result<Vec<f32>, Error> {
        let expected = mel_value_count(mel_len)?;
        if mel_len == 0 {
            return Err(Error::Invalid(
                "HiFT decode requires at least one mel frame".into(),
            ));
        }
        if mel.len() != expected {
            return Err(Error::Invalid(format!(
                "decode mel has {} values, expected {expected}",
                mel.len()
            )));
        }
        if source.len() < N_FFT / 2 + 1 {
            return Err(Error::Invalid(format!(
                "decode source has {} samples, need at least {}",
                source.len(),
                N_FFT / 2 + 1
            )));
        }
        let (s_re, s_im, frames) = stft(source);
        let drop_frames = if finalize { 0 } else { 480 };
        if frames < drop_frames {
            return Err(Error::Invalid("source too short for HiFT decode".into()));
        }
        let s_frames = frames - drop_frames;
        let mut s_stft = vec![0.0f32; 18 * s_frames];
        for k in 0..BINS {
            s_stft[k * s_frames..(k + 1) * s_frames]
                .copy_from_slice(&s_re[k * frames..k * frames + s_frames]);
            s_stft[(BINS + k) * s_frames..(BINS + k + 1) * s_frames]
                .copy_from_slice(&s_im[k * frames..k * frames + s_frames]);
        }
        let (mut x, mut x_len) = if finalize {
            self.weights.conv_pre.forward(mel, mel_len, 1, 1, 0, 4)
        } else {
            self.weights.conv_pre.forward(mel, mel_len, 1, 1, 0, 0)
        };
        if x_len == 0 && mel_len > 0 {
            return Err(Error::Invalid("conv_pre produced no frames".into()));
        }
        let mut channels = 512usize;
        for stage in 0..3 {
            leaky_relu_in_place(&mut x, LRELU_SLOPE);
            let factor = UPSAMPLE_RATES[stage];
            let up = upsample_nearest(&x, channels, x_len, factor);
            let up_len = x_len * factor;
            let k = self.weights.ups[stage].k;
            let (up_conv, out_len) = self.weights.ups[stage].forward(&up, up_len, 1, 1, k - 1, 0);
            x = up_conv;
            x_len = out_len;
            channels = self.weights.ups[stage].out_ch;
            if stage == 2 {
                let mut padded = vec![0.0f32; channels * (x_len + 1)];
                for c in 0..channels {
                    let src = &x[c * x_len..(c + 1) * x_len];
                    let dst = &mut padded[c * (x_len + 1)..(c + 1) * (x_len + 1)];
                    if x_len >= 2 {
                        dst[0] = src[1];
                        dst[1..].copy_from_slice(src);
                    } else {
                        dst[1..].copy_from_slice(src);
                    }
                }
                x = padded;
                x_len += 1;
            }
            let stride = [15usize, 3, 1][stage];
            let pad_left = if stage == 2 { 0 } else { stride - 1 };
            let (si, si_len) =
                self.weights.source_downs[stage].forward(&s_stft, s_frames, stride, 1, pad_left, 0);
            if si_len != x_len {
                return Err(Error::Invalid(format!(
                    "HiFT source downsample length {si_len} != {x_len}"
                )));
            }
            let si = self.resblock(&self.weights.source_resblocks[stage], &si, channels, si_len);
            for i in 0..x.len() {
                x[i] += si[i];
            }
            let mut sum = vec![0.0f32; x.len()];
            for sub in 0..3 {
                let rb = self.resblock(
                    &self.weights.resblocks[stage * 3 + sub],
                    &x,
                    channels,
                    x_len,
                );
                for i in 0..sum.len() {
                    sum[i] += rb[i];
                }
            }
            for v in sum.iter_mut() {
                *v /= 3.0;
            }
            x = sum;
        }
        leaky_relu_in_place(&mut x, 0.01);
        let (post, post_len) = self.weights.conv_post.forward(&x, x_len, 1, 1, 6, 0);
        let mut real = vec![0.0f32; BINS * post_len];
        let mut imag = vec![0.0f32; BINS * post_len];
        for k in 0..BINS {
            for t in 0..post_len {
                let mag = post[k * post_len + t].exp().min(100.0f32);
                let phase = post[(BINS + k) * post_len + t].sin();
                real[k * post_len + t] = mag * phase.cos();
                imag[k * post_len + t] = mag * phase.sin();
            }
        }
        let mut audio = istft(&real, &imag, post_len);
        if !finalize {
            let drop_samples = 480;
            if audio.len() < drop_samples {
                return Err(Error::Invalid("HiFT output shorter than one frame".into()));
            }
            audio.truncate(audio.len() - drop_samples);
        }
        for v in audio.iter_mut() {
            *v = v.clamp(-AUDIO_LIMIT, AUDIO_LIMIT);
        }
        Ok(audio)
    }

    pub fn inference_full(
        &self,
        mel: &[f32],
        mel_len: usize,
        seed: u64,
    ) -> Result<Vec<f32>, Error> {
        let f0 = self.f0_predict(mel, mel_len, true)?;
        let source = self.source_from_f0(&f0, seed);
        self.decode(mel, mel_len, &source, true)
    }
}

fn mel_value_count(mel_len: usize) -> Result<usize, Error> {
    mel_len
        .checked_mul(MEL_CHANNELS)
        .ok_or_else(|| Error::Invalid("mel frame count overflow".into()))
}

fn elu64(x: f64) -> f64 {
    if x > 0.0 {
        x
    } else {
        x.exp() - 1.0
    }
}

pub fn snake_in_place(x: &mut [f32], channels: usize, len: usize, alpha: &[f32]) {
    for c in 0..channels {
        let a = alpha[c];
        let inv = 1.0 / (a + 1e-9);
        let row = &mut x[c * len..(c + 1) * len];
        for v in row.iter_mut() {
            let s = (*v * a).sin();
            *v += inv * s * s;
        }
    }
}

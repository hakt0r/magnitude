use crate::error::{invalid, Error};
use crate::ops::gelu_in_place;

#[derive(Clone, Debug)]
pub(crate) struct Conv1d {
    pub out_ch: usize,
    pub in_ch: usize,
    pub kernel: usize,
    pub padding: usize,
    pub stride: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Conv1d {
    pub(crate) fn forward(&self, input: &[f32], len: usize) -> (Vec<f32>, usize) {
        let padded = len + 2 * self.padding;
        if self.kernel == 0 || padded < self.kernel {
            return (Vec::new(), 0);
        }
        let out_len = (padded - self.kernel) / self.stride + 1;
        let mut output = vec![0.0f32; self.out_ch * out_len];
        for out_channel in 0..self.out_ch {
            let out_row = &mut output[out_channel * out_len..(out_channel + 1) * out_len];
            out_row.fill(self.bias[out_channel]);
            for in_channel in 0..self.in_ch {
                let x_row = &input[in_channel * len..(in_channel + 1) * len];
                let weight_base = (out_channel * self.in_ch + in_channel) * self.kernel;
                for tap in 0..self.kernel {
                    let weight = self.weight[weight_base + tap];
                    let offset = tap as isize - self.padding as isize;
                    self.accumulate(out_row, x_row, len, offset, weight);
                }
            }
        }
        (output, out_len)
    }

    fn accumulate(
        &self,
        out_row: &mut [f32],
        x_row: &[f32],
        len: usize,
        offset: isize,
        weight: f32,
    ) {
        let out_len = out_row.len();
        let stride = self.stride as isize;
        let first_t = if offset >= 0 {
            0usize
        } else {
            ((-offset + stride - 1) / stride) as usize
        };
        let last_source = len as isize - 1 - offset;
        if last_source < 0 || first_t >= out_len {
            return;
        }
        let last_t = ((last_source / stride) as usize).min(out_len - 1);
        if first_t > last_t {
            return;
        }
        if self.stride == 1 {
            let start = (first_t as isize + offset) as usize;
            let count = last_t - first_t + 1;
            let source = &x_row[start..start + count];
            let target = &mut out_row[first_t..=last_t];
            for (slot, value) in target.iter_mut().zip(source) {
                *slot += weight * *value;
            }
        } else {
            let mut t = first_t;
            while t <= last_t {
                let index = (t as isize * stride + offset) as usize;
                out_row[t] += weight * x_row[index];
                t += 1;
            }
        }
    }
}

pub(crate) fn frontend(
    conv1: &Conv1d,
    conv2: &Conv1d,
    mel_data: &[f32],
    n_mel: usize,
    mel_frames: usize,
    extra: Option<(usize, usize)>,
) -> Result<(Vec<f32>, usize), Error> {
    if mel_data.len() != n_mel * mel_frames {
        return Err(invalid("mel data length does not match shape"));
    }
    if conv1.in_ch != n_mel || conv2.in_ch != conv1.out_ch {
        return Err(invalid("convolution channels do not chain from mel width"));
    }
    let (mut first, first_len) = conv1.forward(mel_data, mel_frames);
    gelu_in_place(&mut first);
    let (mut second, second_len) = conv2.forward(&first, first_len);
    gelu_in_place(&mut second);
    let (prefix, suffix) = match extra {
        Some((prefix_extra, suffix_extra)) => {
            crate::layout::conv_extra_remove(prefix_extra, suffix_extra)
        }
        None => (0, 0),
    };
    let start = prefix.min(second_len);
    let after_prefix = second_len - start;
    let end = if suffix > 0 && suffix < after_prefix {
        second_len - suffix
    } else {
        second_len
    };
    let frames = end - start;
    let hidden = conv2.out_ch;
    let mut output = vec![0.0f32; frames * hidden];
    for frame in 0..frames {
        let source_frame = start + frame;
        for channel in 0..hidden {
            output[frame * hidden + channel] = second[channel * second_len + source_frame];
        }
    }
    Ok((output, frames))
}

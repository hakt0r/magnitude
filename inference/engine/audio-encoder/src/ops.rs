pub(crate) const GELU_INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

pub(crate) fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

pub(crate) fn gelu_scalar(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x * GELU_INV_SQRT_2))
}

pub(crate) fn gelu_in_place(values: &mut [f32]) {
    for value in values {
        *value = gelu_scalar(f64::from(*value)) as f32;
    }
}

pub(crate) fn relu_in_place(values: &mut [f32]) {
    for value in values {
        if *value < 0.0 {
            *value = 0.0;
        }
    }
}

pub(crate) fn layer_norm(
    input: &[f32],
    rows: usize,
    width: usize,
    weight: &[f32],
    bias: &[f32],
    epsilon: f64,
) -> Vec<f32> {
    let mut output = vec![0.0f32; rows * width];
    for row in 0..rows {
        let source = &input[row * width..(row + 1) * width];
        let target = &mut output[row * width..(row + 1) * width];
        let mean = source.iter().map(|value| f64::from(*value)).sum::<f64>() / width as f64;
        let variance = source
            .iter()
            .map(|value| {
                let delta = f64::from(*value) - mean;
                delta * delta
            })
            .sum::<f64>()
            / width as f64;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        for (index, (slot, value)) in target.iter_mut().zip(source).enumerate() {
            *slot = (((f64::from(*value) - mean) * inverse) * f64::from(weight[index])
                + f64::from(bias[index])) as f32;
        }
    }
    output
}

pub(crate) fn avg_pool_time(
    input: &[f32],
    rows: usize,
    width: usize,
    kernel: usize,
    stride: usize,
) -> (Vec<f32>, usize) {
    if rows < kernel || kernel == 0 || stride == 0 {
        return (Vec::new(), 0);
    }
    let out_rows = (rows - kernel) / stride + 1;
    let mut output = vec![0.0f32; out_rows * width];
    for out_row in 0..out_rows {
        let target = &mut output[out_row * width..(out_row + 1) * width];
        for index in 0..kernel {
            let source =
                &input[(out_row * stride + index) * width..(out_row * stride + index + 1) * width];
            for (slot, value) in target.iter_mut().zip(source) {
                *slot += *value;
            }
        }
        for slot in target.iter_mut() {
            *slot /= kernel as f32;
        }
    }
    (output, out_rows)
}

pub(crate) fn softmax_in_place(scores: &mut [f32]) {
    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for score in scores.iter_mut() {
        let value = f64::from(*score - maximum).exp();
        *score = value as f32;
        sum += value;
    }
    if sum == 0.0 {
        return;
    }
    for score in scores.iter_mut() {
        *score = (f64::from(*score) / sum) as f32;
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Linear {
    pub out: usize,
    pub inp: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Linear {
    pub(crate) fn new(out: usize, inp: usize, weight: Vec<f32>, bias: Vec<f32>) -> Self {
        Self {
            out,
            inp,
            weight,
            bias,
        }
    }

    pub(crate) fn forward(&self, input: &[f32], rows: usize) -> Vec<f32> {
        let mut transposed = vec![0.0f32; self.inp * rows];
        for row in 0..rows {
            let source = &input[row * self.inp..(row + 1) * self.inp];
            for index in 0..self.inp {
                transposed[index * rows + row] = source[index];
            }
        }
        let mut output_transposed = vec![0.0f32; self.out * rows];
        for out_index in 0..self.out {
            let target = &mut output_transposed[out_index * rows..(out_index + 1) * rows];
            target.fill(self.bias[out_index]);
            let weight_row = &self.weight[out_index * self.inp..(out_index + 1) * self.inp];
            for (index, weight_value) in weight_row.iter().enumerate() {
                let source = &transposed[index * rows..(index + 1) * rows];
                for (slot, value) in target.iter_mut().zip(source) {
                    *slot += *weight_value * *value;
                }
            }
        }
        let mut output = vec![0.0f32; rows * self.out];
        for out_index in 0..self.out {
            let source = &output_transposed[out_index * rows..(out_index + 1) * rows];
            for row in 0..rows {
                output[row * self.out + out_index] = source[row];
            }
        }
        output
    }
}

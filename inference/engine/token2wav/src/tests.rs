use crate::hift::snake_in_place;
use crate::ops::{
    dot, gelu_tanh, layer_norm_in_place, mish, silu, softmax_in_place, to_channel_major,
    to_time_major, upsample_nearest,
};
use crate::rng::{torch_randn_1d, Mt19937, SineNoiseStream};
use crate::stft::{istft, stft};
use crate::tensor::{Conv1d, Linear};

fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "index {i}: {x} vs {y}");
    }
}

fn naive_conv(
    x: &[f32],
    in_ch: usize,
    len: usize,
    w: &[f32],
    b: &[f32],
    out_ch: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
) -> (Vec<f32>, usize) {
    let padded = len + pad_left + pad_right;
    let effective = dilation * (k - 1) + 1;
    if padded < effective {
        return (Vec::new(), 0);
    }
    let out_len = (padded - effective) / stride + 1;
    let mut out = vec![0.0f32; out_ch * out_len];
    for o in 0..out_ch {
        for t in 0..out_len {
            let mut acc = b[o];
            for i in 0..in_ch {
                for kk in 0..k {
                    let pos = t as isize * stride as isize + kk as isize * dilation as isize
                        - pad_left as isize;
                    if pos >= 0 && pos < len as isize {
                        acc += x[i * len + pos as usize] * w[(o * in_ch + i) * k + kk];
                    }
                }
            }
            out[o * out_len + t] = acc;
        }
    }
    (out, out_len)
}

#[test]
fn rng_uniform_matches_torch() {
    let mut rng = Mt19937::new(0);
    let got: Vec<f32> = (0..10).map(|_| rng.uniform_f32()).collect();
    let expected = [
        0.4962566, 0.7682218, 0.08847743, 0.13203049, 0.30742282, 0.6340787, 0.4900934, 0.89644474,
        0.45562798, 0.6323063,
    ];
    assert_close(&got, &expected, 1e-7);
}

#[test]
fn rng_normal_matches_torch() {
    let data = torch_randn_1d(0, 80 * 30000);
    let first = [
        -1.1258398,
        -1.1523602,
        -0.25057858,
        -0.43387884,
        0.8487103,
        0.69200915,
        -0.31601277,
        -2.1152194,
    ];
    assert_close(&data[..8], &first, 1e-5);
    assert!((data[302] - 0.98838925).abs() < 1e-5);
    assert!((data[79 * 30000 + 302] - -0.47616103).abs() < 1e-5);
}

#[test]
fn sine_noise_stream_is_seekable_and_wraps() {
    let mut stream = SineNoiseStream::new(123);
    let mut expected_rng = Mt19937::new(123);
    let expected: Vec<f32> = (0..45).map(|_| expected_rng.uniform_f32()).collect();
    let head = stream.rows(0, 5);
    assert_close(&head, &expected, 0.0);
    let mut stream = SineNoiseStream::new(123);
    let first = stream.rows(0, 2);
    assert_close(&first, &expected[..18], 0.0);
    let tail = stream.rows(2, 3);
    assert_close(&tail, &expected[18..45], 0.0);
}

#[test]
fn stft_istft_roundtrip() {
    let n = 480usize;
    let x: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.1).sin() + 0.5 * ((i as f32) * 0.05).cos())
        .collect();
    let (re, im, frames) = stft(&x);
    assert_eq!(frames, n / 4 + 1);
    let restored = istft(&re, &im, frames);
    assert_eq!(restored.len(), n);
    for (i, (&a, &b)) in x.iter().zip(&restored).enumerate() {
        assert!((a - b).abs() < 1e-3, "sample {i}: {a} vs {b}");
    }
}

#[test]
fn conv1d_causal_padding_hand_case() {
    let conv = Conv1d::from_parts(1, 1, 2, vec![1.0, 2.0], vec![0.0]);
    let (out, len) = conv.forward(&[1.0, 2.0, 3.0, 4.0], 4, 1, 1, 1, 0);
    assert_eq!(len, 4);
    assert_close(&out, &[2.0, 5.0, 8.0, 11.0], 1e-6);
}

#[test]
fn conv1d_matches_naive_for_stride_dilation_padding() {
    let in_ch = 2;
    let out_ch = 3;
    let k = 3;
    let len = 9;
    let weight: Vec<f32> = (0..out_ch * in_ch * k)
        .map(|i| ((i as f32) * 0.37).sin())
        .collect();
    let bias: Vec<f32> = vec![0.1, -0.2, 0.3];
    let x: Vec<f32> = (0..in_ch * len)
        .map(|i| ((i as f32) * 0.21).cos())
        .collect();
    let cases = [
        (1usize, 1usize, 2usize, 0usize),
        (1, 2, 2, 0),
        (2, 1, 2, 1),
        (3, 1, 2, 0),
        (1, 3, 0, 4),
    ];
    for (stride, dilation, pad_left, pad_right) in cases {
        let conv = Conv1d::from_parts(out_ch, in_ch, k, weight.clone(), bias.clone());
        let (got, got_len) = conv.forward(&x, len, stride, dilation, pad_left, pad_right);
        let (want, want_len) = naive_conv(
            &x, in_ch, len, &weight, &bias, out_ch, k, stride, dilation, pad_left, pad_right,
        );
        assert_eq!(got_len, want_len);
        assert_close(&got, &want, 1e-4);
    }
}

#[test]
fn linear_bias_and_transpose() {
    let linear = Linear::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![0.5, -0.5]);
    let out = linear.forward(&[1.0, 1.0, 1.0, 2.0, 0.0, 1.0], 2);
    assert_close(&out, &[6.5, 14.5, 5.5, 13.5], 1e-6);
}

#[test]
fn snake_matches_reference_formula() {
    let mut x = vec![0.5f32, -0.3, 1.2];
    let alpha = [0.7f32, 1.2, 0.2];
    snake_in_place(&mut x, 3, 1, &alpha);
    assert_close(&x, &[0.6679699, -0.19658573, 1.4825127], 1e-5);
}

#[test]
fn activations_and_norm_basics() {
    assert!((silu(0.0)).abs() < 1e-7);
    assert!((mish(0.0)).abs() < 1e-7);
    assert!((gelu_tanh(0.0)).abs() < 1e-7);
    assert!((dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]) - 32.0).abs() < 1e-5);
    let mut row = vec![1.0f32, 2.0, 3.0];
    softmax_in_place(&mut row);
    let sum: f32 = row.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
    assert!(row[2] > row[1] && row[1] > row[0]);
    let mut norm = vec![3.0f32, 4.0, 5.0];
    layer_norm_in_place(&mut norm, 1, 3, None, None, 1e-5);
    let mean: f32 = norm.iter().sum();
    assert!(mean.abs() < 1e-5);
    let time = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let cm = to_channel_major(&time, 2, 3);
    assert_close(&cm, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 0.0);
    let tm = to_time_major(&cm, 3, 2);
    assert_close(&tm, &time, 0.0);
    let up = upsample_nearest(&[1.0f32, 2.0, 3.0, 4.0], 2, 2, 2);
    assert_close(&up, &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0], 0.0);
}

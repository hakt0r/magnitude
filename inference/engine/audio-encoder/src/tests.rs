use crate::attention::{attention_layer, EncoderCache, LayerKv};
use crate::conv::{frontend, Conv1d};
use crate::decode::{decode_f32, f16_to_f32};
use crate::encoder::add_positions;
use crate::layout::{conv_extra_remove, EncoderDims};
use crate::ops::{avg_pool_time, gelu_scalar, layer_norm, relu_in_place, Linear};
use crate::weights::{BlockWeights, NormWeights};
use magnitude_artifacts::gguf::Encoding;

fn identity_linear(width: usize) -> Linear {
    let mut weight = vec![0.0f32; width * width];
    for index in 0..width {
        weight[index * width + index] = 1.0;
    }
    Linear::new(width, width, weight, vec![0.0f32; width])
}

fn norm_weights(width: usize) -> NormWeights {
    NormWeights {
        weight: vec![1.0f32; width],
        bias: vec![0.0f32; width],
        epsilon: 1e-5,
    }
}

fn tiny_block(width: usize) -> BlockWeights {
    BlockWeights {
        attn_ln: norm_weights(width),
        mlp_ln: norm_weights(width),
        q: identity_linear(width),
        k: identity_linear(width),
        v: identity_linear(width),
        o: identity_linear(width),
        fc1: identity_linear(width),
        fc2: identity_linear(width),
    }
}

fn close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn gelu_matches_reference_values() {
    close(gelu_scalar(0.0) as f32, 0.0, 1e-7);
    close(gelu_scalar(1.0) as f32, 0.8413447, 1e-6);
    close(gelu_scalar(-1.0) as f32, -0.1586553, 1e-6);
    close(gelu_scalar(2.0) as f32, 1.9544997, 1e-5);
    close(gelu_scalar(-3.0) as f32, -0.0040497, 1e-5);
}

#[test]
fn relu_clamps_negatives() {
    let mut values = vec![-2.0f32, -0.0, 0.0, 3.5];
    relu_in_place(&mut values);
    assert_eq!(values, vec![0.0, 0.0, 0.0, 3.5]);
}

#[test]
fn layer_norm_centers_scales_and_applies_affine() {
    let input = vec![1.0f32, 2.0, 3.0, 5.0, 1.0, 2.0, 3.0, 5.0];
    let weight = vec![1.0f32, 1.0, 1.0, 1.0];
    let bias = vec![0.0f32; 4];
    let output = layer_norm(&input, 2, 4, &weight, &bias, 0.0);
    let mean = output[0..4].iter().map(|v| f64::from(*v)).sum::<f64>() / 4.0;
    let variance = output[0..4]
        .iter()
        .map(|v| (f64::from(*v) - mean).powi(2))
        .sum::<f64>()
        / 4.0;
    close(mean as f32, 0.0, 1e-6);
    close(variance as f32, 1.0, 1e-5);
    for index in 0..4 {
        close(output[index], output[4 + index], 1e-6);
    }
    let affine = layer_norm(&input, 2, 4, &[2.0f32; 4], &[1.0f32; 4], 1e-5);
    close(affine[0], output[0] * 2.0 + 1.0, 1e-4);
}

#[test]
fn layer_norm_uses_epsilon_for_constant_input() {
    let output = layer_norm(&[3.0f32; 4], 1, 4, &[1.0f32; 4], &[0.0f32; 4], 1e-5);
    assert!(output.iter().all(|value| value.abs() < 1e-6));
}

#[test]
fn linear_matches_manual_matrix_product() {
    let linear = Linear::new(
        2,
        3,
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![0.5f32, -0.5],
    );
    let output = linear.forward(&[1.0f32, 0.0, 2.0, 3.0, 1.0, -1.0], 2);
    close(output[0], 7.5, 1e-6);
    close(output[1], 15.5, 1e-6);
    close(output[2], 2.5, 1e-6);
    close(output[3], 10.5, 1e-6);
}

#[test]
fn conv1d_matches_direct_formula_with_stride_and_padding() {
    let conv = Conv1d {
        out_ch: 2,
        in_ch: 2,
        kernel: 3,
        padding: 1,
        stride: 2,
        weight: vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        bias: vec![0.5, -0.5],
    };
    let input = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0];
    let (output, len) = conv.forward(&input, 5);
    assert_eq!(len, 3);
    let direct = |out_ch: usize, t: usize| {
        let mut value = if out_ch == 0 { 0.5 } else { -0.5 };
        for in_ch in 0..2 {
            for tap in 0..3 {
                let index = t as isize * 2 + tap as isize - 1;
                if (0..5).contains(&index) {
                    let weight = conv.weight[(out_ch * 2 + in_ch) * 3 + tap];
                    value += weight * input[in_ch * 5 + index as usize];
                }
            }
        }
        value
    };
    for out_ch in 0..2 {
        for t in 0..3 {
            close(output[out_ch * len + t], direct(out_ch, t), 1e-6);
        }
    }
}

#[test]
fn frontend_applies_strip_rules_and_transposes_time_major() {
    let conv1 = Conv1d {
        out_ch: 1,
        in_ch: 1,
        kernel: 1,
        padding: 0,
        stride: 1,
        weight: vec![1.0],
        bias: vec![0.0],
    };
    let conv2 = Conv1d {
        out_ch: 1,
        in_ch: 1,
        kernel: 1,
        padding: 0,
        stride: 1,
        weight: vec![1.0],
        bias: vec![0.0],
    };
    let mel = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    let (same, same_len) = frontend(&conv1, &conv2, &mel, 1, 5, None).unwrap();
    assert_eq!(same_len, 5);
    assert!(same.iter().all(|value| *value > 0.0));
    let (first, first_len) = frontend(&conv1, &conv2, &mel, 1, 5, Some((0, 2))).unwrap();
    assert_eq!(first_len, 4);
    assert!(first.iter().all(|value| *value > 0.0));
    let (later, later_len) = frontend(&conv1, &conv2, &mel, 1, 5, Some((2, 2))).unwrap();
    assert_eq!(later_len, 3);
    assert!(later.iter().all(|value| *value > 0.0));
    let (short, short_len) = frontend(&conv1, &conv2, &mel[..2], 1, 2, Some((2, 2))).unwrap();
    assert_eq!(short_len, 1);
    assert!(short[0] > 0.0);
}

#[test]
fn conv_extra_remove_matches_reference_integer_rule() {
    assert_eq!(conv_extra_remove(0, 0), (0, 0));
    assert_eq!(conv_extra_remove(0, 2), (0, 1));
    assert_eq!(conv_extra_remove(2, 2), (1, 1));
    assert_eq!(conv_extra_remove(1, 1), (1, 1));
}

#[test]
fn avg_pool_averages_disjoint_windows() {
    let input: Vec<f32> = (1..=20).map(|value| value as f32).collect();
    let (pooled, rows) = avg_pool_time(&input, 10, 2, 5, 5);
    assert_eq!(rows, 2);
    assert_eq!(pooled.len(), 4);
    close(pooled[0], 5.0, 1e-6);
    close(pooled[1], 6.0, 1e-6);
    close(pooled[2], 15.0, 1e-6);
    close(pooled[3], 16.0, 1e-6);
    let (empty, empty_rows) = avg_pool_time(&input, 4, 2, 5, 5);
    assert_eq!(empty_rows, 0);
    assert!(empty.is_empty());
}

#[test]
fn positions_add_offset_rows_and_reject_overflow() {
    let conv = vec![1.0f32, 2.0, 3.0, 4.0];
    let positions = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    let output = add_positions(&conv, 2, 1, 2, &positions).unwrap();
    assert_eq!(output, vec![31.0, 42.0, 53.0, 64.0]);
    assert!(add_positions(&conv, 2, 2, 2, &positions).is_err());
    assert!(add_positions(&conv, 2, 0, 3, &positions).is_err());
}

#[test]
fn attention_softmax_and_output_match_manual_single_head() {
    let block = tiny_block(2);
    let input = vec![1.0f32, 0.0, 0.0, 1.0];
    let (output, kv) = attention_layer(&input, 2, &block, 1, 2, 1.0, None);
    let high = std::f32::consts::E / (std::f32::consts::E + 1.0);
    let low = 1.0 / (std::f32::consts::E + 1.0);
    close(output[0], high, 1e-5);
    close(output[1], low, 1e-5);
    close(output[2], low, 1e-5);
    close(output[3], high, 1e-5);
    assert_eq!(kv.len, 2);
    assert_eq!(kv.k.len(), 4);
}

#[test]
fn attention_cache_appends_past_keys_and_queries_past() {
    let block = tiny_block(2);
    let first = vec![1.0f32, 0.0];
    let (_, kv) = attention_layer(&first, 1, &block, 1, 2, 1.0, None);
    assert_eq!(kv.len, 1);
    let second = vec![0.0f32, 1.0];
    let (output, kv2) = attention_layer(&second, 1, &block, 1, 2, 1.0, Some(&kv));
    assert_eq!(kv2.len, 2);
    let high = std::f32::consts::E / (std::f32::consts::E + 1.0);
    let low = 1.0 / (std::f32::consts::E + 1.0);
    close(output[0], low, 1e-5);
    close(output[1], high, 1e-5);
}

#[test]
fn encoder_cache_tracks_length_and_clears() {
    let mut cache = EncoderCache::new(2);
    assert!(cache.is_empty());
    cache.set_layer(
        0,
        LayerKv {
            k: vec![1.0],
            v: vec![1.0],
            len: 1,
        },
    );
    cache.set_layer(
        1,
        LayerKv {
            k: vec![1.0],
            v: vec![1.0],
            len: 1,
        },
    );
    assert_eq!(cache.len(), 1);
    cache.clear();
    assert!(cache.is_empty());
}

#[test]
fn dims_pool_token_count_matches_whisper_reference() {
    let dims = EncoderDims {
        n_mel: 80,
        hidden: 1024,
        output_hidden: 2048,
        heads: 16,
        head_dim: 64,
        ffn: 4096,
        layers: 24,
        position_rows: 1500,
        pool_kernel: 5,
        pool_stride: 5,
    };
    assert_eq!(dims.tokens_for_frames(50), 10);
    assert_eq!(dims.tokens_for_frames(49), 9);
    assert_eq!(dims.tokens_for_frames(4), 0);
}

#[test]
fn f16_decode_matches_known_values() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xbc00), -1.0);
    assert_eq!(f16_to_f32(0x4000), 2.0);
    close(f16_to_f32(0x0001), 5.9604645e-8, 1e-12);
    close(f16_to_f32(0x3555), 0.33325195, 1e-6);
    assert!(f16_to_f32(0x7c00).is_infinite());
}

#[test]
fn decode_f32_handles_f32_and_f16_bytes() {
    let f32_bytes: Vec<u8> = [1.5f32, -2.25]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let decoded = decode_f32(&f32_bytes, Encoding::F32, "test").unwrap();
    assert_eq!(decoded, vec![1.5, -2.25]);
    let f16_bytes = [0x3c00u16.to_le_bytes(), 0xbc00u16.to_le_bytes()].concat();
    let decoded = decode_f32(&f16_bytes, Encoding::F16, "test").unwrap();
    assert_eq!(decoded, vec![1.0, -1.0]);
    assert!(decode_f32(&[0, 1, 2], Encoding::F16, "test").is_err());
    assert!(decode_f32(&[0, 1, 2], Encoding::I8, "test").is_err());
}

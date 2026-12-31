//! HiFT decoder kernel preparation.

use super::{DECODE_SAMPLES, POST_FRAMES};
use crate::token2wav::graph::{prepare, unary_kernel, UnaryKernel};
use magnitude_kernels::{
    t2w_axpy, t2w_conv, t2w_post_istft, t2w_reflection_prefix, t2w_snake, t2w_stft,
    t2w_upsample_nearest,
};
use seismic::{Device, NativeKernel};
use std::collections::HashMap;

pub(super) type ConvKey = (u64, u64, u64, u64, u64, u64);

pub(super) struct DecodeKernels {
    pub(super) convs: HashMap<ConvKey, NativeKernel<t2w_conv::Entry>>,
    pub(super) snakes: HashMap<(u64, u64), NativeKernel<t2w_snake::Entry>>,
    pub(super) unaries: HashMap<(u64, u64), UnaryKernel>,
    pub(super) axpys: HashMap<(u64, u64), NativeKernel<t2w_axpy::Entry>>,
    pub(super) upsamples: HashMap<(u64, u64, u64), NativeKernel<t2w_upsample_nearest::Entry>>,
    pub(super) reflection: NativeKernel<t2w_reflection_prefix::Entry>,
    pub(super) stft: NativeKernel<t2w_stft::Entry>,
    pub(super) post: NativeKernel<t2w_post_istft::Entry>,
}

fn conv_static(
    t: u64,
    c: u64,
    o: u64,
    k: u64,
    pl: u64,
    pr: u64,
    m: u64,
) -> [(&'static str, u64); 7] {
    [
        ("T", t),
        ("C", c),
        ("O", o),
        ("K", k),
        ("PL", pl),
        ("PR", pr),
        ("M", m),
    ]
}

pub(super) fn prepare_decode(device: &Device) -> Result<DecodeKernels, String> {
    let mut convs = HashMap::new();
    let mut snakes = HashMap::new();
    let mut unaries = HashMap::new();
    let mut axpys = HashMap::new();
    let mut upsamples = HashMap::new();
    for &(len, channels) in &[(52u64, 512u64), (416, 256), (2080, 128), (6241, 64)] {
        unaries.insert((len, channels), unary_kernel(device, len, channels)?);
    }
    for &(len, channels) in &[(416u64, 256u64), (2080, 128), (6241, 64)] {
        snakes.insert(
            (len, channels),
            prepare(
                device,
                t2w_snake::native_entry(),
                &[("T", len), ("C", channels)],
            )?,
        );
        axpys.insert(
            (len, channels),
            prepare(
                device,
                t2w_axpy::native_entry(),
                &[("M", len), ("N", channels)],
            )?,
        );
    }
    for &(t, c, m) in &[(52u64, 512u64, 416u64), (416, 256, 2080), (2080, 128, 6240)] {
        upsamples.insert(
            (t, c, m),
            prepare(
                device,
                t2w_upsample_nearest::native_entry(),
                &[("T", t), ("C", c), ("M", m)],
            )?,
        );
    }
    let mut add_conv = |t: u64, c: u64, o: u64, k: u64, pl: u64, m: u64| -> Result<(), String> {
        let key = (t, c, o, k, pl, m);
        if !convs.contains_key(&key) {
            let kernel = prepare(
                device,
                t2w_conv::native_entry(),
                &conv_static(t, c, o, k, pl, 0, m),
            )?;
            convs.insert(key, kernel);
        }
        Ok(())
    };
    add_conv(52, 80, 512, 5, 0, 52)?;
    add_conv(416, 512, 256, 16, 15, 416)?;
    add_conv(6241, 18, 256, 30, 14, 416)?;
    add_conv(2080, 256, 128, 11, 10, 2080)?;
    add_conv(6241, 18, 128, 6, 2, 2080)?;
    add_conv(6240, 128, 64, 7, 6, 6240)?;
    add_conv(6241, 18, 64, 1, 0, 6241)?;
    add_conv(6241, 64, 18, 7, 6, 6241)?;
    for &(len, channels, taps) in &[
        (416u64, 256u64, [3u64, 7, 11]),
        (2080, 128, [3, 7, 11]),
        (6241, 64, [3, 7, 11]),
    ] {
        for k in taps {
            for dilation in [1u64, 3, 5] {
                add_conv(len, channels, channels, k, (k - 1) * dilation, len)?;
            }
        }
    }
    for &(len, channels, k) in &[(416u64, 256u64, 7u64), (2080, 128, 7), (6241, 64, 11)] {
        for dilation in [1u64, 3, 5] {
            add_conv(len, channels, channels, k, (k - 1) * dilation, len)?;
        }
    }
    Ok(DecodeKernels {
        convs,
        snakes,
        unaries,
        axpys,
        upsamples,
        reflection: prepare(
            device,
            t2w_reflection_prefix::native_entry(),
            &[("T", 6240), ("C", 64)],
        )?,
        stft: prepare(device, t2w_stft::native_entry(), &[("S", DECODE_SAMPLES)])?,
        post: prepare(
            device,
            t2w_post_istft::native_entry(),
            &[("F", POST_FRAMES)],
        )?,
    })
}

//! The causal HiFT decoder graph.

use super::decode_kernels::{prepare_decode, ConvKey, DecodeKernels};
use super::{DECODE_FEATURES, DECODE_SAMPLES, MEL_CHANNELS, STFT_FRAMES};
use crate::token2wav::graph::{
    cached_weight, f32_bytes, f32_values, i32_bytes, input_port, seal_and_bind, unary_call,
    zero_port, GraphRunner, Ports,
};
use crate::token2wav::weights::WeightBank;
use magnitude_kernels::{
    t2w_axpy, t2w_conv, t2w_post_istft, t2w_reflection_prefix, t2w_snake, t2w_stft,
    t2w_upsample_nearest,
};
use seismic::{
    BoundNativeGraphPlan, Charges, Device, Element, NativeGraph, Tensor, WorkflowTensor,
};
use std::collections::HashMap;

struct DecodeBuild<'a> {
    graph: NativeGraph,
    ports: Ports,
    bank: &'a WeightBank,
    weights: HashMap<String, usize>,
    kernels: &'a DecodeKernels,
    charges: &'a Charges,
}

impl DecodeBuild<'_> {
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        x: &WorkflowTensor,
        weight: &str,
        bias: &str,
        key: ConvKey,
        dilation: i32,
        stride: i32,
    ) -> Result<WorkflowTensor, String> {
        let (_, c, _o, _k, pl, m) = key;
        let kernel = self
            .kernels
            .convs
            .get(&key)
            .ok_or_else(|| format!("missing token2wav decode convolution {key:?}"))?;
        let weight_index = cached_weight(
            &mut self.graph,
            &mut self.ports,
            self.bank,
            &mut self.weights,
            weight,
        )?;
        let bias_index = cached_weight(
            &mut self.graph,
            &mut self.ports,
            self.bank,
            &mut self.weights,
            bias,
        )?;
        let left = zero_port(&mut self.graph, &mut self.ports, self.charges, &[pl, c])?;
        let right = zero_port(&mut self.graph, &mut self.ports, self.charges, &[0, c])?;
        let span = zero_port(&mut self.graph, &mut self.ports, self.charges, &[m])?;
        let weight_ref = self.ports[weight_index].0.tensor();
        let bias_ref = self.ports[bias_index].0.tensor();
        let left_ref = self.ports[left].0.tensor();
        let right_ref = self.ports[right].0.tensor();
        let span_ref = self.ports[span].0.tensor();
        self.graph
            .enqueue::<t2w_conv::Entry>(
                kernel,
                t2w_conv::WorkflowArgs {
                    x: x.into(),
                    weight: weight_ref.into(),
                    bias: bias_ref.into(),
                    left: left_ref.into(),
                    right: right_ref.into(),
                    span: span_ref.into(),
                    dilation: dilation.into(),
                    stride: stride.into(),
                },
            )
            .map(|results| results.value)
            .map_err(|error| error.to_string())
    }

    fn unary(
        &mut self,
        x: &WorkflowTensor,
        len: u64,
        width: u64,
        code: i32,
        alpha: f32,
    ) -> Result<WorkflowTensor, String> {
        let kernel = self
            .kernels
            .unaries
            .get(&(len, width))
            .ok_or_else(|| format!("missing token2wav unary {len}x{width}"))?;
        unary_call(&mut self.graph, &kernel.kernel, x.into(), code, alpha)
    }

    fn snake(
        &mut self,
        x: &WorkflowTensor,
        alpha: &str,
        len: u64,
        channels: u64,
    ) -> Result<WorkflowTensor, String> {
        let kernel = self
            .kernels
            .snakes
            .get(&(len, channels))
            .ok_or_else(|| format!("missing token2wav snake {len}x{channels}"))?;
        let alpha_index = cached_weight(
            &mut self.graph,
            &mut self.ports,
            self.bank,
            &mut self.weights,
            alpha,
        )?;
        let alpha_ref = self.ports[alpha_index].0.tensor();
        self.graph
            .enqueue::<t2w_snake::Entry>(
                kernel,
                t2w_snake::WorkflowArgs {
                    x: x.into(),
                    alpha: alpha_ref.into(),
                },
            )
            .map(|results| results.value)
            .map_err(|error| error.to_string())
    }

    fn axpy(
        &mut self,
        x: &WorkflowTensor,
        y: &WorkflowTensor,
        alpha: f32,
        beta: f32,
        len: u64,
        width: u64,
    ) -> Result<WorkflowTensor, String> {
        let kernel = self
            .kernels
            .axpys
            .get(&(len, width))
            .ok_or_else(|| format!("missing token2wav axpy {len}x{width}"))?;
        self.graph
            .enqueue::<t2w_axpy::Entry>(
                kernel,
                t2w_axpy::WorkflowArgs {
                    x: x.into(),
                    y: y.into(),
                    alpha: alpha.into(),
                    beta: beta.into(),
                },
            )
            .map(|results| results.value)
            .map_err(|error| error.to_string())
    }

    fn upsample(
        &mut self,
        x: &WorkflowTensor,
        t: u64,
        c: u64,
        m: u64,
        factor: i32,
    ) -> Result<WorkflowTensor, String> {
        let kernel = self
            .kernels
            .upsamples
            .get(&(t, c, m))
            .ok_or_else(|| format!("missing token2wav upsample {t}x{c}->{m}"))?;
        let span = zero_port(&mut self.graph, &mut self.ports, self.charges, &[m])?;
        let span_ref = self.ports[span].0.tensor();
        self.graph
            .enqueue::<t2w_upsample_nearest::Entry>(
                kernel,
                t2w_upsample_nearest::WorkflowArgs {
                    x: x.into(),
                    span: span_ref.into(),
                    factor: factor.into(),
                },
            )
            .map(|results| results.value)
            .map_err(|error| error.to_string())
    }

    fn resblock(
        &mut self,
        prefix: &str,
        x: &WorkflowTensor,
        len: u64,
        channels: u64,
        taps: u64,
    ) -> Result<WorkflowTensor, String> {
        let mut out = x.clone();
        for (sub, dilation) in [1i32, 3, 5].into_iter().enumerate() {
            let activated = self.snake(
                &out,
                &format!("{prefix}.activations1.{sub}.alpha"),
                len,
                channels,
            )?;
            let conv1 = self.conv(
                &activated,
                &format!("{prefix}.convs1.{sub}.weight"),
                &format!("{prefix}.convs1.{sub}.bias"),
                (
                    len,
                    channels,
                    channels,
                    taps,
                    (taps - 1) * dilation as u64,
                    len,
                ),
                dilation,
                1,
            )?;
            let activated2 = self.snake(
                &conv1,
                &format!("{prefix}.activations2.{sub}.alpha"),
                len,
                channels,
            )?;
            let conv2 = self.conv(
                &activated2,
                &format!("{prefix}.convs2.{sub}.weight"),
                &format!("{prefix}.convs2.{sub}.bias"),
                (len, channels, channels, taps, taps - 1, len),
                1,
                1,
            )?;
            out = self.axpy(&conv2, &out, 1.0, 1.0, len, channels)?;
        }
        Ok(out)
    }
}

pub(crate) struct DecodeGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    features: Tensor,
    source: Tensor,
    geometry: Tensor,
    out: WorkflowTensor,
}

impl DecodeGraph {
    pub(crate) fn build(
        device: &Device,
        bank: &WeightBank,
        charges: &Charges,
    ) -> Result<Self, String> {
        let kernels = prepare_decode(device)?;
        let mut graph = device.native_graph();
        let mut ports: Ports = Vec::new();
        let (features_index, features) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[DECODE_FEATURES, MEL_CHANNELS],
        )?;
        let (source_index, source) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[DECODE_SAMPLES],
        )?;
        let (geometry_index, geometry) =
            input_port(&mut graph, &mut ports, charges, Element::i32(), &[16])?;
        let features_state = ports[features_index].0.tensor().clone();
        let source_state = ports[source_index].0.tensor().clone();
        let geometry_state = ports[geometry_index].0.tensor().clone();
        let mut build = DecodeBuild {
            graph,
            ports,
            bank,
            weights: HashMap::new(),
            kernels: &kernels,
            charges,
        };

        let mut x = build.conv(
            &features_state,
            "conv_pre.weight",
            "conv_pre.bias",
            (DECODE_FEATURES, MEL_CHANNELS, 512, 5, 0, DECODE_FEATURES),
            1,
            1,
        )?;
        let stft = build
            .graph
            .enqueue::<t2w_stft::Entry>(
                &kernels.stft,
                t2w_stft::WorkflowArgs {
                    x: (&source_state).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let stages = [(416u64, 512u64, 256u64), (2080, 256, 128), (6240, 128, 64)];
        let stft_sizes = [
            (416u64, 30u64, 14u64, 15i32, 256u64),
            (2080, 6, 2, 3, 128),
            (6241, 1, 0, 1, 64),
        ];
        let rates = [8i32, 5, 3];
        for stage in 0..3usize {
            let prev_len = if stage == 0 {
                DECODE_FEATURES
            } else {
                stages[stage - 1].0
            };
            let prev_channels = if stage == 0 { 512 } else { stages[stage - 1].2 };
            let up_len = stages[stage].0;
            let channels = stages[stage].2;
            let relu = build.unary(&x, prev_len, prev_channels, 1, 0.1)?;
            let up = build.upsample(&relu, prev_len, prev_channels, up_len, rates[stage])?;
            let up_name = format!("ups.{stage}");
            let upsample_k = match stage {
                0 => 16u64,
                1 => 11,
                _ => 7,
            };
            let mut conv_out = build.conv(
                &up,
                &format!("{up_name}.weight"),
                &format!("{up_name}.bias"),
                (
                    up_len,
                    prev_channels,
                    channels,
                    upsample_k,
                    upsample_k - 1,
                    up_len,
                ),
                1,
                1,
            )?;
            if stage == 2 {
                conv_out = build
                    .graph
                    .enqueue::<t2w_reflection_prefix::Entry>(
                        &kernels.reflection,
                        t2w_reflection_prefix::WorkflowArgs {
                            x: (&conv_out).into(),
                        },
                    )
                    .map_err(|error| error.to_string())?
                    .value;
            }
            let (down_len, down_k, down_pad, down_stride, _) = stft_sizes[stage];
            let (fusion_len, fusion_channels) = if stage == 2 {
                (6241u64, channels)
            } else {
                (up_len, channels)
            };
            let source_down = build.conv(
                &stft,
                &format!("source_downs.{stage}.weight"),
                &format!("source_downs.{stage}.bias"),
                (STFT_FRAMES, 18, channels, down_k, down_pad, down_len),
                1,
                down_stride,
            )?;
            let source_taps = match stage {
                0 => 7u64,
                1 => 7,
                _ => 11,
            };
            let source_rb = build.resblock(
                &format!("source_resblocks.{stage}"),
                &source_down,
                fusion_len,
                channels,
                source_taps,
            )?;
            let fused = build.axpy(&source_rb, &conv_out, 1.0, 1.0, fusion_len, fusion_channels)?;
            let mut sum: Option<WorkflowTensor> = None;
            for sub in 0..3usize {
                let taps = [3u64, 7, 11][sub];
                let rb = build.resblock(
                    &format!("resblocks.{}", stage * 3 + sub),
                    &fused,
                    fusion_len,
                    channels,
                    taps,
                )?;
                sum = Some(match sum {
                    None => rb,
                    Some(previous) => build.axpy(&rb, &previous, 1.0, 1.0, fusion_len, channels)?,
                });
            }
            let total = sum.ok_or_else(|| "the decode has no residual blocks".to_owned())?;
            let inv_three = 1.0f32 / 3.0;
            x = build.axpy(&total, &total, inv_three, 0.0, fusion_len, channels)?;
        }
        let activated = build.unary(&x, 6241, 64, 1, 0.01)?;
        let post = build.conv(
            &activated,
            "conv_post.weight",
            "conv_post.bias",
            (6241, 64, 18, 7, 6, 6241),
            1,
            1,
        )?;
        let _ = geometry_index;
        let out = build
            .graph
            .enqueue::<t2w_post_istft::Entry>(
                &kernels.post,
                t2w_post_istft::WorkflowArgs {
                    post: (&post).into(),
                    geometry: (&geometry_state).into(),
                    valid_slot: (13i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        build
            .graph
            .export(&out)
            .map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(build.graph, &build.ports, charges)?;
        Ok(Self {
            bound,
            runner,
            features,
            source,
            geometry,
            out,
        })
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        features: &[f32],
        source: &[f32],
        geometry: &[i32; 16],
    ) -> Result<Vec<f32>, String> {
        self.features
            .write_from_host(&f32_bytes(features))
            .map_err(|error| error.to_string())?;
        self.source
            .write_from_host(&f32_bytes(source))
            .map_err(|error| error.to_string())?;
        self.geometry
            .write_from_host(&i32_bytes(geometry))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.out)?;
        f32_values(&bytes)
    }
}

// ---------------------------------------------------------------------------
// Streaming HiFT state (`bounded_vocoder.py::BoundedVocoder`).

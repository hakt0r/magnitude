//! Flow-matching graphs: the 5-step CFG DiT estimator, the Euler update and
//! the speaker projection. The DiT estimator graph is one branch of one step
//! (`cosyvoice2/flow/decoder_dit.py::DiTBlock.forward_chunk`); the session
//! runs it for both branches of every step.

use std::collections::HashMap;

use super::graph::{
    cached_weight, f32_bytes, f32_values, i32_bytes, input_port, linear_call, linear_kernel,
    norm_call, norm_kernel, port_tensor, prepare, seal_and_bind, unary_call, unary_kernel,
    zero_port, GraphRunner, LinearKernel, NormKernel, Ports, UnaryKernel,
};
use super::state::{Caches, PromptTensors};
use super::weights::WeightBank;
use magnitude_kernels::{
    t2w_cache_write, t2w_conv_cached, t2w_dit_attention, t2w_dit_pack, t2w_gated_add, t2w_modulate,
    t2w_time_embed,
};
use seismic::{Charges, Device, NativeGraph, NativeKernel, WorkflowTensor, WorkflowTensorRef};

pub(crate) const FLOW_FRAMES: u64 = 54;
pub(crate) const MEL_DIM: u64 = 80;
const HIDDEN: u64 = 512;
const HEADS: u64 = 8;
const HEAD_DIM: u64 = 64;
const DEPTH: u64 = 16;
const STEPS: u64 = 5;
const RING_CAP: u64 = 384;
const SLOTS: u64 = STEPS * DEPTH * HEADS;
pub(crate) const CFG_RATE: f32 = 0.7;

struct Kernels {
    lin_256_512: LinearKernel,
    lin_512_512: LinearKernel,
    lin_512_320: LinearKernel,
    lin_2048_512: LinearKernel,
    lin_512_2048: LinearKernel,
    lin_80_512: LinearKernel,
    norm54_noaffine: NormKernel,
    norm54_affine: NormKernel,
    norm432_affine: NormKernel,
    unary_1_512: UnaryKernel,
    unary_54_512: UnaryKernel,
    pack: NativeKernel<t2w_dit_pack::Entry>,
    attention: NativeKernel<t2w_dit_attention::Entry>,
    conv_cached: NativeKernel<t2w_conv_cached::Entry>,
    cache_write: NativeKernel<t2w_cache_write::Entry>,
    modulate: NativeKernel<t2w_modulate::Entry>,
    gated_add: NativeKernel<t2w_gated_add::Entry>,
    time_embed: NativeKernel<t2w_time_embed::Entry>,
}

fn prepare_flow(device: &Device) -> Result<Kernels, String> {
    Ok(Kernels {
        lin_256_512: linear_kernel(device, 512, 256, true)?,
        lin_512_512: linear_kernel(device, 512, 512, true)?,
        lin_512_320: linear_kernel(device, 512, 320, true)?,
        lin_2048_512: linear_kernel(device, 2048, 512, true)?,
        lin_512_2048: linear_kernel(device, 512, 2048, true)?,
        lin_80_512: linear_kernel(device, 80, 512, true)?,
        norm54_noaffine: norm_kernel(device, FLOW_FRAMES, HIDDEN, false)?,
        norm54_affine: norm_kernel(device, FLOW_FRAMES, HIDDEN, true)?,
        norm432_affine: norm_kernel(device, FLOW_FRAMES * HEADS, HEAD_DIM, true)?,
        unary_1_512: unary_kernel(device, 1, HIDDEN)?,
        unary_54_512: unary_kernel(device, FLOW_FRAMES, HIDDEN)?,
        pack: prepare(
            device,
            t2w_dit_pack::native_entry(),
            &[("T", FLOW_FRAMES), ("C", MEL_DIM)],
        )?,
        attention: prepare(
            device,
            t2w_dit_attention::native_entry(),
            &[
                ("T", FLOW_FRAMES),
                ("H", HEADS),
                ("D", HEAD_DIM),
                ("B2", 2),
                ("SLOTS", SLOTS),
                ("TP", 302),
                ("CAP", RING_CAP),
            ],
        )?,
        conv_cached: prepare(
            device,
            t2w_conv_cached::native_entry(),
            &[
                ("T", FLOW_FRAMES),
                ("C", HIDDEN),
                ("O", HIDDEN),
                ("K", 3),
                ("P", 2),
                ("NB", 2),
                ("NS", STEPS),
                ("NL", DEPTH),
            ],
        )?,
        cache_write: prepare(
            device,
            t2w_cache_write::native_entry(),
            &[
                ("T", FLOW_FRAMES),
                ("C", HIDDEN),
                ("P", 2),
                ("NB", 2),
                ("NS", STEPS),
                ("NL", DEPTH),
            ],
        )?,
        modulate: prepare(
            device,
            t2w_modulate::native_entry(),
            &[("T", FLOW_FRAMES), ("C", HIDDEN)],
        )?,
        gated_add: prepare(
            device,
            t2w_gated_add::native_entry(),
            &[("T", FLOW_FRAMES), ("C", HIDDEN)],
        )?,
        time_embed: prepare(device, t2w_time_embed::native_entry(), &[])?,
    })
}

struct BuildState<'a> {
    graph: NativeGraph,
    ports: Ports,
    bank: &'a WeightBank,
    weights: HashMap<String, usize>,
    geometry: WorkflowTensor,
    charges: &'a Charges,
}

impl BuildState<'_> {
    fn linear(
        &mut self,
        kernel: &LinearKernel,
        x: WorkflowTensorRef<'_>,
        weight: &str,
        bias: &str,
        rows: u64,
        outputs: u64,
        activation: i32,
    ) -> Result<WorkflowTensor, String> {
        linear_call(
            &mut self.graph,
            &mut self.ports,
            self.bank,
            &mut self.weights,
            &kernel.kernel,
            x,
            weight,
            Some(bias),
            rows,
            outputs,
            activation,
            self.charges,
        )
    }

    fn ada(
        &mut self,
        kernel: &LinearKernel,
        prefix: &str,
        part: usize,
        c_silu: &WorkflowTensor,
    ) -> Result<WorkflowTensor, String> {
        let weight = format!("{prefix}.adaLN_modulation.1.weight.{part}");
        let bias = format!("{prefix}.adaLN_modulation.1.bias.{part}");
        self.linear(kernel, c_silu.into(), &weight, &bias, 1, 512, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_modulate(
        &mut self,
        norm: &NormKernel,
        modulate: &NativeKernel<t2w_modulate::Entry>,
        x: &WorkflowTensor,
        shift: &WorkflowTensor,
        scale: &WorkflowTensor,
        affine: Option<(&str, &str)>,
        epsilon: f32,
    ) -> Result<WorkflowTensor, String> {
        let view = x.reshape(&[FLOW_FRAMES, 1, HIDDEN]);
        let (weight, bias) = match affine {
            Some((w, b)) => (Some(w), Some(b)),
            None => (None, None),
        };
        let normalized = norm_call(
            &mut self.graph,
            &mut self.ports,
            self.bank,
            &mut self.weights,
            norm,
            (&view).into(),
            weight,
            bias,
            FLOW_FRAMES,
            epsilon,
            self.charges,
        )?;
        let shift_view = shift.reshape(&[HIDDEN]);
        let scale_view = scale.reshape(&[HIDDEN]);
        self.graph
            .enqueue::<t2w_modulate::Entry>(
                modulate,
                t2w_modulate::WorkflowArgs {
                    x: (&normalized).into(),
                    shift: (&shift_view).into(),
                    scale: (&scale_view).into(),
                },
            )
            .map(|results| results.value)
            .map_err(|error| error.to_string())
    }

    fn gated(
        &mut self,
        kernel: &NativeKernel<t2w_gated_add::Entry>,
        base: &WorkflowTensor,
        delta: &WorkflowTensor,
        gate: &WorkflowTensor,
    ) -> Result<WorkflowTensor, String> {
        let gate_view = gate.reshape(&[HIDDEN]);
        self.graph
            .enqueue::<t2w_gated_add::Entry>(
                kernel,
                t2w_gated_add::WorkflowArgs {
                    base: base.into(),
                    delta: delta.into(),
                    gate: (&gate_view).into(),
                },
            )
            .map(|results| results.value)
            .map_err(|error| error.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_cached(
        &mut self,
        kernel: &NativeKernel<t2w_conv_cached::Entry>,
        x: &WorkflowTensor,
        weight: &str,
        bias: &str,
        cache_index: usize,
        layer: usize,
    ) -> Result<WorkflowTensor, String> {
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
        let cache = port_tensor(&self.ports, cache_index);
        let weight_ref = self.ports[weight_index].0.tensor();
        let bias_ref = self.ports[bias_index].0.tensor();
        self.graph
            .enqueue::<t2w_conv_cached::Entry>(
                kernel,
                t2w_conv_cached::WorkflowArgs {
                    x: x.into(),
                    weight: weight_ref.into(),
                    bias: bias_ref.into(),
                    cache,
                    geometry: (&self.geometry).into(),
                    layer: (layer as i32).into(),
                    dilation: (1i32).into(),
                },
            )
            .map(|results| results.value)
            .map_err(|error| error.to_string())
    }

    fn cache_write(
        &mut self,
        kernel: &NativeKernel<t2w_cache_write::Entry>,
        x: &WorkflowTensor,
        cache_index: usize,
        layer: usize,
    ) -> Result<(), String> {
        let mut handle = self.ports[cache_index].0.tensor().clone();
        self.graph
            .enqueue::<t2w_cache_write::Entry>(
                kernel,
                t2w_cache_write::WorkflowArgs {
                    x: x.into(),
                    cache: (&mut handle).into(),
                    geometry: (&self.geometry).into(),
                    valid_slot: (10i32).into(),
                    layer: (layer as i32).into(),
                },
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }
}

mod euler;
mod graph;

pub(crate) use euler::{EulerGraph, SpeakerGraph};
pub(crate) use graph::FlowGraph;

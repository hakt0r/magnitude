//! The CFG Euler update and speaker projection graphs.

use super::{CFG_RATE, FLOW_FRAMES, MEL_DIM};
use crate::token2wav::graph::{
    f32_bytes, f32_values, input_port, linear_call, linear_kernel, port_tensor, prepare,
    seal_and_bind, GraphRunner, Ports,
};
use crate::token2wav::weights::WeightBank;
use magnitude_kernels::{t2w_euler_update, t2w_l2_normalize};
use seismic::{BoundNativeGraphPlan, Charges, Device, Element, Tensor, WorkflowTensor};
use std::collections::HashMap;

pub(crate) struct EulerGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    x: Tensor,
    first: Tensor,
    second: Tensor,
    state: Tensor,
    out: WorkflowTensor,
}

impl EulerGraph {
    pub(crate) fn build(device: &Device, charges: &Charges) -> Result<Self, String> {
        let kernel = prepare(
            device,
            t2w_euler_update::native_entry(),
            &[("T", FLOW_FRAMES), ("C", MEL_DIM)],
        )?;
        let mut graph = device.native_graph();
        let mut ports: Ports = Vec::new();
        let (x_index, x) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[FLOW_FRAMES, MEL_DIM],
        )?;
        let (first_index, first) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[FLOW_FRAMES, MEL_DIM],
        )?;
        let (second_index, second) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[FLOW_FRAMES, MEL_DIM],
        )?;
        let (state_index, state) =
            input_port(&mut graph, &mut ports, charges, Element::f32(), &[2])?;
        let out = graph
            .enqueue::<t2w_euler_update::Entry>(
                &kernel,
                t2w_euler_update::WorkflowArgs {
                    x: port_tensor(&ports, x_index),
                    first: port_tensor(&ports, first_index),
                    second: port_tensor(&ports, second_index),
                    state: port_tensor(&ports, state_index),
                    cfg: (CFG_RATE).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        graph.export(&out).map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
        Ok(Self {
            bound,
            runner,
            x,
            first,
            second,
            state,
            out,
        })
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        x: &[f32],
        first: &[f32],
        second: &[f32],
        state: [f32; 2],
    ) -> Result<Vec<f32>, String> {
        self.x
            .write_from_host(&f32_bytes(x))
            .map_err(|error| error.to_string())?;
        self.first
            .write_from_host(&f32_bytes(first))
            .map_err(|error| error.to_string())?;
        self.second
            .write_from_host(&f32_bytes(second))
            .map_err(|error| error.to_string())?;
        self.state
            .write_from_host(&f32_bytes(&state))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.out)?;
        f32_values(&bytes)
    }
}

pub(crate) struct SpeakerGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    spk: Tensor,
    out: WorkflowTensor,
}

impl SpeakerGraph {
    pub(crate) fn build(
        device: &Device,
        bank: &WeightBank,
        charges: &Charges,
    ) -> Result<Self, String> {
        let normalize = prepare(
            device,
            t2w_l2_normalize::native_entry(),
            &[("M", 1), ("D", 192)],
        )?;
        let affine = linear_kernel(device, 80, 192, true)?;
        let mut graph = device.native_graph();
        let mut ports: Ports = Vec::new();
        let (spk_index, spk) =
            input_port(&mut graph, &mut ports, charges, Element::f32(), &[1, 192])?;
        let normalized = graph
            .enqueue::<t2w_l2_normalize::Entry>(
                &normalize,
                t2w_l2_normalize::WorkflowArgs {
                    x: port_tensor(&ports, spk_index),
                    epsilon: (1e-12f32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let mut weights = HashMap::new();
        let out = linear_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &affine.kernel,
            (&normalized).into(),
            "spk_embed_affine_layer.weight",
            Some("spk_embed_affine_layer.bias"),
            1,
            80,
            0,
            charges,
        )?;
        graph.export(&out).map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
        Ok(Self {
            bound,
            runner,
            spk,
            out,
        })
    }

    pub(crate) fn run(&mut self, charges: &Charges, spk: &[f32]) -> Result<Vec<f32>, String> {
        self.spk
            .write_from_host(&f32_bytes(spk))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.out)?;
        f32_values(&bytes)
    }
}

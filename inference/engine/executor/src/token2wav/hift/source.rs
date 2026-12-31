//! The NSF source graph.

use super::{HIFT_BLOCK_FRAMES, SOURCE_SAMPLES};
use crate::token2wav::graph::{
    cached_weight, f32_bytes, f32_values, input_port, prepare, seal_and_bind, GraphRunner, Ports,
};
use crate::token2wav::weights::WeightBank;
use magnitude_kernels::{t2w_phase, t2w_source_mix};
use seismic::{BoundNativeGraphPlan, Charges, Device, Element, Tensor, WorkflowTensor};
use std::collections::HashMap;

pub(crate) struct SourceGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    f0: Tensor,
    phase: Tensor,
    noise: Tensor,
    samples: WorkflowTensor,
    next_phase: WorkflowTensor,
}

impl SourceGraph {
    pub(crate) fn build(
        device: &Device,
        bank: &WeightBank,
        charges: &Charges,
    ) -> Result<Self, String> {
        let phase_k = prepare(
            device,
            t2w_phase::native_entry(),
            &[("T", HIFT_BLOCK_FRAMES as u64)],
        )?;
        let mix_k = prepare(
            device,
            t2w_source_mix::native_entry(),
            &[("T", HIFT_BLOCK_FRAMES as u64), ("M", SOURCE_SAMPLES)],
        )?;
        let mut graph = device.native_graph();
        let mut ports: Ports = Vec::new();
        let mut weights: HashMap<String, usize> = HashMap::new();
        let (f0_index, f0) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[HIFT_BLOCK_FRAMES as u64],
        )?;
        let (phase_index, phase) =
            input_port(&mut graph, &mut ports, charges, Element::f32(), &[9, 2])?;
        let (noise_index, noise) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[SOURCE_SAMPLES, 9],
        )?;
        let f0_state = ports[f0_index].0.tensor().clone();
        let phase_state = ports[phase_index].0.tensor().clone();
        let noise_state = ports[noise_index].0.tensor().clone();
        let weight = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "m_source.l_linear.weight",
        )?;
        let bias = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "m_source.l_linear.bias",
        )?;
        let oscillator = graph
            .enqueue::<t2w_phase::Entry>(
                &phase_k,
                t2w_phase::WorkflowArgs {
                    f0: (&f0_state).into(),
                    phase: (&phase_state).into(),
                },
            )
            .map_err(|error| error.to_string())?;
        let sine = oscillator.r0;
        let next_phase = oscillator.r1;
        let weight_ref = ports[weight].0.tensor();
        let bias_ref = ports[bias].0.tensor();
        let samples = graph
            .enqueue::<t2w_source_mix::Entry>(
                &mix_k,
                t2w_source_mix::WorkflowArgs {
                    f0: (&f0_state).into(),
                    sine: (&sine).into(),
                    noise: (&noise_state).into(),
                    weight: weight_ref.into(),
                    bias: bias_ref.into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        graph.export(&samples).map_err(|error| error.to_string())?;
        graph
            .export(&next_phase)
            .map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
        Ok(Self {
            bound,
            runner,
            f0,
            phase,
            noise,
            samples,
            next_phase,
        })
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        f0: &[f32],
        phase: &[f32],
        noise: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.f0
            .write_from_host(&f32_bytes(f0))
            .map_err(|error| error.to_string())?;
        self.phase
            .write_from_host(&f32_bytes(phase))
            .map_err(|error| error.to_string())?;
        self.noise
            .write_from_host(&f32_bytes(noise))
            .map_err(|error| error.to_string())?;
        let (samples, next) =
            self.runner
                .run_two(charges, &self.bound, &self.samples, &self.next_phase)?;
        Ok((f32_values(&samples)?, f32_values(&next)?))
    }
}

// ---------------------------------------------------------------------------
// Causal HiFT decoder graph.

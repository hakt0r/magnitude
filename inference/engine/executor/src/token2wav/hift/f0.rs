//! The F0 predictor graph.

use super::{F0_FRAMES, MEL_CHANNELS};
use crate::token2wav::graph::{
    cached_weight, f32_bytes, f32_values, input_port, linear_call, linear_kernel, port_tensor,
    prepare, seal_and_bind, unary_call, unary_kernel, zero_port, GraphRunner, Ports,
};
use crate::token2wav::weights::WeightBank;
use magnitude_kernels::t2w_conv;
use seismic::{BoundNativeGraphPlan, Charges, Device, Element, Tensor, WorkflowTensor};
use std::collections::HashMap;

pub(crate) struct F0Graph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    features: Tensor,
    out: WorkflowTensor,
}

impl F0Graph {
    pub(crate) fn build(
        device: &Device,
        bank: &WeightBank,
        charges: &Charges,
    ) -> Result<Self, String> {
        let conv0 = prepare(
            device,
            t2w_conv::native_entry(),
            &[
                ("T", F0_FRAMES),
                ("C", MEL_CHANNELS),
                ("O", 512),
                ("K", 4),
                ("PL", 0),
                ("PR", 0),
                ("M", F0_FRAMES),
            ],
        )?;
        let cond = prepare(
            device,
            t2w_conv::native_entry(),
            &[
                ("T", F0_FRAMES),
                ("C", 512),
                ("O", 512),
                ("K", 3),
                ("PL", 2),
                ("PR", 0),
                ("M", F0_FRAMES),
            ],
        )?;
        let elu = unary_kernel(device, F0_FRAMES, 512)?;
        let classifier = linear_kernel(device, 1, 512, true)?;
        let abs = unary_kernel(device, F0_FRAMES, 1)?;

        let mut graph = device.native_graph();
        let mut ports: Ports = Vec::new();
        let mut weights: HashMap<String, usize> = HashMap::new();
        let (features_index, features) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[F0_FRAMES, MEL_CHANNELS],
        )?;
        let features_state = ports[features_index].0.tensor().clone();
        let left80 = zero_port(&mut graph, &mut ports, charges, &[0, MEL_CHANNELS])?;
        let right80 = zero_port(&mut graph, &mut ports, charges, &[0, MEL_CHANNELS])?;
        let left512 = zero_port(&mut graph, &mut ports, charges, &[2, 512])?;
        let right512 = zero_port(&mut graph, &mut ports, charges, &[0, 512])?;
        let span = zero_port(&mut graph, &mut ports, charges, &[F0_FRAMES])?;

        let w = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "f0_predictor.condnet.0.weight",
        )?;
        let b = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "f0_predictor.condnet.0.bias",
        )?;
        let first = graph
            .enqueue::<t2w_conv::Entry>(
                &conv0,
                t2w_conv::WorkflowArgs {
                    x: (&features_state).into(),
                    weight: port_tensor(&ports, w),
                    bias: port_tensor(&ports, b),
                    left: port_tensor(&ports, left80),
                    right: port_tensor(&ports, right80),
                    span: port_tensor(&ports, span),
                    dilation: (1i32).into(),
                    stride: (1i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let mut hidden = unary_call(&mut graph, &elu.kernel, (&first).into(), 2, 0.0)?;
        for index in [2usize, 4, 6, 8] {
            let weight_name = format!("f0_predictor.condnet.{index}.weight");
            let bias_name = format!("f0_predictor.condnet.{index}.bias");
            let w = cached_weight(&mut graph, &mut ports, bank, &mut weights, &weight_name)?;
            let b = cached_weight(&mut graph, &mut ports, bank, &mut weights, &bias_name)?;
            let next = graph
                .enqueue::<t2w_conv::Entry>(
                    &cond,
                    t2w_conv::WorkflowArgs {
                        x: (&hidden).into(),
                        weight: port_tensor(&ports, w),
                        bias: port_tensor(&ports, b),
                        left: port_tensor(&ports, left512),
                        right: port_tensor(&ports, right512),
                        span: port_tensor(&ports, span),
                        dilation: (1i32).into(),
                        stride: (1i32).into(),
                    },
                )
                .map_err(|error| error.to_string())?
                .value;
            hidden = unary_call(&mut graph, &elu.kernel, (&next).into(), 2, 0.0)?;
        }
        let predicted = linear_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &classifier.kernel,
            (&hidden).into(),
            "f0_predictor.classifier.weight",
            Some("f0_predictor.classifier.bias"),
            F0_FRAMES,
            1,
            0,
            charges,
        )?;
        let out = unary_call(&mut graph, &abs.kernel, (&predicted).into(), 8, 0.0)?;
        graph.export(&out).map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
        Ok(Self {
            bound,
            runner,
            features,
            out,
        })
    }

    pub(crate) fn run(&mut self, charges: &Charges, features: &[f32]) -> Result<Vec<f32>, String> {
        self.features
            .write_from_host(&f32_bytes(features))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.out)?;
        f32_values(&bytes)
    }
}

// ---------------------------------------------------------------------------
// NSF source graph.

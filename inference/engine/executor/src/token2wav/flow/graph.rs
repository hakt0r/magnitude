//! The flow-matching DiT estimator graph.

use super::{
    prepare_flow, BuildState, DEPTH, FLOW_FRAMES, HEADS, HEAD_DIM, HIDDEN, MEL_DIM, RING_CAP,
    SLOTS, STEPS,
};
use crate::token2wav::graph::{
    f32_bytes, f32_values, i32_bytes, input_port, norm_call, port_tensor, seal_and_bind,
    unary_call, zero_port, GraphRunner, Ports,
};
use crate::token2wav::state::{Caches, PromptTensors};
use crate::token2wav::weights::WeightBank;
use magnitude_kernels::{t2w_dit_attention, t2w_dit_pack, t2w_time_embed};
use seismic::{BoundNativeGraphPlan, Charges, Device, Element, Tensor, WorkflowTensor};
use std::collections::HashMap;

pub(crate) struct FlowGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    x: Tensor,
    mu: Tensor,
    spks: Tensor,
    state: Tensor,
    geometry: Tensor,
    phi: WorkflowTensor,
}

impl FlowGraph {
    pub(crate) fn build(
        device: &Device,
        bank: &WeightBank,
        prompt: &PromptTensors,
        caches: &Caches,
        charges: &Charges,
    ) -> Result<Self, String> {
        let kernels = prepare_flow(device)?;
        let mut graph = device.native_graph();
        let mut ports: Ports = Vec::new();
        let weights: HashMap<String, usize> = HashMap::new();
        let (x_index, x) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[FLOW_FRAMES, MEL_DIM],
        )?;
        let (mu_index, mu) = input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::f32(),
            &[FLOW_FRAMES, MEL_DIM],
        )?;
        let (spks_index, spks) =
            input_port(&mut graph, &mut ports, charges, Element::f32(), &[MEL_DIM])?;
        let (state_index, state) =
            input_port(&mut graph, &mut ports, charges, Element::f32(), &[2])?;
        let (geometry_index, geometry) =
            input_port(&mut graph, &mut ports, charges, Element::i32(), &[16])?;
        let x_state = ports[x_index].0.tensor().clone();
        let mu_state = ports[mu_index].0.tensor().clone();
        let spks_state = ports[spks_index].0.tensor().clone();
        let state_state = ports[state_index].0.tensor().clone();
        let geometry_state = ports[geometry_index].0.tensor().clone();
        let prompt_port = graph
            .port(Element::f32(), &[2, SLOTS, 302, 128])
            .map_err(|error| error.to_string())?;
        ports.push((prompt_port, prompt.flow.clone()));
        let prompt_index = ports.len() - 1;
        let ring_port = graph
            .port(Element::f32(), &[2, SLOTS, RING_CAP, 128])
            .map_err(|error| error.to_string())?;
        ports.push((ring_port, caches.flow_ring.clone()));
        let ring_index = ports.len() - 1;
        let cnn_shape = [2u64, STEPS, DEPTH, 2, 2, HIDDEN];
        let cnn1_port = graph
            .port(Element::f32(), &cnn_shape)
            .map_err(|error| error.to_string())?;
        ports.push((cnn1_port, caches.flow_cnn1.clone()));
        let cnn1_index = ports.len() - 1;
        let cnn2_port = graph
            .port(Element::f32(), &cnn_shape)
            .map_err(|error| error.to_string())?;
        ports.push((cnn2_port, caches.flow_cnn2.clone()));
        let cnn2_index = ports.len() - 1;
        let cond_zero = zero_port(&mut graph, &mut ports, charges, &[FLOW_FRAMES, MEL_DIM])?;

        let mut state_build = BuildState {
            graph,
            ports,
            bank,
            weights,
            geometry: geometry_state,
            charges,
        };

        let embedded = state_build
            .graph
            .enqueue::<t2w_time_embed::Entry>(
                &kernels.time_embed,
                t2w_time_embed::WorkflowArgs {
                    state: (&state_state).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let embedded = embedded.reshape(&[1, 256]);
        let t_hidden = state_build.linear(
            &kernels.lin_256_512,
            (&embedded).into(),
            "estimator.t_embedder.mlp.0.weight",
            "estimator.t_embedder.mlp.0.bias",
            1,
            512,
            0,
        )?;
        let t_hidden = unary_call(
            &mut state_build.graph,
            &kernels.unary_1_512.kernel,
            (&t_hidden).into(),
            4,
            0.0,
        )?;
        let c_emb = state_build.linear(
            &kernels.lin_512_512,
            (&t_hidden).into(),
            "estimator.t_embedder.mlp.2.weight",
            "estimator.t_embedder.mlp.2.bias",
            1,
            512,
            0,
        )?;
        let c_silu = unary_call(
            &mut state_build.graph,
            &kernels.unary_1_512.kernel,
            (&c_emb).into(),
            4,
            0.0,
        )?;

        let packed = state_build
            .graph
            .enqueue::<t2w_dit_pack::Entry>(
                &kernels.pack,
                t2w_dit_pack::WorkflowArgs {
                    x: (&x_state).into(),
                    mu: (&mu_state).into(),
                    spks: (&spks_state).into(),
                    cond: port_tensor(&state_build.ports, cond_zero),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let mut h = state_build.linear(
            &kernels.lin_512_320,
            (&packed).into(),
            "estimator.in_proj.weight",
            "estimator.in_proj.bias",
            FLOW_FRAMES,
            512,
            0,
        )?;

        for layer in 0..DEPTH as usize {
            let prefix = format!("estimator.blocks.{layer}");
            let attn = format!("{prefix}.attn");

            let shift_msa = state_build.ada(&kernels.lin_512_512, &prefix, 0, &c_silu)?;
            let scale_msa = state_build.ada(&kernels.lin_512_512, &prefix, 1, &c_silu)?;
            let gate_msa = state_build.ada(&kernels.lin_512_512, &prefix, 2, &c_silu)?;
            let shift_mlp = state_build.ada(&kernels.lin_512_512, &prefix, 3, &c_silu)?;
            let scale_mlp = state_build.ada(&kernels.lin_512_512, &prefix, 4, &c_silu)?;
            let gate_mlp = state_build.ada(&kernels.lin_512_512, &prefix, 5, &c_silu)?;
            let shift_conv = state_build.ada(&kernels.lin_512_512, &prefix, 6, &c_silu)?;
            let scale_conv = state_build.ada(&kernels.lin_512_512, &prefix, 7, &c_silu)?;
            let gate_conv = state_build.ada(&kernels.lin_512_512, &prefix, 8, &c_silu)?;

            let normalized = state_build.norm_modulate(
                &kernels.norm54_noaffine,
                &kernels.modulate,
                &h,
                &shift_msa,
                &scale_msa,
                None,
                1e-6,
            )?;
            let q = state_build.linear(
                &kernels.lin_512_512,
                (&normalized).into(),
                &format!("{attn}.to_q.weight"),
                &format!("{attn}.to_q.bias"),
                FLOW_FRAMES,
                512,
                0,
            )?;
            let k = state_build.linear(
                &kernels.lin_512_512,
                (&normalized).into(),
                &format!("{attn}.to_k.weight"),
                &format!("{attn}.to_k.bias"),
                FLOW_FRAMES,
                512,
                0,
            )?;
            let v = state_build.linear(
                &kernels.lin_512_512,
                (&normalized).into(),
                &format!("{attn}.to_v.weight"),
                &format!("{attn}.to_v.bias"),
                FLOW_FRAMES,
                512,
                0,
            )?;
            let q_flat = q.reshape(&[FLOW_FRAMES * HEADS, 1, HEAD_DIM]);
            let q_norm = norm_call(
                &mut state_build.graph,
                &mut state_build.ports,
                bank,
                &mut state_build.weights,
                &kernels.norm432_affine,
                (&q_flat).into(),
                Some(&format!("{attn}.q_norm.weight")),
                Some(&format!("{attn}.q_norm.bias")),
                FLOW_FRAMES * HEADS,
                1e-5,
                charges,
            )?
            .reshape(&[FLOW_FRAMES, HEADS, HEAD_DIM]);
            let k_flat = k.reshape(&[FLOW_FRAMES * HEADS, 1, HEAD_DIM]);
            let k_norm = norm_call(
                &mut state_build.graph,
                &mut state_build.ports,
                bank,
                &mut state_build.weights,
                &kernels.norm432_affine,
                (&k_flat).into(),
                Some(&format!("{attn}.k_norm.weight")),
                Some(&format!("{attn}.k_norm.bias")),
                FLOW_FRAMES * HEADS,
                1e-5,
                charges,
            )?
            .reshape(&[FLOW_FRAMES, HEADS, HEAD_DIM]);
            let v_heads = v.reshape(&[FLOW_FRAMES, HEADS, HEAD_DIM]);
            let mut ring_handle = state_build.ports[ring_index].0.tensor().clone();
            let prompt = port_tensor(&state_build.ports, prompt_index);
            let attended = state_build
                .graph
                .enqueue::<t2w_dit_attention::Entry>(
                    &kernels.attention,
                    t2w_dit_attention::WorkflowArgs {
                        q: (&q_norm).into(),
                        k: (&k_norm).into(),
                        v: (&v_heads).into(),
                        prompt,
                        ring: (&mut ring_handle).into(),
                        geometry: (&state_build.geometry).into(),
                        layer: (layer as i32).into(),
                    },
                )
                .map_err(|error| error.to_string())?
                .value;
            let attended = attended.reshape(&[FLOW_FRAMES, HIDDEN]);
            let projected = state_build.linear(
                &kernels.lin_512_512,
                (&attended).into(),
                &format!("{attn}.proj.weight"),
                &format!("{attn}.proj.bias"),
                FLOW_FRAMES,
                512,
                0,
            )?;
            h = state_build.gated(&kernels.gated_add, &h, &projected, &gate_msa)?;

            let normalized = state_build.norm_modulate(
                &kernels.norm54_noaffine,
                &kernels.modulate,
                &h,
                &shift_conv,
                &scale_conv,
                None,
                1e-6,
            )?;
            let conv1 = state_build.conv_cached(
                &kernels.conv_cached,
                &normalized,
                &format!("{prefix}.conv.block.1.weight"),
                &format!("{prefix}.conv.block.1.bias"),
                cnn1_index,
                layer,
            )?;
            state_build.cache_write(&kernels.cache_write, &normalized, cnn1_index, layer)?;
            let conv_view = conv1.reshape(&[FLOW_FRAMES, 1, HIDDEN]);
            let conv_norm = norm_call(
                &mut state_build.graph,
                &mut state_build.ports,
                bank,
                &mut state_build.weights,
                &kernels.norm54_affine,
                (&conv_view).into(),
                Some(&format!("{prefix}.conv.block.3.weight")),
                Some(&format!("{prefix}.conv.block.3.bias")),
                FLOW_FRAMES,
                1e-5,
                charges,
            )?;
            let conv_mish = unary_call(
                &mut state_build.graph,
                &kernels.unary_54_512.kernel,
                (&conv_norm).into(),
                3,
                0.0,
            )?;
            let conv2 = state_build.conv_cached(
                &kernels.conv_cached,
                &conv_mish,
                &format!("{prefix}.conv.block.6.weight"),
                &format!("{prefix}.conv.block.6.bias"),
                cnn2_index,
                layer,
            )?;
            state_build.cache_write(&kernels.cache_write, &conv_mish, cnn2_index, layer)?;
            h = state_build.gated(&kernels.gated_add, &h, &conv2, &gate_conv)?;

            let normalized = state_build.norm_modulate(
                &kernels.norm54_noaffine,
                &kernels.modulate,
                &h,
                &shift_mlp,
                &scale_mlp,
                None,
                1e-6,
            )?;
            let mlp_up = state_build.linear(
                &kernels.lin_2048_512,
                (&normalized).into(),
                &format!("{prefix}.mlp.fc1.weight"),
                &format!("{prefix}.mlp.fc1.bias"),
                FLOW_FRAMES,
                2048,
                1,
            )?;
            let mlp_down = state_build.linear(
                &kernels.lin_512_2048,
                (&mlp_up).into(),
                &format!("{prefix}.mlp.fc2.weight"),
                &format!("{prefix}.mlp.fc2.bias"),
                FLOW_FRAMES,
                512,
                0,
            )?;
            h = state_build.gated(&kernels.gated_add, &h, &mlp_down, &gate_mlp)?;
        }

        let final_prefix = "estimator.final_layer";
        let final_shift = state_build.ada(&kernels.lin_512_512, final_prefix, 0, &c_silu)?;
        let final_scale = state_build.ada(&kernels.lin_512_512, final_prefix, 1, &c_silu)?;
        let normalized = state_build.norm_modulate(
            &kernels.norm54_noaffine,
            &kernels.modulate,
            &h,
            &final_shift,
            &final_scale,
            None,
            1e-6,
        )?;
        let phi = state_build.linear(
            &kernels.lin_80_512,
            (&normalized).into(),
            "estimator.final_layer.linear.weight",
            "estimator.final_layer.linear.bias",
            FLOW_FRAMES,
            80,
            0,
        )?;
        state_build
            .graph
            .export(&phi)
            .map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(state_build.graph, &state_build.ports, charges)?;
        Ok(Self {
            bound,
            runner,
            x,
            mu,
            spks,
            state,
            geometry,
            phi,
        })
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        x: &[f32],
        mu: &[f32],
        spks: &[f32],
        state: [f32; 2],
        geometry: &[i32; 16],
    ) -> Result<Vec<f32>, String> {
        self.x
            .write_from_host(&f32_bytes(x))
            .map_err(|error| error.to_string())?;
        self.mu
            .write_from_host(&f32_bytes(mu))
            .map_err(|error| error.to_string())?;
        self.spks
            .write_from_host(&f32_bytes(spks))
            .map_err(|error| error.to_string())?;
        self.state
            .write_from_host(&f32_bytes(&state))
            .map_err(|error| error.to_string())?;
        self.geometry
            .write_from_host(&i32_bytes(geometry))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.phi)?;
        f32_values(&bytes)
    }
}

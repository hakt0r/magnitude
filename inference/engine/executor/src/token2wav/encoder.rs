//! The Conformer codec-token encoder graph: embedding, pre-lookahead,
//! down conformer, ×2 temporal upsampling, up conformer and the 512→80
//! projection of one streaming chunk.

use std::collections::HashMap;

use super::graph::{
    cached_weight, i32_bytes, linear_call, norm_call, port_tensor, prepare, seal_and_bind,
    unary_kernel, zero_port, GraphRunner, LinearKernel, NormKernel, Ports, UnaryKernel,
};
use super::state::{Caches, PromptTensors};
use super::weights::WeightBank;
use magnitude_kernels::{
    t2w_axpy, t2w_cache_write, t2w_conformer_attention, t2w_conv, t2w_conv_cached, t2w_embed,
    t2w_position, t2w_upsample_nearest, t2w_valid_rows,
};
use seismic::{
    BoundNativeGraphPlan, Charges, Device, Element, NativeGraph, NativeKernel, Tensor,
    WorkflowTensor,
};

const TOKENS: u64 = 30;
const TOKEN_FRAMES: u64 = 27;
const MEL_FRAMES: u64 = 54;
const HIDDEN: u64 = 512;
const MAX_TOKENS: u64 = 228;
const MAX_MEL: u64 = 456;

pub(crate) struct EncoderGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    tokens: Tensor,
    geometry: Tensor,
    mu: WorkflowTensor,
}

mod conformer;
mod kernels;

use conformer::conformer_group;
use kernels::prepare_encoder;

impl EncoderGraph {
    pub(crate) fn build(
        device: &Device,
        bank: &WeightBank,
        prompt: &PromptTensors,
        caches: &Caches,
        charges: &Charges,
    ) -> Result<Self, String> {
        let k = prepare_encoder(device)?;
        let mut graph = device.native_graph();
        let mut ports: Ports = Vec::new();
        let mut weights: HashMap<String, usize> = HashMap::new();
        let (tokens_index, tokens) = super::graph::input_port(
            &mut graph,
            &mut ports,
            charges,
            Element::i32(),
            &[TOKENS, 2],
        )?;
        let (geometry_index, geometry) =
            super::graph::input_port(&mut graph, &mut ports, charges, Element::i32(), &[16])?;
        let geometry_state = ports[geometry_index].0.tensor().clone();

        let prompt_port = graph
            .port(Element::f32(), &[10, 8, 302, 128])
            .map_err(|error| error.to_string())?;
        ports.push((prompt_port, prompt.conformer.clone()));
        let prompt_idx = ports.len() - 1;
        let tail_port = graph
            .port(Element::f32(), &[10, 8, 256, 128])
            .map_err(|error| error.to_string())?;
        ports.push((tail_port, caches.tail.clone()));
        let tail_idx = ports.len() - 1;
        let pre_port = graph
            .port(Element::f32(), &[1, 1, 1, 2, 2, 512])
            .map_err(|error| error.to_string())?;
        ports.push((pre_port, caches.pre_cache.clone()));
        let pre_idx = ports.len() - 1;
        let up_port = graph
            .port(Element::f32(), &[1, 1, 1, 2, 4, 512])
            .map_err(|error| error.to_string())?;
        ports.push((up_port, caches.up_cache.clone()));
        let up_idx = ports.len() - 1;

        let input_table = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "input_embedding.weight",
        )?;
        let embed = graph
            .enqueue::<t2w_embed::Entry>(
                &k.embed_table,
                t2w_embed::WorkflowArgs {
                    table: port_tensor(&ports, input_table),
                    tokens: port_tensor(&ports, tokens_index),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let embedded = linear_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k.lin_embed.kernel,
            (&embed).into(),
            "embed.out.0.weight",
            Some("embed.out.0.bias"),
            TOKENS,
            HIDDEN,
            0,
            charges,
        )?;
        let normalized = norm_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k.norm30,
            (&embedded.reshape(&[TOKENS, 1, HIDDEN])).into(),
            Some("embed.out.1.weight"),
            Some("embed.out.1.bias"),
            TOKENS,
            1e-5,
            charges,
        )?;
        let scaled = super::graph::unary_call(
            &mut graph,
            &k.unary30.kernel,
            (&normalized).into(),
            0,
            22.627417,
        )?;
        let scaled = graph
            .enqueue::<t2w_valid_rows::Entry>(
                &k.valid_rows,
                t2w_valid_rows::WorkflowArgs {
                    x: (&scaled).into(),
                    geometry: (&geometry_state).into(),
                    valid_slot: (11i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let left0 = zero_port(&mut graph, &mut ports, charges, &[0, HIDDEN])?;
        let right0 = zero_port(&mut graph, &mut ports, charges, &[0, HIDDEN])?;
        let span27 = zero_port(&mut graph, &mut ports, charges, &[TOKEN_FRAMES])?;
        let weight = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "pre_lookahead_layer.conv1.weight",
        )?;
        let bias = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "pre_lookahead_layer.conv1.bias",
        )?;
        let pre1 = graph
            .enqueue::<t2w_conv::Entry>(
                &k.pre_conv1,
                t2w_conv::WorkflowArgs {
                    x: (&scaled).into(),
                    weight: port_tensor(&ports, weight),
                    bias: port_tensor(&ports, bias),
                    left: port_tensor(&ports, left0),
                    right: port_tensor(&ports, right0),
                    span: port_tensor(&ports, span27),
                    dilation: (1i32).into(),
                    stride: (1i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let activated =
            super::graph::unary_call(&mut graph, &k.unary27.kernel, (&pre1).into(), 1, 0.01)?;
        let weight = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "pre_lookahead_layer.conv2.weight",
        )?;
        let bias = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "pre_lookahead_layer.conv2.bias",
        )?;
        let mut pre_handle = ports[pre_idx].0.tensor().clone();
        let pre2 = graph
            .enqueue::<t2w_conv_cached::Entry>(
                &k.pre_conv2,
                t2w_conv_cached::WorkflowArgs {
                    x: (&activated).into(),
                    weight: port_tensor(&ports, weight),
                    bias: port_tensor(&ports, bias),
                    cache: port_tensor(&ports, pre_idx),
                    geometry: (&geometry_state).into(),
                    layer: (0i32).into(),
                    dilation: (1i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        graph
            .enqueue::<t2w_cache_write::Entry>(
                &k.pre_cache_write,
                t2w_cache_write::WorkflowArgs {
                    x: (&activated).into(),
                    cache: (&mut pre_handle).into(),
                    geometry: (&geometry_state).into(),
                    valid_slot: (9i32).into(),
                    layer: (0i32).into(),
                },
            )
            .map_err(|error| error.to_string())?;
        let main_source = scaled.slice_leading(0, TOKEN_FRAMES);
        let hidden = graph
            .enqueue::<t2w_axpy::Entry>(
                &k.axpy27,
                t2w_axpy::WorkflowArgs {
                    x: (&pre2).into(),
                    y: (&main_source).into(),
                    alpha: (1.0f32).into(),
                    beta: (1.0f32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let token_anchor = zero_port(&mut graph, &mut ports, charges, &[MAX_TOKENS, HIDDEN])?;
        let mel_anchor = zero_port(&mut graph, &mut ports, charges, &[MAX_MEL, HIDDEN])?;
        let token_pos = graph
            .enqueue::<t2w_position::Entry>(
                &k.position_token,
                t2w_position::WorkflowArgs {
                    anchor: port_tensor(&ports, token_anchor),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let mel_pos = graph
            .enqueue::<t2w_position::Entry>(
                &k.position_mel,
                t2w_position::WorkflowArgs {
                    anchor: port_tensor(&ports, mel_anchor),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let hidden = conformer_group(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k,
            hidden,
            &token_pos,
            tail_idx,
            &geometry_state,
            prompt_idx,
            "encoders",
            6,
            0,
            TOKEN_FRAMES,
            0,
            151,
            charges,
        )?;
        let span54 = zero_port(&mut graph, &mut ports, charges, &[MEL_FRAMES])?;
        let upsampled = graph
            .enqueue::<t2w_upsample_nearest::Entry>(
                &k.pre_upsample,
                t2w_upsample_nearest::WorkflowArgs {
                    x: (&hidden).into(),
                    span: port_tensor(&ports, span54),
                    factor: (2i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let weight = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "up_layer.conv.weight",
        )?;
        let bias = cached_weight(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            "up_layer.conv.bias",
        )?;
        let up_hidden = graph
            .enqueue::<t2w_conv_cached::Entry>(
                &k.up_conv,
                t2w_conv_cached::WorkflowArgs {
                    x: (&upsampled).into(),
                    weight: port_tensor(&ports, weight),
                    bias: port_tensor(&ports, bias),
                    cache: port_tensor(&ports, up_idx),
                    geometry: (&geometry_state).into(),
                    layer: (0i32).into(),
                    dilation: (1i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let mut up_handle = ports[up_idx].0.tensor().clone();
        graph
            .enqueue::<t2w_cache_write::Entry>(
                &k.up_cache_write,
                t2w_cache_write::WorkflowArgs {
                    x: (&upsampled).into(),
                    cache: (&mut up_handle).into(),
                    geometry: (&geometry_state).into(),
                    valid_slot: (10i32).into(),
                    layer: (0i32).into(),
                },
            )
            .map_err(|error| error.to_string())?;
        let up_embedded = linear_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k.lin_embed.kernel,
            (&up_hidden).into(),
            "up_embed.out.0.weight",
            Some("up_embed.out.0.bias"),
            MEL_FRAMES,
            HIDDEN,
            0,
            charges,
        )?;
        let normalized = norm_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k.norm54,
            (&up_embedded.reshape(&[MEL_FRAMES, 1, HIDDEN])).into(),
            Some("up_embed.out.1.weight"),
            Some("up_embed.out.1.bias"),
            MEL_FRAMES,
            1e-5,
            charges,
        )?;
        let up_scaled = super::graph::unary_call(
            &mut graph,
            &k.unary54.kernel,
            (&normalized).into(),
            0,
            22.627417,
        )?;
        let hidden = conformer_group(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k,
            up_scaled,
            &mel_pos,
            tail_idx,
            &geometry_state,
            prompt_idx,
            "up_encoders",
            4,
            6,
            MEL_FRAMES,
            1,
            302,
            charges,
        )?;
        let after = norm_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k.norm54,
            (&hidden.reshape(&[MEL_FRAMES, 1, HIDDEN])).into(),
            Some("after_norm.weight"),
            Some("after_norm.bias"),
            MEL_FRAMES,
            1e-5,
            charges,
        )?;
        let mu = linear_call(
            &mut graph,
            &mut ports,
            bank,
            &mut weights,
            &k.lin_proj.kernel,
            (&after).into(),
            "encoder_proj.weight",
            Some("encoder_proj.bias"),
            MEL_FRAMES,
            80,
            0,
            charges,
        )?;
        graph.export(&mu).map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
        Ok(Self {
            bound,
            runner,
            tokens,
            geometry,
            mu,
        })
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        token_ids: &[i32],
        geometry_words: &[i32],
    ) -> Result<Vec<f32>, String> {
        self.tokens
            .write_from_host(&i32_bytes(token_ids))
            .map_err(|error| error.to_string())?;
        self.geometry
            .write_from_host(&i32_bytes(geometry_words))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.mu)?;
        super::graph::f32_values(&bytes)
    }
}

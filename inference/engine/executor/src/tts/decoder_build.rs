//! Building the TTS decoder graph: weights, ports and one-row layer launches.

use super::decoder::DecoderGraph;
use super::decoder_kernels::{prepare_decoder, DecoderKernels};
use super::graph::{
    activation_element, empty_port, enqueue_linear, matrix_port, norm, port_tensor, seal_and_bind,
    weight_port,
};
use magnitude_artifacts::gguf::GgufArtifact;
use magnitude_family_contracts::TtsDescription;
use magnitude_kernels::{tts_attention, tts_rope, vision_linear};
use seismic::{Charges, Device, Element, Tensor};

pub(crate) fn build(
    device: &Device,
    artifact: &GgufArtifact,
    description: &TtsDescription,
    charges: &Charges,
) -> Result<DecoderGraph, String> {
    let hidden = description.hidden;
    let intermediate = description.intermediate;
    let heads = description.heads;
    let head_width = description.head_width;
    let audio_vocabulary = description.audio_vocabulary;
    let context_limit = description.context_limit;
    let act = activation_element(description);
    let DecoderKernels {
        norm: norm_kernel,
        qkv: qkv_kernel,
        output: output_kernel,
        gate: gate_kernel,
        down: down_kernel,
        head: head_kernel,
        swiglu: swiglu_kernel,
        rope: rope_kernel,
        attention: attention_kernel,
    } = prepare_decoder(device, description)?;
    let mut graph = device.native_graph();
    let mut ports = Vec::new();
    let x_tensor =
        Tensor::zeros(charges, Element::f32(), &[1, hidden]).map_err(|error| error.to_string())?;
    let x_handle = x_tensor.clone();
    let x_port = graph
        .port(Element::f32(), &[1, hidden])
        .map_err(|error| error.to_string())?;
    ports.push((x_port, x_tensor));
    let positions_tensor =
        Tensor::zeros(charges, Element::i32(), &[1]).map_err(|error| error.to_string())?;
    let positions_handle = positions_tensor.clone();
    let positions_port = graph
        .port(Element::i32(), &[1])
        .map_err(|error| error.to_string())?;
    ports.push((positions_port, positions_tensor));
    let norm_bias = empty_port(
        &mut graph,
        &mut ports,
        charges,
        Element::f32(),
        &[0, hidden],
    )?;
    let norm_order = empty_port(&mut graph, &mut ports, charges, Element::i32(), &[0, 1])?;
    let res_hidden = empty_port(
        &mut graph,
        &mut ports,
        charges,
        Element::f32(),
        &[0, 1, hidden],
    )?;
    let res_intermediate = empty_port(
        &mut graph,
        &mut ports,
        charges,
        Element::f32(),
        &[0, 1, intermediate],
    )?;
    let res_vocab = empty_port(
        &mut graph,
        &mut ports,
        charges,
        Element::f32(),
        &[0, 1, audio_vocabulary],
    )?;
    let bias_intermediate = empty_port(
        &mut graph,
        &mut ports,
        charges,
        Element::f32(),
        &[0, intermediate],
    )?;
    let bias_vocab = empty_port(
        &mut graph,
        &mut ports,
        charges,
        Element::f32(),
        &[0, audio_vocabulary],
    )?;
    let minimum = empty_port(&mut graph, &mut ports, charges, Element::f32(), &[0])?;
    let maximum = empty_port(&mut graph, &mut ports, charges, Element::f32(), &[0])?;
    let mut hidden_state = ports[0].0.tensor().clone();
    let positions_state = ports[1].0.tensor().clone();
    let log_base = description.rope_base.ln() as f32;
    let scale = 1.0f32 / (head_width as f32).sqrt();
    let epsilon = description.rms_epsilon as f32;
    let kv_extents = [context_limit, heads, head_width];
    for layer in &description.layers {
        let attn_norm = weight_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.attention_norm.name,
            &layer.attention_norm.shape,
            &[1, hidden],
            Element::f32(),
        )?;
        let ffn_norm = weight_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.feed_forward_norm.name,
            &layer.feed_forward_norm.shape,
            &[1, hidden],
            Element::f32(),
        )?;
        let query = matrix_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.query.weight.name,
            &layer.query.weight.shape,
        )?;
        let key = matrix_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.key.weight.name,
            &layer.key.weight.shape,
        )?;
        let value = matrix_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.value.weight.name,
            &layer.value.weight.shape,
        )?;
        let output = matrix_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.output.weight.name,
            &layer.output.weight.shape,
        )?;
        let gate = matrix_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.gate.weight.name,
            &layer.gate.weight.shape,
        )?;
        let up = matrix_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.up.weight.name,
            &layer.up.weight.shape,
        )?;
        let down = matrix_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &layer.down.weight.name,
            &layer.down.weight.shape,
        )?;
        let mut key_history_port = graph
            .port(act, &kv_extents)
            .map_err(|error| error.to_string())?;
        let key_history =
            Tensor::zeros(charges, act, &kv_extents).map_err(|error| error.to_string())?;
        let mut value_history_port = graph
            .port(act, &kv_extents)
            .map_err(|error| error.to_string())?;
        let value_history =
            Tensor::zeros(charges, act, &kv_extents).map_err(|error| error.to_string())?;
        let normalized = norm(
            &mut graph,
            &norm_kernel,
            &hidden_state,
            &ports,
            attn_norm,
            norm_bias,
            norm_order,
            epsilon,
            hidden,
        )?;
        let q = enqueue_linear(
            &mut graph,
            &qkv_kernel,
            (&normalized).into(),
            port_tensor(&ports, query),
            port_tensor(&ports, norm_bias),
            port_tensor(&ports, res_hidden),
            0,
        )?;
        let k = enqueue_linear(
            &mut graph,
            &qkv_kernel,
            (&normalized).into(),
            port_tensor(&ports, key),
            port_tensor(&ports, norm_bias),
            port_tensor(&ports, res_hidden),
            0,
        )?;
        let v = enqueue_linear(
            &mut graph,
            &qkv_kernel,
            (&normalized).into(),
            port_tensor(&ports, value),
            port_tensor(&ports, norm_bias),
            port_tensor(&ports, res_hidden),
            0,
        )?;
        let q_2d = q.reshape(&[heads, head_width]);
        let q_rot = graph
            .enqueue::<tts_rope::Entry>(
                &rope_kernel,
                tts_rope::WorkflowArgs {
                    x: (&q_2d).into(),
                    positions: (&positions_state).into(),
                    log_base: log_base.into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let k_2d = k.reshape(&[heads, head_width]);
        let k_rot = graph
            .enqueue::<tts_rope::Entry>(
                &rope_kernel,
                tts_rope::WorkflowArgs {
                    x: (&k_2d).into(),
                    positions: (&positions_state).into(),
                    log_base: log_base.into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let v_2d = v.reshape(&[heads, head_width]);
        let attended = graph
            .enqueue::<tts_attention::Entry>(
                &attention_kernel,
                tts_attention::WorkflowArgs {
                    query: (&q_rot).into(),
                    key: (&k_rot).into(),
                    value: (&v_2d).into(),
                    key_history: key_history_port.tensor_mut().into(),
                    value_history: value_history_port.tensor_mut().into(),
                    positions: (&positions_state).into(),
                    scale: scale.into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        ports.push((key_history_port, key_history));
        ports.push((value_history_port, value_history));
        let attended_flat = attended.reshape(&[1u64, hidden]);
        let next = {
            let residual = hidden_state.reshape(&[1u64, 1u64, hidden]);
            enqueue_linear(
                &mut graph,
                &output_kernel,
                (&attended_flat).into(),
                port_tensor(&ports, output),
                port_tensor(&ports, norm_bias),
                (&residual).into(),
                0,
            )?
        };
        hidden_state = next;
        let ffn_normalized = norm(
            &mut graph,
            &norm_kernel,
            &hidden_state,
            &ports,
            ffn_norm,
            norm_bias,
            norm_order,
            epsilon,
            hidden,
        )?;
        let gate_activated = enqueue_linear(
            &mut graph,
            &gate_kernel,
            (&ffn_normalized).into(),
            port_tensor(&ports, gate),
            port_tensor(&ports, bias_intermediate),
            port_tensor(&ports, res_intermediate),
            5,
        )?;
        let gate_view = gate_activated.reshape(&[1u64, 1u64, intermediate]);
        let gated = graph
            .enqueue::<vision_linear::Entry>(
                &swiglu_kernel,
                vision_linear::WorkflowArgs {
                    x: (&ffn_normalized).into(),
                    weight: port_tensor(&ports, up),
                    bias: port_tensor(&ports, bias_intermediate),
                    residual: port_tensor(&ports, res_intermediate),
                    gate: (&gate_view).into(),
                    minimum: port_tensor(&ports, minimum),
                    maximum: port_tensor(&ports, maximum),
                    activation: (0i32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let next = {
            let residual = hidden_state.reshape(&[1u64, 1u64, hidden]);
            enqueue_linear(
                &mut graph,
                &down_kernel,
                (&gated).into(),
                port_tensor(&ports, down),
                port_tensor(&ports, norm_bias),
                (&residual).into(),
                0,
            )?
        };
        hidden_state = next;
    }
    let output_norm = weight_port(
        &mut graph,
        &mut ports,
        artifact,
        charges,
        &description.output_norm.name,
        &description.output_norm.shape,
        &[1, hidden],
        Element::f32(),
    )?;
    let normalized = norm(
        &mut graph,
        &norm_kernel,
        &hidden_state,
        &ports,
        output_norm,
        norm_bias,
        norm_order,
        epsilon,
        hidden,
    )?;
    let head = matrix_port(
        &mut graph,
        &mut ports,
        artifact,
        charges,
        &description.audio_head.name,
        &description.audio_head.shape,
    )?;
    let logits = enqueue_linear(
        &mut graph,
        &head_kernel,
        (&normalized).into(),
        port_tensor(&ports, head),
        port_tensor(&ports, bias_vocab),
        port_tensor(&ports, res_vocab),
        0,
    )?;
    graph.export(&logits).map_err(|error| error.to_string())?;
    graph
        .export(&hidden_state)
        .map_err(|error| error.to_string())?;
    let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
    Ok(DecoderGraph {
        bound,
        runner,
        x: x_handle,
        positions: positions_handle,
        logits,
        hidden: hidden_state,
        hidden_width: hidden as usize,
        audio_vocabulary: audio_vocabulary as usize,
    })
}

//! The Conformer stack builder.

use super::kernels::Kernels;
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn conformer_group(
    graph: &mut NativeGraph,
    ports: &mut Ports,
    bank: &WeightBank,
    weights: &mut HashMap<String, usize>,
    k: &Kernels,
    input: WorkflowTensor,
    pos: &WorkflowTensor,
    tail_idx: usize,
    geometry: &WorkflowTensor,
    prompt_idx: usize,
    prefix: &str,
    layers: usize,
    layer_offset: i32,
    rows: u64,
    use_mel: i32,
    prompt_valid: i32,
    charges: &Charges,
) -> Result<WorkflowTensor, String> {
    let norm = if rows == TOKEN_FRAMES {
        &k.norm27
    } else {
        &k.norm54
    };
    let axpy = if rows == TOKEN_FRAMES {
        &k.axpy27
    } else {
        &k.axpy54
    };
    let attention = if rows == TOKEN_FRAMES {
        &k.attention_token
    } else {
        &k.attention_mel
    };
    let mut hidden = input;
    for index in 0..layers {
        let p = format!("{prefix}.{index}");
        let attn = format!("{p}.self_attn");
        let normed = norm_call(
            graph,
            ports,
            bank,
            weights,
            norm,
            (&hidden.reshape(&[rows, 1, HIDDEN])).into(),
            Some(&format!("{p}.norm_mha.weight")),
            Some(&format!("{p}.norm_mha.bias")),
            rows,
            1e-12,
            charges,
        )?;
        let q = linear_call(
            graph,
            ports,
            bank,
            weights,
            &k.lin_embed.kernel,
            (&normed).into(),
            &format!("{attn}.linear_q.weight"),
            Some(&format!("{attn}.linear_q.bias")),
            rows,
            HIDDEN,
            0,
            charges,
        )?;
        let key = linear_call(
            graph,
            ports,
            bank,
            weights,
            &k.lin_embed.kernel,
            (&normed).into(),
            &format!("{attn}.linear_k.weight"),
            Some(&format!("{attn}.linear_k.bias")),
            rows,
            HIDDEN,
            0,
            charges,
        )?;
        let value = linear_call(
            graph,
            ports,
            bank,
            weights,
            &k.lin_embed.kernel,
            (&normed).into(),
            &format!("{attn}.linear_v.weight"),
            Some(&format!("{attn}.linear_v.bias")),
            rows,
            HIDDEN,
            0,
            charges,
        )?;
        let pos_rows = if rows == TOKEN_FRAMES {
            2 * MAX_TOKENS - 1
        } else {
            2 * MAX_MEL - 1
        };
        let pos_proj = linear_call(
            graph,
            ports,
            bank,
            weights,
            &k.lin_pos.kernel,
            pos.into(),
            &format!("{attn}.linear_pos.weight"),
            None,
            pos_rows,
            HIDDEN,
            0,
            charges,
        )?;
        let q_view = q.reshape(&[rows, 8, 64]);
        let k_view = key.reshape(&[rows, 8, 64]);
        let v_view = value.reshape(&[rows, 8, 64]);
        let pos_view = pos_proj.reshape(&[pos_rows, 8, 64]);
        let bias_u = cached_weight(graph, ports, bank, weights, &format!("{attn}.pos_bias_u"))?;
        let bias_v = cached_weight(graph, ports, bank, weights, &format!("{attn}.pos_bias_v"))?;
        let prompt_ref = port_tensor(ports, prompt_idx);
        let bias_u_ref = ports[bias_u].0.tensor();
        let bias_v_ref = ports[bias_v].0.tensor();
        let mut tail_handle = ports[tail_idx].0.tensor().clone();
        let attended = graph
            .enqueue::<t2w_conformer_attention::Entry>(
                attention,
                t2w_conformer_attention::WorkflowArgs {
                    q: (&q_view).into(),
                    k: (&k_view).into(),
                    v: (&v_view).into(),
                    prompt: prompt_ref,
                    tail: (&mut tail_handle).into(),
                    pos: (&pos_view).into(),
                    bias_u: bias_u_ref.into(),
                    bias_v: bias_v_ref.into(),
                    geometry: geometry.into(),
                    layer: (layer_offset + index as i32).into(),
                    use_mel: use_mel.into(),
                    prompt_valid: prompt_valid.into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let attended = attended.reshape(&[rows, HIDDEN]);
        let projected = linear_call(
            graph,
            ports,
            bank,
            weights,
            &k.lin_embed.kernel,
            (&attended).into(),
            &format!("{attn}.linear_out.weight"),
            Some(&format!("{attn}.linear_out.bias")),
            rows,
            HIDDEN,
            0,
            charges,
        )?;
        hidden = graph
            .enqueue::<t2w_axpy::Entry>(
                axpy,
                t2w_axpy::WorkflowArgs {
                    x: (&projected).into(),
                    y: (&hidden).into(),
                    alpha: (1.0f32).into(),
                    beta: (1.0f32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        let normed = norm_call(
            graph,
            ports,
            bank,
            weights,
            norm,
            (&hidden.reshape(&[rows, 1, HIDDEN])).into(),
            Some(&format!("{p}.norm_ff.weight")),
            Some(&format!("{p}.norm_ff.bias")),
            rows,
            1e-12,
            charges,
        )?;
        let up = linear_call(
            graph,
            ports,
            bank,
            weights,
            &k.lin_w1.kernel,
            (&normed).into(),
            &format!("{p}.feed_forward.w_1.weight"),
            Some(&format!("{p}.feed_forward.w_1.bias")),
            rows,
            2048,
            5,
            charges,
        )?;
        let down = linear_call(
            graph,
            ports,
            bank,
            weights,
            &k.lin_w2.kernel,
            (&up).into(),
            &format!("{p}.feed_forward.w_2.weight"),
            Some(&format!("{p}.feed_forward.w_2.bias")),
            rows,
            HIDDEN,
            0,
            charges,
        )?;
        let next = graph
            .enqueue::<t2w_axpy::Entry>(
                axpy,
                t2w_axpy::WorkflowArgs {
                    x: (&down).into(),
                    y: (&hidden).into(),
                    alpha: (1.0f32).into(),
                    beta: (1.0f32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        hidden = next;
    }
    Ok(hidden)
}

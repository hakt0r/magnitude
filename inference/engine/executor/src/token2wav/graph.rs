//! Shared token2wav graph machinery: kernel preparation, weight and state
//! ports, and one reusable graph run.

use std::collections::HashMap;

use crate::programs::native_target_graph::block_attn_res::prepare_kernel;
use magnitude_kernels::{audio_linear, t2w_unary, vision_norm};
use seismic::{
    BoundNativeGraphPlan, Charges, Device, Element, NativeGraph, NativeGraphOutputs,
    NativeGraphPlan, NativeGraphSlot, NativeKernel, NativePort, Tensor, WorkflowTensor,
    WorkflowTensorRef,
};

use super::weights::WeightBank;

pub(crate) fn prepare<E: seismic::Entry>(
    device: &Device,
    entry: seismic::BoundEntry<E>,
    statics: &[(&str, u64)],
) -> Result<NativeKernel<E>, String> {
    prepare_kernel(device, entry, statics)
}

pub(crate) fn weight_port(
    graph: &mut NativeGraph,
    ports: &mut Vec<(NativePort, Tensor)>,
    bank: &WeightBank,
    name: &str,
) -> Result<usize, String> {
    let tensor = bank.get(name)?.clone();
    let extents = tensor.extents().to_vec();
    let port = graph
        .port(Element::f32(), &extents)
        .map_err(|error| error.to_string())?;
    ports.push((port, tensor));
    Ok(ports.len() - 1)
}

pub(crate) fn empty_port(
    graph: &mut NativeGraph,
    ports: &mut Vec<(NativePort, Tensor)>,
    charges: &Charges,
    element: Element,
    shape: &[u64],
) -> Result<usize, String> {
    let tensor = Tensor::zeros(charges, element, shape).map_err(|error| error.to_string())?;
    let port = graph
        .port(element, shape)
        .map_err(|error| error.to_string())?;
    ports.push((port, tensor));
    Ok(ports.len() - 1)
}

pub(crate) fn zero_port(
    graph: &mut NativeGraph,
    ports: &mut Vec<(NativePort, Tensor)>,
    charges: &Charges,
    shape: &[u64],
) -> Result<usize, String> {
    empty_port(graph, ports, charges, Element::f32(), shape)
}

pub(crate) fn input_port(
    graph: &mut NativeGraph,
    ports: &mut Vec<(NativePort, Tensor)>,
    charges: &Charges,
    element: Element,
    shape: &[u64],
) -> Result<(usize, Tensor), String> {
    let tensor = Tensor::zeros(charges, element, shape).map_err(|error| error.to_string())?;
    let handle = tensor.clone();
    let port = graph
        .port(element, shape)
        .map_err(|error| error.to_string())?;
    ports.push((port, tensor));
    Ok((ports.len() - 1, handle))
}

pub(crate) fn port_tensor(ports: &[(NativePort, Tensor)], index: usize) -> WorkflowTensorRef<'_> {
    ports[index].0.tensor().into()
}

pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(crate) fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(crate) fn f32_values(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err("a token2wav result is not whole F32 words".to_owned());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

pub(crate) fn seal_and_bind(
    source: NativeGraph,
    ports: &[(NativePort, Tensor)],
    charges: &Charges,
) -> Result<(BoundNativeGraphPlan, GraphRunner), String> {
    let plan = source.seal().map_err(|error| error.to_string())?;
    let fixed = ports
        .iter()
        .map(|(port, tensor)| (port, tensor))
        .collect::<Vec<(&NativePort, &Tensor)>>();
    let bound = plan
        .bind_static(charges, &fixed)
        .map_err(|error| error.to_string())?;
    let runner = GraphRunner::new(plan, charges)?;
    Ok((bound, runner))
}

/// One reusable slot and outputs lease of a sealed token2wav graph.
pub(crate) struct GraphRunner {
    plan: NativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
}

impl GraphRunner {
    fn new(plan: NativeGraphPlan, charges: &Charges) -> Result<Self, String> {
        let slot = plan.new_slot(charges).map_err(|error| error.to_string())?;
        Ok(Self {
            plan,
            slot,
            outputs: None,
        })
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        bound: &BoundNativeGraphPlan,
        result: &WorkflowTensor,
    ) -> Result<Vec<u8>, String> {
        let outputs = match self.outputs.take() {
            Some(outputs) => outputs,
            None => self
                .plan
                .new_outputs(charges)
                .map_err(|error| error.to_string())?,
        };
        let (outputs, completion) = self
            .slot
            .attach(bound.bindings(), outputs)
            .map_err(|error| error.to_string())?
            .submit()
            .map_err(|error| error.to_string())?;
        completion.wait().map_err(|error| error.to_string())?;
        let bytes = outputs
            .exported(result)
            .ok_or_else(|| "a token2wav graph omitted its result".to_owned())?
            .read_to_host()
            .map_err(|error| error.to_string())?;
        self.outputs = Some(outputs.reuse().map_err(|error| error.to_string())?);
        Ok(bytes)
    }

    pub(crate) fn run_two(
        &mut self,
        charges: &Charges,
        bound: &BoundNativeGraphPlan,
        first: &WorkflowTensor,
        second: &WorkflowTensor,
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        let outputs = match self.outputs.take() {
            Some(outputs) => outputs,
            None => self
                .plan
                .new_outputs(charges)
                .map_err(|error| error.to_string())?,
        };
        let (outputs, completion) = self
            .slot
            .attach(bound.bindings(), outputs)
            .map_err(|error| error.to_string())?
            .submit()
            .map_err(|error| error.to_string())?;
        completion.wait().map_err(|error| error.to_string())?;
        let a = outputs
            .exported(first)
            .ok_or_else(|| "a token2wav graph omitted its first result".to_owned())?
            .read_to_host()
            .map_err(|error| error.to_string())?;
        let b = outputs
            .exported(second)
            .ok_or_else(|| "a token2wav graph omitted its second result".to_owned())?
            .read_to_host()
            .map_err(|error| error.to_string())?;
        self.outputs = Some(outputs.reuse().map_err(|error| error.to_string())?);
        Ok((a, b))
    }
}

pub(crate) struct LinearKernel {
    pub(crate) kernel: NativeKernel<audio_linear::Entry>,
}

pub(crate) fn linear_kernel(
    device: &Device,
    outputs: u64,
    inputs: u64,
    bias: bool,
) -> Result<LinearKernel, String> {
    let kernel = prepare(
        device,
        audio_linear::native_entry_with(audio_linear::Elements {
            A: Element::f32(),
            W: Element::f32(),
            B: Element::f32(),
            Y: Element::f32(),
        }),
        &[
            ("N", outputs),
            ("K", inputs),
            ("NB", u64::from(bias)),
            ("NR", 0),
        ],
    )?;
    Ok(LinearKernel { kernel })
}

pub(crate) fn enqueue_linear(
    graph: &mut NativeGraph,
    kernel: &NativeKernel<audio_linear::Entry>,
    x: WorkflowTensorRef<'_>,
    weight: WorkflowTensorRef<'_>,
    bias: WorkflowTensorRef<'_>,
    residual: WorkflowTensorRef<'_>,
    activation: i32,
) -> Result<WorkflowTensor, String> {
    graph
        .enqueue::<audio_linear::Entry>(
            kernel,
            audio_linear::WorkflowArgs {
                x,
                weight,
                bias,
                residual,
                activation: activation.into(),
            },
        )
        .map(|results| results.value)
        .map_err(|error| error.to_string())
}

pub(crate) struct NormKernel {
    pub(crate) kernel: NativeKernel<vision_norm::Entry>,
    pub(crate) width: u64,
}

pub(crate) fn norm_kernel(
    device: &Device,
    rows: u64,
    width: u64,
    affine: bool,
) -> Result<NormKernel, String> {
    let kernel = prepare(
        device,
        vision_norm::native_entry_with(vision_norm::Elements {
            NWE: Element::f32(),
            NBE: Element::f32(),
            Y: Element::f32(),
        }),
        &[
            ("C", rows),
            ("G", 1),
            ("H", width),
            ("NW", u64::from(affine)),
            ("NB", u64::from(affine)),
            ("NO", 0),
        ],
    )?;
    Ok(NormKernel { kernel, width })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_norm(
    graph: &mut NativeGraph,
    kernel: &NativeKernel<vision_norm::Entry>,
    source: WorkflowTensorRef<'_>,
    weight: WorkflowTensorRef<'_>,
    bias: WorkflowTensorRef<'_>,
    order: WorkflowTensorRef<'_>,
    epsilon: f32,
) -> Result<WorkflowTensor, String> {
    graph
        .enqueue::<vision_norm::Entry>(
            kernel,
            vision_norm::WorkflowArgs {
                source,
                weight,
                bias,
                order,
                epsilon: epsilon.into(),
                centered: (1i32).into(),
                interleave: (0i32).into(),
                activation: (0i32).into(),
            },
        )
        .map(|results| results.value)
        .map_err(|error| error.to_string())
}

pub(crate) struct UnaryKernel {
    pub(crate) kernel: NativeKernel<t2w_unary::Entry>,
}

pub(crate) fn unary_kernel(device: &Device, rows: u64, width: u64) -> Result<UnaryKernel, String> {
    let kernel = prepare(
        device,
        t2w_unary::native_entry(),
        &[("M", rows), ("N", width)],
    )?;
    Ok(UnaryKernel { kernel })
}

pub(crate) fn enqueue_unary(
    graph: &mut NativeGraph,
    kernel: &NativeKernel<t2w_unary::Entry>,
    x: WorkflowTensorRef<'_>,
    code: i32,
    alpha: f32,
) -> Result<WorkflowTensor, String> {
    graph
        .enqueue::<t2w_unary::Entry>(
            kernel,
            t2w_unary::WorkflowArgs {
                x,
                code: code.into(),
                alpha: alpha.into(),
            },
        )
        .map(|results| results.value)
        .map_err(|error| error.to_string())
}

pub(crate) type Ports = Vec<(NativePort, Tensor)>;

pub(crate) fn cached_weight(
    graph: &mut NativeGraph,
    ports: &mut Ports,
    bank: &WeightBank,
    cache: &mut HashMap<String, usize>,
    name: &str,
) -> Result<usize, String> {
    if let Some(index) = cache.get(name) {
        return Ok(*index);
    }
    let index = weight_port(graph, ports, bank, name)?;
    cache.insert(name.to_owned(), index);
    Ok(index)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_call(
    graph: &mut NativeGraph,
    ports: &mut Ports,
    bank: &WeightBank,
    cache: &mut HashMap<String, usize>,
    kernel: &NativeKernel<audio_linear::Entry>,
    x: WorkflowTensorRef<'_>,
    weight: &str,
    bias: Option<&str>,
    rows: u64,
    outputs: u64,
    activation: i32,
    charges: &Charges,
) -> Result<WorkflowTensor, String> {
    let weight_index = cached_weight(graph, ports, bank, cache, weight)?;
    let bias_index = match bias {
        Some(name) => cached_weight(graph, ports, bank, cache, name)?,
        None => zero_port(graph, ports, charges, &[0, outputs])?,
    };
    let residual = zero_port(graph, ports, charges, &[0, rows, outputs])?;
    enqueue_linear(
        graph,
        kernel,
        x,
        port_tensor(ports, weight_index),
        port_tensor(ports, bias_index),
        port_tensor(ports, residual),
        activation,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_call(
    graph: &mut NativeGraph,
    ports: &mut Ports,
    bank: &WeightBank,
    cache: &mut HashMap<String, usize>,
    kernel: &NormKernel,
    x: WorkflowTensorRef<'_>,
    weight: Option<&str>,
    bias: Option<&str>,
    rows: u64,
    epsilon: f32,
    charges: &Charges,
) -> Result<WorkflowTensor, String> {
    let width = kernel.width;
    let weight_index = match weight {
        Some(name) => Some(cached_weight(graph, ports, bank, cache, name)?),
        None => None,
    };
    let bias_index = match bias {
        Some(name) => Some(cached_weight(graph, ports, bank, cache, name)?),
        None => None,
    };
    let weight_port = match weight_index {
        Some(index) => index,
        None => empty_port(graph, ports, charges, Element::f32(), &[0, width])?,
    };
    let bias_port = match bias_index {
        Some(index) => index,
        None => empty_port(graph, ports, charges, Element::f32(), &[0, width])?,
    };
    let order = empty_port(graph, ports, charges, Element::i32(), &[0, rows])?;
    enqueue_norm(
        graph,
        &kernel.kernel,
        x,
        port_tensor(ports, weight_port),
        port_tensor(ports, bias_port),
        port_tensor(ports, order),
        epsilon,
    )
}

pub(crate) fn unary_call(
    graph: &mut NativeGraph,
    kernel: &NativeKernel<t2w_unary::Entry>,
    x: WorkflowTensorRef<'_>,
    code: i32,
    alpha: f32,
) -> Result<WorkflowTensor, String> {
    enqueue_unary(graph, kernel, x, code, alpha)
}

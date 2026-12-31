//! Shared TTS graph machinery: kernel preparation, weight ports and runs.

use crate::programs::native_target_graph::block_attn_res::prepare_kernel;
use magnitude_artifacts::gguf::{Encoding, GgufArtifact};
use magnitude_family_contracts::TtsDescription;
use magnitude_kernels::{audio_linear, vision_norm};
use seismic::{
    BoundNativeGraphPlan, Charges, Device, Element, NativeGraph, NativeGraphOutputs,
    NativeGraphPlan, NativeGraphSlot, NativeKernel, NativePort, Tensor, WorkflowTensor,
    WorkflowTensorRef,
};

/// The activation element a TTS description encodes its residuals and matmul
/// inputs in.
pub(crate) fn activation_element(description: &TtsDescription) -> Element {
    match description.activation_dtype {
        magnitude_family_contracts::ActivationDType::F16 => Element::f16(),
        magnitude_family_contracts::ActivationDType::BF16 => Element::bf16(),
    }
}

pub(crate) fn prepare<E: seismic::Entry>(
    device: &Device,
    entry: seismic::BoundEntry<E>,
    statics: &[(&str, u64)],
) -> Result<NativeKernel<E>, String> {
    prepare_kernel(device, entry, statics)
}

fn element_of(encoding: Encoding) -> Result<Element, String> {
    match encoding {
        Encoding::F16 => Ok(Element::f16()),
        Encoding::F32 => Ok(Element::f32()),
        Encoding::BF16 => Ok(Element::bf16()),
        other => Err(format!("unsupported TTS tensor encoding {other:?}")),
    }
}

/// Read one GGUF tensor into a device tensor of `device_extents`, checking
/// its stored shape and source encoding.
pub(crate) fn load_tensor(
    artifact: &GgufArtifact,
    charges: &Charges,
    name: &str,
    stored: &[u64],
    device_extents: &[u64],
    expected: Element,
) -> Result<Tensor, String> {
    let slice = artifact
        .tensor(name)
        .map_err(|error| format!("TTS weight {name:?}: {error}"))?;
    if slice.shape != stored {
        return Err(format!(
            "TTS weight {name:?} has shape {:?}, expected {stored:?}",
            slice.shape
        ));
    }
    let element = element_of(slice.encoding)?;
    if element != expected {
        return Err(format!(
            "TTS weight {name:?} has encoding {:?}, expected {expected:?}",
            slice.encoding
        ));
    }
    let bytes = slice
        .read()
        .map_err(|error| format!("TTS weight {name:?}: {error}"))?;
    Tensor::from_host(charges, expected, device_extents, &bytes)
        .map_err(|error| format!("TTS weight {name:?}: {error}"))
}

/// Push one read-only weight port bound to a device tensor of its bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn weight_port(
    graph: &mut NativeGraph,
    ports: &mut Vec<(seismic::NativePort, Tensor)>,
    artifact: &GgufArtifact,
    charges: &Charges,
    name: &str,
    stored: &[u64],
    device_extents: &[u64],
    expected: Element,
) -> Result<usize, String> {
    let tensor = load_tensor(artifact, charges, name, stored, device_extents, expected)?;
    let port = graph
        .port(expected, device_extents)
        .map_err(|error| error.to_string())?;
    ports.push((port, tensor));
    Ok(ports.len() - 1)
}

/// Push one zero-extent empty tensor port (an absent bias, residual or
/// clamp bound).
pub(crate) fn empty_port(
    graph: &mut NativeGraph,
    ports: &mut Vec<(seismic::NativePort, Tensor)>,
    charges: &Charges,
    element: Element,
    extents: &[u64],
) -> Result<usize, String> {
    let port = graph
        .port(element, extents)
        .map_err(|error| error.to_string())?;
    let tensor = Tensor::zeros(charges, element, extents).map_err(|error| error.to_string())?;
    ports.push((port, tensor));
    Ok(ports.len() - 1)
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
        return Err("a TTS result is not whole F32 words".to_owned());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

pub(crate) fn port_tensor(
    ports: &[(seismic::NativePort, Tensor)],
    index: usize,
) -> WorkflowTensorRef<'_> {
    ports[index].0.tensor().into()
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

/// Seal `graph` and bind every port in `ports` for its runs.
pub(crate) fn seal_and_bind(
    graph: NativeGraph,
    ports: &[(seismic::NativePort, Tensor)],
    charges: &Charges,
) -> Result<(BoundNativeGraphPlan, GraphRunner), String> {
    let plan = graph.seal().map_err(|error| error.to_string())?;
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

/// One reusable slot and output lease of a sealed TTS graph.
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

    /// Run once and read the exported `result`.
    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        bound: &BoundNativeGraphPlan,
        result: &WorkflowTensor,
    ) -> Result<Vec<u8>, String> {
        self.run_with(charges, bound, |outputs| {
            outputs
                .exported(result)
                .ok_or_else(|| "the TTS graph omitted its result".to_owned())?
                .read_to_host()
                .map_err(|error| error.to_string())
        })
    }

    /// Run once and read two exported results.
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
        let a = {
            let tensor = outputs
                .exported(first)
                .ok_or_else(|| "the TTS graph omitted its first result".to_owned())?;
            tensor.read_to_host().map_err(|error| error.to_string())?
        };
        let b = {
            let tensor = outputs
                .exported(second)
                .ok_or_else(|| "the TTS graph omitted its second result".to_owned())?;
            tensor.read_to_host().map_err(|error| error.to_string())?
        };
        self.outputs = Some(outputs.reuse().map_err(|error| error.to_string())?);
        Ok((a, b))
    }

    fn run_with<T>(
        &mut self,
        charges: &Charges,
        bound: &BoundNativeGraphPlan,
        read: impl FnOnce(&NativeGraphOutputs) -> Result<T, String>,
    ) -> Result<T, String> {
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
        let value = read(&outputs)?;
        self.outputs = Some(outputs.reuse().map_err(|error| error.to_string())?);
        Ok(value)
    }
}

pub(crate) fn matrix_port(
    graph: &mut seismic::NativeGraph,
    ports: &mut Vec<(seismic::NativePort, Tensor)>,
    artifact: &GgufArtifact,
    charges: &Charges,
    name: &str,
    shape: &[u64],
) -> Result<usize, String> {
    weight_port(
        graph,
        ports,
        artifact,
        charges,
        name,
        shape,
        shape,
        Element::f16(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn norm(
    graph: &mut seismic::NativeGraph,
    kernel: &seismic::NativeKernel<vision_norm::Entry>,
    hidden: &WorkflowTensor,
    ports: &[(seismic::NativePort, Tensor)],
    weight: usize,
    bias: usize,
    order: usize,
    epsilon: f32,
    hidden_width: u64,
) -> Result<WorkflowTensor, String> {
    let source = hidden.reshape(&[1u64, 1u64, hidden_width]);
    graph
        .enqueue::<vision_norm::Entry>(
            kernel,
            vision_norm::WorkflowArgs {
                source: (&source).into(),
                weight: port_tensor(ports, weight),
                bias: port_tensor(ports, bias),
                order: port_tensor(ports, order),
                epsilon: epsilon.into(),
                centered: (0i32).into(),
                interleave: (0i32).into(),
                activation: (0i32).into(),
            },
        )
        .map(|results| results.value)
        .map_err(|error| error.to_string())
}

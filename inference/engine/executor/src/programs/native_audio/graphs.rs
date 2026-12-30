//! Prepared audio graph families, weight binding and execution.

use super::super::graph::GraphError;
use super::super::graph::draft::Certified;
use super::super::graph::facts::constant;
use super::super::native_constants::{ConstantTensors, distinct_storage_bytes};
use super::super::native_target_graph::{GraphWeights, PlannedWeights};
use super::draft::{AudioGraphPorts, PreparedBindings, audio_graph_draft, planned_program};
use super::numbers::audio_numbers;
use crate::native::AttestedAudio;
use crate::operators::audio::AudioProgram as AudioOps;
use crate::{
    GraphOutputTensor, InvariantError, NativeGraphOutputLease, ResidentAudio, SubmitError,
};
use magnitude_family_contracts::AudioDescription;
use seismic::{Device, NativeGraphFamily, NativeGraphLayout, NativeGraphPlan, Tensor};
use std::collections::HashSet;
use std::rc::Rc;

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "native audio program",
        detail: detail.into(),
    })
}

/// The mel-frame classes a load prepares audio graphs for, up to the
/// position table's capacity.
pub(crate) fn audio_frame_classes(description: &AudioDescription) -> Result<Vec<u64>, String> {
    let max_mel = description
        .stem
        .positions
        .rows()
        .checked_mul(2)
        .ok_or_else(|| "audio position capacity overflows".to_owned())?;
    let classes = magnitude_batching::audio_frame_classes(max_mel as usize)
        .into_iter()
        .filter(|&frames| {
            description.encoder_frames(frames).is_ok_and(|enc| enc > 0)
                && description.output_rows(frames).is_ok_and(|rows| rows > 0)
        })
        .map(|frames| frames as u64)
        .collect::<Vec<_>>();
    if classes.is_empty() {
        return Err("the load admits no audio mel classes".into());
    }
    Ok(classes)
}

struct PreparedAudioGraph {
    mel_frames: u64,
    plan: NativeGraphPlan,
    ports: AudioGraphPorts,
    outputs: NativeGraphFamily,
}

pub struct PreparedAudioGraphs {
    variants: Vec<PreparedAudioGraph>,
    family: NativeGraphFamily,
}

pub(crate) struct BoundAudioGraphs {
    prepared: Rc<PreparedAudioGraphs>,
    variants: Vec<seismic::BoundNativeGraphPlan>,
    constants: Vec<Tensor>,
}

pub(crate) struct AudioGraphUploads<'a> {
    pub mel: &'a [u8],
    pub conv_positions: Vec<&'a [u8]>,
    pub position_indices: &'a [u8],
    pub coordinates: &'a [u8],
    pub spans: &'a [u8],
}

pub(crate) struct AudioGraphResult {
    pub features: GraphOutputTensor,
}

impl PreparedAudioGraphs {
    pub(crate) fn prepare_classes(
        target_device: &Device,
        handles: &AttestedAudio,
        load: &crate::ModelLoadPlan,
        description: &AudioDescription,
        mel_classes: impl IntoIterator<Item = u64>,
    ) -> Result<Self, SubmitError> {
        let _sizing = super::super::graph::sizing::SizingScope::enter_with_device(Some(
            *target_device.properties(),
        ));
        let graph_error = |error: GraphError| invalid(error.to_string());
        let program = planned_program(description, load).map_err(graph_error)?;
        let roles = program
            .ops
            .iter()
            .flat_map(|op| op.operands.weights())
            .collect::<HashSet<_>>();
        let weights = GraphWeights::of(load, |role| roles.contains(&role));
        let weights = constant(weights);
        let bindings = PreparedBindings {
            kernels: &handles.kernels,
            program: &program,
        };
        let metadata = super::draft::ElementsBindings { program: &program };
        let mut variants = Vec::new();
        for mel_frames in mel_classes {
            if variants
                .iter()
                .any(|variant: &PreparedAudioGraph| variant.mel_frames == mel_frames)
            {
                return Err(invalid("audio graph mel class is duplicated"));
            }
            let variant = prepare_variant(
                target_device,
                mel_frames,
                &program,
                &bindings,
                &metadata,
                &weights,
            )?;
            variants.push(variant);
        }
        if variants.is_empty() {
            return Err(invalid("audio graph family has no mel class"));
        }
        let plans = variants
            .iter()
            .map(|variant| variant.plan.clone())
            .collect::<Vec<_>>();
        let family = NativeGraphFamily::new(&plans, 0).map_err(SubmitError::from)?;
        Ok(Self { variants, family })
    }

    pub fn workspace_bytes_max(&self) -> u64 {
        self.family.workspace_bytes()
    }

    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        crate::programs::native_constants::distinct_storage_allocations(
            self.variants
                .iter()
                .flat_map(|variant| variant.ports.constants.iter()),
        )
    }

    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        distinct_storage_bytes(
            self.variants
                .iter()
                .flat_map(|variant| variant.ports.constants.iter()),
        )
    }

    pub fn output_bytes_max(&self) -> u64 {
        self.family.output_bytes()
    }

    pub fn family(&self) -> &NativeGraphFamily {
        &self.family
    }

    pub fn class_families(&self) -> impl Iterator<Item = (u64, &NativeGraphFamily)> {
        self.variants
            .iter()
            .map(|variant| (variant.mel_frames, &variant.outputs))
    }

    pub fn max_runtime_slot_demand(
        &self,
        device: &Device,
    ) -> Result<crate::memory::ClaimDemand, String> {
        let mut max_demand = crate::memory::ClaimDemand::default();
        for variant in &self.variants {
            let family = &variant.outputs;
            let upload_regions = crate::planning::serial_upload_regions(family.upload_bytes());
            let footprint =
                seismic::UploadRegionFootprint::of(&upload_regions, family.mirrors_upload())
                    .ok_or_else(|| "audio runtime upload footprint overflows".to_owned())?;
            let class_graphs = family
                .graphs()
                .held(1)
                .ok_or_else(|| "audio runtime graph census overflows".to_owned())?;
            let graphs = crate::planning::graph_demand(
                device.graph_cost(),
                device.graph_budget(),
                class_graphs,
            )?;
            let device_bytes = family
                .workspace_bytes()
                .checked_add(family.sync_bytes())
                .and_then(|bytes| bytes.checked_add(footprint.device))
                .and_then(|bytes| bytes.checked_add(family.output_bytes()))
                .and_then(|bytes| bytes.checked_add(graphs.device))
                .ok_or_else(|| "audio runtime device demand overflows".to_owned())?;
            let upload_bytes = footprint
                .upload
                .checked_add(graphs.upload)
                .ok_or_else(|| "audio runtime upload demand overflows".to_owned())?;
            max_demand.device = max_demand.device.max(device_bytes);
            max_demand.upload = max_demand.upload.max(upload_bytes);
        }
        Ok(max_demand)
    }

    pub(crate) fn bind_weights(
        self: &Rc<Self>,
        charges: &seismic::Charges,
        resident: &ResidentAudio,
    ) -> Result<BoundAudioGraphs, SubmitError> {
        let mut uploaded = ConstantTensors::new(charges);
        let mut variants = Vec::with_capacity(self.variants.len());
        for variant in &self.variants {
            variants.push(bind_variant_plan(
                variant,
                resident,
                charges,
                &mut uploaded,
            )?);
        }
        Ok(BoundAudioGraphs {
            prepared: self.clone(),
            variants,
            constants: uploaded.into_tensors(),
        })
    }

    pub(crate) fn run(
        &self,
        mel_frames: u64,
        bound: &seismic::BoundNativeGraphPlan,
        slot: &mut seismic::NativeGraphFamilySlot,
        output: &mut NativeGraphOutputLease,
        uploads: AudioGraphUploads<'_>,
    ) -> Result<AudioGraphResult, SubmitError> {
        let variant = self
            .variants
            .iter()
            .find(|variant| variant.mel_frames == mel_frames)
            .ok_or_else(|| invalid("audio graph mel class was not prepared"))?;
        let ports = &variant.ports;
        let bindings = bound.bindings();
        let mut active = slot.activate(&variant.plan).map_err(SubmitError::from)?;
        write_inputs(&mut active, ports, uploads)?;
        let active_output = output
            .activate(&variant.plan)
            .map_err(SubmitError::Invariant)?;
        let active_output = active_output
            .run_outputs(|outputs| {
                active
                    .attach(bindings, outputs)
                    .and_then(super::super::run_graph)
            })
            .map_err(SubmitError::from)?;
        let owner = active_output.publish();
        let features = owner
            .tensor(&ports.features)
            .ok_or_else(|| invalid("audio graph omitted retained features"))?;
        Ok(AudioGraphResult { features })
    }
}

fn prepare_variant<W: PlannedWeights + ?Sized>(
    target_device: &Device,
    mel_frames: u64,
    program: &AudioOps,
    bindings: &PreparedBindings<'_>,
    metadata: &super::draft::ElementsBindings<'_>,
    weights: &W,
) -> Result<PreparedAudioGraph, SubmitError> {
    let graph_error = |error: GraphError| invalid(error.to_string());
    let numbers = constant(audio_numbers(program, mel_frames).map_err(graph_error)?);
    let backend = target_device.backend();
    let build = |draft, class: u64| {
        let numbers = constant(audio_numbers(program, class)?);
        let (draft, ports) = audio_graph_draft(draft, metadata, program, &numbers, weights)?;
        Ok((draft, ports.constants))
    };
    let (layout, _) =
        NativeGraphLayout::certify_group(backend, &[mel_frames], build).map_err(graph_error)?;
    let (graph, ports) = audio_graph_draft(
        target_device.native_graph_with_layout(&layout),
        bindings,
        program,
        &numbers,
        weights,
    )
    .map_err(graph_error)?;
    let plan = graph.seal().map_err(SubmitError::from)?;
    let outputs = NativeGraphFamily::new(&[plan.clone()], 0).map_err(SubmitError::from)?;
    Ok(PreparedAudioGraph {
        mel_frames,
        outputs,
        plan,
        ports,
    })
}

fn bind_variant_plan(
    variant: &PreparedAudioGraph,
    resident: &ResidentAudio,
    charges: &seismic::Charges,
    uploaded: &mut ConstantTensors<'_>,
) -> Result<seismic::BoundNativeGraphPlan, SubmitError> {
    let constants = variant
        .ports
        .constants
        .iter()
        .map(|constant| Ok((constant.port(), uploaded.tensor(constant).map_err(invalid)?)))
        .collect::<Result<Vec<_>, SubmitError>>()?;
    let mut fixed = Vec::with_capacity(variant.ports.weights.len() + constants.len());
    for (role, port) in &variant.ports.weights {
        fixed.push((port, resident.weights.get(*role).map_err(invalid)?.tensor()));
    }
    fixed.extend(constants.iter().map(|(port, tensor)| (*port, tensor)));
    let mut seen = HashSet::new();
    fixed.retain(|(port, _)| seen.insert(port.ordinal()));
    variant
        .plan
        .bind_static(charges, &fixed)
        .map_err(SubmitError::from)
}

fn write_inputs(
    active: &mut seismic::NativeGraphFamilyActive<'_>,
    ports: &AudioGraphPorts,
    uploads: AudioGraphUploads<'_>,
) -> Result<(), SubmitError> {
    for (port, bytes) in [
        (Some(&ports.mel), uploads.mel),
        (Some(&ports.position_indices), uploads.position_indices),
        (Some(&ports.coordinates), uploads.coordinates),
        (Some(&ports.spans), uploads.spans),
    ] {
        if let Some(port) = port {
            active.write_input(port, bytes).map_err(SubmitError::from)?;
        }
    }
    for (port, bytes) in ports.conv_positions.iter().zip(&uploads.conv_positions) {
        active.write_input(port, bytes).map_err(SubmitError::from)?;
    }
    Ok(())
}

impl BoundAudioGraphs {
    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        self.constants.iter().try_fold(0u64, |bytes, tensor| {
            bytes
                .checked_add(tensor.storage_bytes())
                .ok_or("audio graph constant charge overflows")
        })
    }

    pub(crate) fn class(
        &self,
        mel_frames: u64,
    ) -> Result<(&PreparedAudioGraphs, &seismic::BoundNativeGraphPlan), SubmitError> {
        let index = self
            .prepared
            .variants
            .iter()
            .position(|variant| variant.mel_frames == mel_frames)
            .ok_or_else(|| invalid("audio graph mel class was not prepared"))?;
        Ok((&self.prepared, &self.variants[index]))
    }
}

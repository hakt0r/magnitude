//! Building the native audio graph over one mel-frame class.

mod bindings;
mod enqueue;

pub(super) use bindings::{AudioBindings, AudioGraphPorts, ElementsBindings, PreparedBindings};

use super::super::graph::GraphError;
use super::super::graph::draft::GraphDraft;
use super::super::native_constants::GraphConstant;
use super::super::native_target_graph::PlannedWeights;
use super::numbers::AudioNumbers;
use crate::error::PlanError;
use crate::operators::audio::{AudioOperands, AudioProgram as AudioOps, AudioValue, audio_program};
use magnitude_family_contracts::{AudioDescription, WeightKind, WeightRole};
use seismic::{Dim, Element, WorkflowTensor, WorkflowTensorView};
use std::collections::HashMap;

pub(super) fn planned_program(
    description: &AudioDescription,
    load: &crate::ModelLoadPlan,
) -> Result<AudioOps, GraphError> {
    let audio_weights: HashMap<WeightRole, Element> = load
        .weights()
        .filter(|plan| matches!(plan.role.kind, WeightKind::Audio(_)))
        .map(|plan| (plan.role, plan.resident))
        .collect();
    audio_program(description, &|role| {
        audio_weights
            .get(&role)
            .copied()
            .ok_or(PlanError::Topology("an audio weight is not planned"))
    })
    .map_err(|error| error.to_string().into())
}

pub(super) struct Draft<'b, G: GraphDraft, B: AudioBindings<G>, W: PlannedWeights + ?Sized> {
    pub graph: G,
    pub bindings: &'b B,
    pub program: &'b AudioOps,
    pub numbers: &'b AudioNumbers<Dim>,
    pub planned: &'b W,
    pub values: Vec<WorkflowTensor>,
    pub empty_f32: GraphConstant,
    pub empty_i32: GraphConstant,
    pub mel: Option<seismic::NativePort>,
    pub conv_positions: Vec<seismic::NativePort>,
    pub position_indices: Option<seismic::NativePort>,
    pub coordinates: Option<seismic::NativePort>,
    pub spans: Option<seismic::NativePort>,
    pub weights: Vec<(WeightRole, seismic::NativePort)>,
    pub constants: Vec<GraphConstant>,
}

impl<G: GraphDraft, B: AudioBindings<G>, W: PlannedWeights + ?Sized> Draft<'_, G, B, W> {
    pub(super) fn rows(&self, index: usize) -> Dim {
        self.numbers.ops[index].rows.clone()
    }

    pub(super) fn source_rows(&self, index: usize) -> Dim {
        self.numbers.ops[index].source_rows.clone()
    }

    pub(super) fn width(&self, index: usize) -> Dim {
        self.numbers.ops[index].width.clone()
    }

    pub(super) fn weight(
        &mut self,
        role: WeightRole,
        extents: &[Dim],
    ) -> Result<WorkflowTensorView, GraphError> {
        let planned = self.planned.weight(role)?;
        let port = self.graph.port(planned.resident, &planned.shape)?;
        let view = port.tensor().reshape(extents);
        self.weights.push((role, port));
        Ok(view)
    }

    pub(super) fn optional_bias(
        &mut self,
        role: Option<WeightRole>,
        n: &Dim,
    ) -> Result<WorkflowTensorView, GraphError> {
        match role {
            Some(role) => self.weight(role, &[Dim::from(1u64), n.clone()]),
            None => self.empty_f32(&[n.clone()]),
        }
    }

    pub(super) fn empty_f32(&self, extents: &[Dim]) -> Result<WorkflowTensorView, GraphError> {
        self.empty_view(&self.empty_f32, extents)
    }

    pub(super) fn empty_i32(&self, extents: &[Dim]) -> Result<WorkflowTensorView, GraphError> {
        self.empty_view(&self.empty_i32, extents)
    }

    fn empty_view(
        &self,
        constant: &GraphConstant,
        extents: &[Dim],
    ) -> Result<WorkflowTensorView, GraphError> {
        let shape: Vec<Dim> = std::iter::once(Dim::from(0u64))
            .chain(extents.iter().cloned())
            .collect();
        Ok(constant
            .port()
            .tensor()
            .slice_leading(0u64, 0u64)
            .reshape(&shape))
    }

    pub(super) fn value(
        &self,
        value: AudioValue,
        extents: &[Dim],
    ) -> Result<WorkflowTensorView, GraphError> {
        match value {
            AudioValue::Result(index) => self
                .values
                .get(index)
                .map(|value| value.reshape(extents))
                .ok_or_else(|| GraphError::from("an audio operand precedes its producer")),
            AudioValue::Mel => {
                let port = self.mel.as_ref().ok_or_else(|| {
                    GraphError::from("audio mel input is read before it is created")
                })?;
                Ok(port.tensor().reshape(extents))
            }
        }
    }

    pub(super) fn table_rows(&self, table: WeightRole, width: &Dim) -> Result<Dim, GraphError> {
        let values = self
            .planned
            .weight(table)?
            .shape
            .iter()
            .fold(Dim::from(1u64), |values, extent| values * extent);
        if width.is_zero() || !values.rem(width).is_zero() {
            return Err("the audio position table is not whole rows".into());
        }
        Ok(values / width)
    }

    pub(super) fn value_width(&self, value: AudioValue) -> Result<Dim, GraphError> {
        match value {
            AudioValue::Mel => Ok(Dim::from(self.program.mel_channels)),
            AudioValue::Result(index) => self
                .numbers
                .ops
                .get(index)
                .map(|op| op.width.clone())
                .ok_or_else(|| "an audio operand precedes its producer".into()),
        }
    }

    fn enqueue(&mut self, index: usize) -> Result<WorkflowTensor, GraphError> {
        let operands = self.program.ops[index].operands.clone();
        match operands {
            AudioOperands::ConvStem {
                source,
                weight,
                bias,
                activation,
                ..
            } => self.conv(index, source, weight, bias, activation),
            AudioOperands::Norm {
                source,
                weight,
                bias,
                epsilon,
            } => self.norm(index, source, weight, bias, epsilon),
            AudioOperands::Linear {
                x,
                weight,
                bias,
                residual,
                activation,
            } => self.linear(index, x, weight, bias, residual, activation),
            AudioOperands::Attention { query, key, value } => {
                self.attention(index, query, key, value)
            }
            AudioOperands::Pool { source, weight, .. } => self.pool(index, source, weight),
            AudioOperands::Position { source, table } => self.position(index, source, table),
        }
    }
}

pub(super) fn audio_graph_draft<G: GraphDraft, B: AudioBindings<G>, W: PlannedWeights + ?Sized>(
    mut graph: G,
    bindings: &B,
    program: &AudioOps,
    numbers: &AudioNumbers<Dim>,
    planned: &W,
) -> Result<(G, AudioGraphPorts), GraphError> {
    let empty_f32 = GraphConstant::f32_shaped(&mut graph, &[1], &[0.0])?;
    let empty_i32 = GraphConstant::i32_shaped(&mut graph, &[1], &[0])?;
    let constants = vec![empty_f32.clone(), empty_i32.clone()];
    let mut draft = Draft {
        graph,
        bindings,
        program,
        numbers,
        planned,
        values: Vec::with_capacity(program.ops.len()),
        empty_f32,
        empty_i32,
        mel: None,
        conv_positions: Vec::new(),
        position_indices: None,
        coordinates: None,
        spans: None,
        weights: Vec::new(),
        constants,
    };
    for index in 0..program.ops.len() {
        let result = draft.enqueue(index)?;
        draft.values.push(result);
    }
    let features = draft
        .values
        .last()
        .cloned()
        .ok_or("the audio program has no invocation")?;
    draft.graph.export(&features)?;
    let mel = draft.mel.ok_or("audio program reads no mel")?;
    let position_indices = draft
        .position_indices
        .ok_or("audio program reads no position indices")?;
    let coordinates = draft
        .coordinates
        .ok_or("audio program reads no attention coordinates")?;
    let spans = draft
        .spans
        .ok_or("audio program reads no attention spans")?;
    Ok((
        draft.graph,
        AudioGraphPorts {
            mel,
            conv_positions: draft.conv_positions,
            position_indices,
            coordinates,
            spans,
            weights: draft.weights,
            constants: draft.constants,
            features,
        },
    ))
}

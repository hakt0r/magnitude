//! Enqueueing each audio operator into the graph draft.

use super::super::super::GraphError;
use super::Draft;
use crate::operators::audio::AudioValue;
use crate::programs::graph::draft::GraphDraft;
use crate::programs::native_audio::draft::AudioBindings;
use crate::programs::native_target_graph::PlannedWeights;
use magnitude_family_contracts::WeightRole;
use magnitude_kernels::{
    audio_conv1d, audio_linear, audio_position, vision_attention, vision_norm, vision_pool,
};
use seismic::{Dim, WorkflowTensor};

impl<G: GraphDraft, B: AudioBindings<G>, W: PlannedWeights + ?Sized> Draft<'_, G, B, W> {
    pub(super) fn conv(
        &mut self,
        index: usize,
        source: AudioValue,
        weight: WeightRole,
        bias: WeightRole,
        activation: i32,
    ) -> Result<WorkflowTensor, GraphError> {
        let op = self.program.ops[index].clone();
        let c = op
            .kernel
            .dimension("C")
            .ok_or("audio conv kernel has no C dimension")?;
        let h = op
            .kernel
            .dimension("H")
            .ok_or("audio conv kernel has no H dimension")?;
        let k = op
            .kernel
            .dimension("K")
            .ok_or("audio conv kernel has no K dimension")?;
        let (source_rows, rows) = (self.source_rows(index), self.rows(index));
        let dims = [
            ("T", source_rows.clone()),
            ("C", Dim::from(c)),
            ("H", Dim::from(h)),
            ("K", Dim::from(k)),
            ("M", rows.clone()),
        ];
        let binding = self.bindings.conv_stem(index)?;
        if matches!(source, AudioValue::Mel) && self.mel.is_none() {
            self.mel = Some(self.graph.input_for(binding, "input", &dims)?);
        }
        let positions = self.graph.input_for(binding, "positions", &dims)?;
        self.conv_positions.push(positions.clone());
        let input = self.value(source, &[source_rows, Dim::from(c)])?;
        let positions = positions.tensor().reshape(&[rows, Dim::from(k)]);
        let weight = self.weight(weight, &[Dim::from(h), Dim::from(c), Dim::from(k)])?;
        let bias = self.weight(bias, &[Dim::from(h)])?;
        Ok(self
            .graph
            .enqueue::<audio_conv1d::Entry>(
                binding,
                &dims,
                audio_conv1d::WorkflowArgs {
                    input: (&input).into(),
                    weight: (&weight).into(),
                    bias: (&bias).into(),
                    positions: (&positions).into(),
                    activation: activation.into(),
                },
            )?
            .value)
    }

    pub(super) fn norm(
        &mut self,
        index: usize,
        source: AudioValue,
        weight: WeightRole,
        bias: WeightRole,
        epsilon: f32,
    ) -> Result<WorkflowTensor, GraphError> {
        let rows = self.rows(index);
        let width = self.width(index);
        let dims = [
            ("C", rows.clone()),
            ("G", Dim::from(1u64)),
            ("H", width.clone()),
            ("NW", Dim::from(1u64)),
            ("NB", Dim::from(1u64)),
            ("NO", Dim::from(0u64)),
        ];
        let binding = self.bindings.norm(index)?;
        let source = self.value(source, &[rows.clone(), Dim::from(1u64), width.clone()])?;
        let weight = self.weight(weight, &[Dim::from(1u64), width.clone()])?;
        let bias = self.weight(bias, &[Dim::from(1u64), width.clone()])?;
        let order = self.empty_i32(&[rows])?;
        Ok(self
            .graph
            .enqueue::<vision_norm::Entry>(
                binding,
                &dims,
                vision_norm::WorkflowArgs {
                    source: (&source).into(),
                    weight: (&weight).into(),
                    bias: (&bias).into(),
                    order: (&order).into(),
                    epsilon: epsilon.into(),
                    centered: 1.into(),
                    interleave: 0.into(),
                    activation: 0.into(),
                },
            )?
            .value)
    }

    pub(super) fn linear(
        &mut self,
        index: usize,
        x: AudioValue,
        weight: WeightRole,
        bias: Option<WeightRole>,
        residual: Option<AudioValue>,
        activation: i32,
    ) -> Result<WorkflowTensor, GraphError> {
        let rows = self.rows(index);
        let n = self.width(index);
        let k = self.value_width(x)?;
        let dims = [
            ("M", rows.clone()),
            ("N", n.clone()),
            ("K", k.clone()),
            ("NB", Dim::from(u64::from(bias.is_some()))),
            ("NR", Dim::from(u64::from(residual.is_some()))),
        ];
        let binding = self.bindings.linear(index)?;
        let x_view = self.value(x, &[rows.clone(), k.clone()])?;
        let weight_view = self.weight(weight, &[n.clone(), k])?;
        let bias_view = self.optional_bias(bias, &n)?;
        let residual_view = match residual {
            Some(value) => self.value(value, &[Dim::from(1u64), rows.clone(), n.clone()])?,
            None => self.empty_f32(&[rows.clone(), n.clone()])?,
        };
        Ok(self
            .graph
            .enqueue::<audio_linear::Entry>(
                binding,
                &dims,
                audio_linear::WorkflowArgs {
                    x: (&x_view).into(),
                    weight: (&weight_view).into(),
                    bias: (&bias_view).into(),
                    residual: (&residual_view).into(),
                    activation: activation.into(),
                },
            )?
            .value)
    }

    pub(super) fn attention(
        &mut self,
        index: usize,
        query: AudioValue,
        key: AudioValue,
        value: AudioValue,
    ) -> Result<WorkflowTensor, GraphError> {
        let op = self.program.ops[index].clone();
        let heads = op
            .kernel
            .dimension("KV")
            .ok_or("audio attention kernel has no KV dimension")?;
        let quarter = op
            .kernel
            .dimension("P")
            .ok_or("audio attention kernel has no P dimension")?;
        let rows = self.rows(index);
        let width = Dim::from(4 * quarter);
        let dims = [
            ("M", rows.clone()),
            ("KV", Dim::from(heads)),
            ("G", Dim::from(1u64)),
            ("P", Dim::from(quarter)),
            ("NQ", Dim::from(0u64)),
            ("NV", Dim::from(0u64)),
            ("WS", Dim::from(1u64)),
        ];
        let binding = self.bindings.attention(index)?;
        if self.coordinates.is_none() {
            self.coordinates = Some(self.graph.input_for(binding, "coordinates", &dims)?);
        }
        if self.spans.is_none() {
            self.spans = Some(self.graph.input_for(binding, "spans", &dims)?);
        }
        let coordinates = self
            .coordinates
            .as_ref()
            .ok_or("audio attention coordinates missing")?
            .tensor()
            .reshape(&[rows.clone(), Dim::from(2u64)]);
        let spans = self
            .spans
            .as_ref()
            .ok_or("audio attention spans missing")?
            .tensor()
            .reshape(&[Dim::from(1u64), rows.clone(), Dim::from(2u64)]);
        let query = self.value(query, &[rows.clone(), Dim::from(heads), width.clone()])?;
        let key = self.value(key, &[rows.clone(), Dim::from(heads), width.clone()])?;
        let value = self.value(value, &[rows.clone(), Dim::from(heads), width.clone()])?;
        let query_norm = self.empty_f32(&[width.clone()])?;
        let key_norm = self.empty_f32(&[width.clone()])?;
        let value_norm = self.empty_f32(&[width])?;
        Ok(self
            .graph
            .enqueue::<vision_attention::Entry>(
                binding,
                &dims,
                vision_attention::WorkflowArgs {
                    query: (&query).into(),
                    key: (&key).into(),
                    value: (&value).into(),
                    query_norm: (&query_norm).into(),
                    key_norm: (&key_norm).into(),
                    value_norm: (&value_norm).into(),
                    coordinates: (&coordinates).into(),
                    spans: (&spans).into(),
                    log_base: 0.0f32.into(),
                    epsilon: 0.0f32.into(),
                    unit_scale: 0.into(),
                },
            )?
            .value)
    }

    pub(super) fn pool(
        &mut self,
        index: usize,
        source: AudioValue,
        weight: f32,
    ) -> Result<WorkflowTensor, GraphError> {
        let op = self.program.ops[index].clone();
        let g = op
            .kernel
            .dimension("G")
            .ok_or("audio pool kernel has no G dimension")?;
        let rows = self.rows(index);
        let source_rows = self.source_rows(index);
        let width = self.width(index);
        let dims = [
            ("M", rows.clone()),
            ("G", Dim::from(g)),
            ("H", width.clone()),
            ("NS", Dim::from(0u64)),
        ];
        let binding = self.bindings.pool(index)?;
        let slice_end = rows.clone() * Dim::from(g);
        let source = self
            .value(source, &[source_rows, width.clone()])?
            .slice_leading(0u64, slice_end)
            .reshape(&[rows, Dim::from(g), width.clone()]);
        let sb = self.empty_f32(&[width.clone()])?;
        let ss = self.empty_f32(&[width])?;
        Ok(self
            .graph
            .enqueue::<vision_pool::Entry>(
                binding,
                &dims,
                vision_pool::WorkflowArgs {
                    source: (&source).into(),
                    standard_bias: (&sb).into(),
                    standard_scale: (&ss).into(),
                    weight: weight.into(),
                    scale: 1.0f32.into(),
                },
            )?
            .value)
    }

    pub(super) fn position(
        &mut self,
        index: usize,
        source: AudioValue,
        table: WeightRole,
    ) -> Result<WorkflowTensor, GraphError> {
        let rows = self.rows(index);
        let width = self.width(index);
        let l = self.table_rows(table, &width)?;
        let dims = [("M", rows.clone()), ("H", width.clone()), ("L", l.clone())];
        let binding = self.bindings.position(index)?;
        if self.position_indices.is_none() {
            self.position_indices = Some(self.graph.input_for(binding, "indices", &dims)?);
        }
        let indices = self
            .position_indices
            .as_ref()
            .ok_or("audio position indices missing")?
            .tensor()
            .reshape(&[rows.clone()]);
        let source = self.value(source, &[rows, width.clone()])?;
        let table = self.weight(table, &[l, width])?;
        Ok(self
            .graph
            .enqueue::<audio_position::Entry>(
                binding,
                &dims,
                audio_position::WorkflowArgs {
                    source: (&source).into(),
                    table: (&table).into(),
                    indices: (&indices).into(),
                },
            )?
            .value)
    }
}

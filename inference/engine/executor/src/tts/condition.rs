//! The TTS semantic-condition graph and the audio-token embedding graph.

use super::graph::{
    empty_port, enqueue_linear, f32_bytes, f32_values, i32_bytes, port_tensor, prepare,
    seal_and_bind, weight_port, GraphRunner,
};
use magnitude_artifacts::gguf::GgufArtifact;
use magnitude_family_contracts::TtsDescription;
use magnitude_kernels::{audio_linear, embedding_rows, tts_condition_add};
use seismic::{
    BoundNativeGraphPlan, Charges, Device, Element, Tensor, WorkflowTensor, WorkflowTensorRef,
};

pub(crate) struct ConditionGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    hidden: Tensor,
    tokens: Tensor,
    spoken: Tensor,
    result: WorkflowTensor,
    projector_input: usize,
    hidden_width: usize,
    text_vocabulary: u32,
}

pub(crate) struct EmbedGraph {
    bound: BoundNativeGraphPlan,
    runner: GraphRunner,
    tokens: Tensor,
    result: WorkflowTensor,
    hidden_width: usize,
    audio_vocabulary: u32,
}

impl ConditionGraph {
    pub(crate) fn build(
        device: &Device,
        artifact: &GgufArtifact,
        description: &TtsDescription,
        charges: &Charges,
    ) -> Result<Self, String> {
        let hidden = description.hidden;
        let projector_input = description.projector_input;
        let embed_kernel = prepare(
            device,
            embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: Element::f16(),
                A: Element::f16(),
            }),
            &[("D", hidden)],
        )?;
        let mut projector_kernels = Vec::with_capacity(description.projector.len());
        for stage in &description.projector {
            let outputs = stage.weight.shape[0];
            let inputs = stage.weight.shape[1];
            projector_kernels.push(prepare(
                device,
                audio_linear::native_entry_with(audio_linear::Elements {
                    A: Element::f32(),
                    W: Element::f16(),
                    B: Element::f32(),
                    Y: Element::f32(),
                }),
                &[("N", outputs), ("K", inputs), ("NB", 1), ("NR", 0)],
            )?);
        }
        let condition_kernel = prepare(
            device,
            tts_condition_add::native_entry_with(tts_condition_add::Elements { A: Element::f16() }),
            &[("M", 1), ("D", hidden)],
        )?;
        let mut graph = device.native_graph();
        let mut ports = Vec::new();
        let hidden_tensor = Tensor::zeros(charges, Element::f32(), &[1, projector_input])
            .map_err(|error| error.to_string())?;
        let hidden_handle = hidden_tensor.clone();
        let hidden_port = graph
            .port(Element::f32(), &[1, projector_input])
            .map_err(|error| error.to_string())?;
        ports.push((hidden_port, hidden_tensor));
        let tokens_tensor =
            Tensor::zeros(charges, Element::i32(), &[1, 2]).map_err(|error| error.to_string())?;
        let tokens_handle = tokens_tensor.clone();
        let tokens_port = graph
            .port(Element::i32(), &[1, 2])
            .map_err(|error| error.to_string())?;
        ports.push((tokens_port, tokens_tensor));
        let spoken_tensor =
            Tensor::zeros(charges, Element::i32(), &[1]).map_err(|error| error.to_string())?;
        let spoken_handle = spoken_tensor.clone();
        let spoken_port = graph
            .port(Element::i32(), &[1])
            .map_err(|error| error.to_string())?;
        ports.push((spoken_port, spoken_tensor));
        let table = &description.text_embedding;
        let table_index = weight_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &table.name,
            &table.shape,
            &table.shape,
            Element::f16(),
        )?;
        let directory_index = empty_port(&mut graph, &mut ports, charges, Element::i32(), &[0, 1])?;
        let scale_index = empty_port(&mut graph, &mut ports, charges, Element::f32(), &[0])?;
        let rht_index = empty_port(&mut graph, &mut ports, charges, Element::i32(), &[0, 0])?;
        let embed = graph
            .enqueue::<embedding_rows::Entry>(
                &embed_kernel,
                embedding_rows::WorkflowArgs {
                    table: port_tensor(&ports, table_index),
                    tokens: port_tensor(&ports, 1),
                    directory: port_tensor(&ports, directory_index),
                    table_scale: port_tensor(&ports, scale_index),
                    rht: port_tensor(&ports, rht_index),
                    scale: (1.0f32).into(),
                    normalize: (0i32).into(),
                    epsilon: (0.0f32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .r0;
        let mut projected: Option<WorkflowTensor> = None;
        for (index, stage) in description.projector.iter().enumerate() {
            let outputs = stage.weight.shape[0];
            let weight_index = weight_port(
                &mut graph,
                &mut ports,
                artifact,
                charges,
                &stage.weight.name,
                &stage.weight.shape,
                &stage.weight.shape,
                Element::f16(),
            )?;
            let bias = stage
                .bias
                .as_ref()
                .ok_or_else(|| "a TTS semantic projector stage has no bias".to_owned())?;
            let bias_index = weight_port(
                &mut graph,
                &mut ports,
                artifact,
                charges,
                &bias.name,
                &bias.shape,
                &[1, outputs],
                Element::f32(),
            )?;
            let residual_index = empty_port(
                &mut graph,
                &mut ports,
                charges,
                Element::f32(),
                &[0, 1, outputs],
            )?;
            let activation = if index + 1 == description.projector.len() {
                0
            } else {
                6
            };
            let next = {
                let x: WorkflowTensorRef<'_> = match &projected {
                    Some(value) => value.into(),
                    None => port_tensor(&ports, 0),
                };
                enqueue_linear(
                    &mut graph,
                    &projector_kernels[index],
                    x,
                    port_tensor(&ports, weight_index),
                    port_tensor(&ports, bias_index),
                    port_tensor(&ports, residual_index),
                    activation,
                )?
            };
            projected = Some(next);
        }
        let projected = projected
            .ok_or_else(|| "a TTS semantic projector needs at least one stage".to_owned())?;
        let condition = graph
            .enqueue::<tts_condition_add::Entry>(
                &condition_kernel,
                tts_condition_add::WorkflowArgs {
                    projected: (&projected).into(),
                    embeds: (&embed).into(),
                    spoken: port_tensor(&ports, 2),
                    epsilon: (description.condition_epsilon as f32).into(),
                },
            )
            .map_err(|error| error.to_string())?
            .value;
        graph
            .export(&condition)
            .map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
        Ok(Self {
            bound,
            runner,
            hidden: hidden_handle,
            tokens: tokens_handle,
            spoken: spoken_handle,
            result: condition,
            projector_input: projector_input as usize,
            hidden_width: hidden as usize,
            text_vocabulary: description.text_vocabulary as u32,
        })
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        hidden: &[f32],
        token: u32,
        spoken: bool,
    ) -> Result<Vec<f32>, String> {
        if hidden.len() != self.projector_input {
            return Err(format!(
                "a TTS condition hidden row has {} values, expected {}",
                hidden.len(),
                self.projector_input
            ));
        }
        if token >= self.text_vocabulary {
            return Err(format!(
                "TTS condition token {token} is outside the text vocabulary"
            ));
        }
        self.hidden
            .write_from_host(&f32_bytes(hidden))
            .map_err(|error| error.to_string())?;
        self.tokens
            .write_from_host(&i32_bytes(&[token as i32, 0]))
            .map_err(|error| error.to_string())?;
        self.spoken
            .write_from_host(&i32_bytes(&[i32::from(spoken)]))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.result)?;
        let row = f32_values(&bytes)?;
        if row.len() != self.hidden_width {
            return Err("a TTS condition row has the wrong width".to_owned());
        }
        Ok(row)
    }
}

impl EmbedGraph {
    pub(crate) fn build(
        device: &Device,
        artifact: &GgufArtifact,
        description: &TtsDescription,
        charges: &Charges,
    ) -> Result<Self, String> {
        let hidden = description.hidden;
        let embed_kernel = prepare(
            device,
            embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: Element::f16(),
                A: Element::f16(),
            }),
            &[("D", hidden)],
        )?;
        let mut graph = device.native_graph();
        let mut ports = Vec::new();
        let tokens_tensor =
            Tensor::zeros(charges, Element::i32(), &[1, 2]).map_err(|error| error.to_string())?;
        let tokens_handle = tokens_tensor.clone();
        let tokens_port = graph
            .port(Element::i32(), &[1, 2])
            .map_err(|error| error.to_string())?;
        ports.push((tokens_port, tokens_tensor));
        let table = &description.audio_embedding;
        let table_index = weight_port(
            &mut graph,
            &mut ports,
            artifact,
            charges,
            &table.name,
            &table.shape,
            &table.shape,
            Element::f16(),
        )?;
        let directory_index = empty_port(&mut graph, &mut ports, charges, Element::i32(), &[0, 1])?;
        let scale_index = empty_port(&mut graph, &mut ports, charges, Element::f32(), &[0])?;
        let rht_index = empty_port(&mut graph, &mut ports, charges, Element::i32(), &[0, 0])?;
        let embedded = graph
            .enqueue::<embedding_rows::Entry>(
                &embed_kernel,
                embedding_rows::WorkflowArgs {
                    table: port_tensor(&ports, table_index),
                    tokens: port_tensor(&ports, 0),
                    directory: port_tensor(&ports, directory_index),
                    table_scale: port_tensor(&ports, scale_index),
                    rht: port_tensor(&ports, rht_index),
                    scale: (1.0f32).into(),
                    normalize: (0i32).into(),
                    epsilon: (0.0f32).into(),
                },
            )
            .map_err(|error| error.to_string())?;
        graph
            .export(&embedded.r1)
            .map_err(|error| error.to_string())?;
        let (bound, runner) = seal_and_bind(graph, &ports, charges)?;
        Ok(Self {
            bound,
            runner,
            tokens: tokens_handle,
            result: embedded.r1,
            hidden_width: hidden as usize,
            audio_vocabulary: description.audio_vocabulary as u32,
        })
    }

    pub(crate) fn run(&mut self, charges: &Charges, token: u32) -> Result<Vec<f32>, String> {
        if token >= self.audio_vocabulary {
            return Err(format!(
                "TTS audio token {token} is outside the audio vocabulary"
            ));
        }
        self.tokens
            .write_from_host(&i32_bytes(&[token as i32, 0]))
            .map_err(|error| error.to_string())?;
        let bytes = self.runner.run(charges, &self.bound, &self.result)?;
        let row = f32_values(&bytes)?;
        if row.len() != self.hidden_width {
            return Err("a TTS audio embedding has the wrong width".to_owned());
        }
        Ok(row)
    }
}

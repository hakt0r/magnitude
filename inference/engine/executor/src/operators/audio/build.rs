//! Composing the Whisper encoder program from an audio description.

use super::builder::Builder;
use super::{
    AUDIO_ACTIVATION_NONE, AudioEntry, AudioOperands, AudioProgram, AudioValue,
    audio_activation_code, projector_role, role,
};
use crate::error::PlanError;
use magnitude_family_contracts::{
    AudioAttention, AudioBlock, AudioConvSite, AudioDescription, AudioLinear, AudioLinearSite,
    AudioNormSite, AudioWeight, LinearPart, WeightRole, WeightScope,
};
use seismic::Element;

impl Builder<'_> {
    fn attention(
        &mut self,
        query: AudioValue,
        key: AudioValue,
        value: AudioValue,
        attention: &AudioAttention,
        hidden: u64,
    ) -> Result<AudioValue, PlanError> {
        let elements = vec![("A", self.activation)];
        let statics = vec![
            ("KV", attention.heads),
            ("G", 1),
            ("P", attention.width / 4),
            ("NQ", 0),
            ("NV", 0),
            ("WS", 1),
        ];
        let operands = AudioOperands::Attention { query, key, value };
        Ok(self.push(AudioEntry::Attention, elements, statics, hidden, operands))
    }

    fn block(
        &mut self,
        input: AudioValue,
        hidden: u64,
        index: usize,
        block: &AudioBlock,
    ) -> Result<AudioValue, PlanError> {
        let scope = WeightScope::AudioBlock(
            u32::try_from(index)
                .map_err(|_| PlanError::Arithmetic("audio block index exceeds u32"))?,
        );
        let attended = self.self_attention(input, hidden, scope, block)?;
        self.feed_forward(attended, hidden, scope, block)
    }

    fn self_attention(
        &mut self,
        input: AudioValue,
        hidden: u64,
        scope: WeightScope,
        block: &AudioBlock,
    ) -> Result<AudioValue, PlanError> {
        let activation = self.activation;
        let normalized = self.norm(
            input,
            hidden,
            scope,
            AudioNormSite::AttentionInput,
            &block.pre_attn_norm,
            activation,
        )?;
        let attention = &block.attention;
        let query = self.projection(
            normalized,
            hidden,
            &attention.query,
            scope,
            AudioLinearSite::Query,
            activation,
        )?;
        let key = self.projection(
            normalized,
            hidden,
            &attention.key,
            scope,
            AudioLinearSite::Key,
            activation,
        )?;
        let value = self.projection(
            normalized,
            hidden,
            &attention.value,
            scope,
            AudioLinearSite::Value,
            activation,
        )?;
        let attended = self.attention(query, key, value, attention, hidden)?;
        self.linear(
            attended,
            hidden,
            &attention.output,
            scope,
            AudioLinearSite::AttentionOutput,
            Element::f32(),
            AUDIO_ACTIVATION_NONE,
            Some(input),
        )
    }

    fn projection(
        &mut self,
        x: AudioValue,
        inputs: u64,
        linear: &AudioLinear,
        scope: WeightScope,
        site: AudioLinearSite,
        output: Element,
    ) -> Result<AudioValue, PlanError> {
        self.linear(
            x,
            inputs,
            linear,
            scope,
            site,
            output,
            AUDIO_ACTIVATION_NONE,
            None,
        )
    }

    fn feed_forward(
        &mut self,
        input: AudioValue,
        hidden: u64,
        scope: WeightScope,
        block: &AudioBlock,
    ) -> Result<AudioValue, PlanError> {
        let activation = self.activation;
        let normalized = self.norm(
            input,
            hidden,
            scope,
            AudioNormSite::FeedForwardInput,
            &block.pre_ffn_norm,
            activation,
        )?;
        let feed_forward = &block.feed_forward;
        let intermediate = feed_forward.up.outputs();
        let up = self.linear(
            normalized,
            hidden,
            &feed_forward.up,
            scope,
            AudioLinearSite::Up,
            activation,
            audio_activation_code(feed_forward.activation),
            None,
        )?;
        self.linear(
            up,
            intermediate,
            &feed_forward.down,
            scope,
            AudioLinearSite::Down,
            Element::f32(),
            AUDIO_ACTIVATION_NONE,
            Some(input),
        )
    }

    fn projector(
        &mut self,
        mut x: AudioValue,
        mut width: u64,
        projector: &[AudioLinear],
        activation: i32,
    ) -> Result<AudioValue, PlanError> {
        let last = projector.len().checked_sub(1).ok_or(PlanError::Topology(
            "an audio projector needs at least one stage",
        ))?;
        for (index, linear) in projector.iter().enumerate() {
            let stage = u32::try_from(index)
                .map_err(|_| PlanError::Arithmetic("audio projector stage exceeds u32"))?;
            let terminal = index == last;
            let output = if terminal {
                Element::f32()
            } else {
                self.activation
            };
            x = self.projector_stage(x, width, linear, stage, output, terminal, activation)?;
            width = linear.outputs();
        }
        Ok(x)
    }

    fn projector_stage(
        &mut self,
        x: AudioValue,
        width: u64,
        linear: &AudioLinear,
        stage: u32,
        output: Element,
        terminal: bool,
        activation: i32,
    ) -> Result<AudioValue, PlanError> {
        let weight = projector_role(stage, LinearPart::Weight);
        let bias = linear
            .bias
            .as_ref()
            .map(|_| projector_role(stage, LinearPart::Bias));
        let elements = vec![
            ("A", self.activation),
            ("W", (self.element)(weight)?),
            ("B", self.bias_element(bias)?),
            ("Y", output),
        ];
        let outputs = linear.outputs();
        let statics = vec![
            ("N", outputs),
            ("K", width),
            ("NB", u64::from(bias.is_some())),
            ("NR", 0),
        ];
        let operands = AudioOperands::Linear {
            x,
            weight,
            bias,
            residual: None,
            activation: if terminal {
                AUDIO_ACTIVATION_NONE
            } else {
                activation
            },
        };
        Ok(self.push(AudioEntry::Linear, elements, statics, outputs, operands))
    }

    fn position(&mut self, source: AudioValue, hidden: u64) -> Result<AudioValue, PlanError> {
        let table = role(WeightScope::AudioStem, AudioWeight::Position);
        let elements = vec![("PE", (self.element)(table)?)];
        let operands = AudioOperands::Position { source, table };
        Ok(self.push(
            AudioEntry::Position,
            elements,
            vec![("H", hidden)],
            hidden,
            operands,
        ))
    }

    fn pool(&mut self, source: AudioValue, description: &AudioDescription) -> AudioValue {
        let pool = &description.tail.pool;
        let statics = vec![
            ("G", pool.kernel_size),
            ("H", description.output_hidden),
            ("NS", 0),
        ];
        let elements = vec![("SB", Element::f32()), ("SS", Element::f32())];
        let operands = AudioOperands::Pool {
            source,
            weight: 1.0 / pool.kernel_size as f32,
            stride: pool.stride,
        };
        self.push(
            AudioEntry::Pool,
            elements,
            statics,
            description.output_hidden,
            operands,
        )
    }
}

pub fn audio_program(
    description: &AudioDescription,
    element: &dyn Fn(WeightRole) -> Result<Element, PlanError>,
) -> Result<AudioProgram, PlanError> {
    let activation_element = Element::dense(crate::planning::activation_dtype(
        description.activation_dtype,
    ));
    let mut builder = Builder {
        element,
        activation: activation_element,
        ops: Vec::new(),
    };
    let stem = &description.stem;
    let conv1 = builder.conv(
        AudioValue::Mel,
        AudioConvSite::Stem1,
        &stem.conv1,
        description.hidden,
        description.preprocessing.n_mel,
    )?;
    let conv2 = builder.conv(
        conv1,
        AudioConvSite::Stem2,
        &stem.conv2,
        description.hidden,
        description.hidden,
    )?;
    let mut hidden = builder.position(conv2, description.hidden)?;
    for (index, block) in description.blocks.iter().enumerate() {
        hidden = builder.block(hidden, description.hidden, index, block)?;
    }
    hidden = builder.norm(
        hidden,
        description.hidden,
        WeightScope::Audio,
        AudioNormSite::Post,
        &description.tail.post_norm,
        activation_element,
    )?;
    let activation = audio_activation_code(description.tail.projector_activation);
    hidden = builder.projector(
        hidden,
        description.hidden,
        &description.tail.projector,
        activation,
    )?;
    builder.pool(hidden, description);
    Ok(AudioProgram {
        ops: builder.ops,
        mel_channels: description.preprocessing.n_mel,
    })
}

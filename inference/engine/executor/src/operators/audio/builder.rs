//! The audio program builder: operators appended in execution order.

use super::{
    AudioEntry, AudioKernel, AudioOp, AudioOperands, AudioValue, audio_activation_code, conv_role,
    linear_role, norm_role,
};
use crate::error::PlanError;
use magnitude_family_contracts::{
    AudioConv1d, AudioConvPart, AudioConvSite, AudioLinear, AudioLinearSite, AudioNorm,
    AudioNormSite, LinearPart, NormPart, WeightRole, WeightScope,
};
use seismic::Element;

pub(super) struct Builder<'a> {
    pub element: &'a dyn Fn(WeightRole) -> Result<Element, PlanError>,
    pub activation: Element,
    pub ops: Vec<AudioOp>,
}

impl Builder<'_> {
    pub(super) fn push(
        &mut self,
        entry: AudioEntry,
        elements: Vec<(&'static str, Element)>,
        statics: Vec<(&'static str, u64)>,
        width: u64,
        operands: AudioOperands,
    ) -> AudioValue {
        self.ops.push(AudioOp {
            kernel: AudioKernel {
                entry,
                elements,
                statics,
            },
            width,
            operands,
        });
        AudioValue::Result(self.ops.len() - 1)
    }

    pub(super) fn conv(
        &mut self,
        source: AudioValue,
        site: AudioConvSite,
        conv: &AudioConv1d,
        width: u64,
        channels: u64,
    ) -> Result<AudioValue, PlanError> {
        let weight = conv_role(site, AudioConvPart::Weight);
        let bias = conv_role(site, AudioConvPart::Bias);
        let elements = vec![("W", (self.element)(weight)?), ("B", (self.element)(bias)?)];
        let statics = vec![("C", channels), ("H", width), ("K", conv.kernel())];
        let operands = AudioOperands::ConvStem {
            source,
            weight,
            bias,
            stride: conv.stride,
            padding: conv.padding,
            activation: audio_activation_code(conv.activation),
        };
        Ok(self.push(AudioEntry::ConvStem, elements, statics, width, operands))
    }

    pub(super) fn norm(
        &mut self,
        source: AudioValue,
        hidden: u64,
        scope: WeightScope,
        site: AudioNormSite,
        norm: &AudioNorm,
        output: Element,
    ) -> Result<AudioValue, PlanError> {
        let weight = norm_role(scope, site, NormPart::Weight);
        let bias = norm_role(scope, site, NormPart::Bias);
        let elements = vec![
            ("NWE", (self.element)(weight)?),
            ("NBE", (self.element)(bias)?),
            ("Y", output),
        ];
        let statics = vec![("G", 1), ("H", hidden), ("NW", 1), ("NB", 1), ("NO", 0)];
        let operands = AudioOperands::Norm {
            source,
            weight,
            bias,
            epsilon: norm.epsilon as f32,
        };
        Ok(self.push(AudioEntry::Norm, elements, statics, hidden, operands))
    }

    pub(super) fn linear(
        &mut self,
        x: AudioValue,
        inputs: u64,
        linear: &AudioLinear,
        scope: WeightScope,
        site: AudioLinearSite,
        output: Element,
        activation: i32,
        residual: Option<AudioValue>,
    ) -> Result<AudioValue, PlanError> {
        let weight = linear_role(scope, site, LinearPart::Weight);
        let bias = linear
            .bias
            .as_ref()
            .map(|_| linear_role(scope, site, LinearPart::Bias));
        let weight_element = (self.element)(weight)?;
        let bias_element = self.bias_element(bias)?;
        let outputs = linear.outputs();
        let elements = vec![
            ("A", self.activation),
            ("W", weight_element),
            ("B", bias_element),
            ("Y", output),
        ];
        let statics = vec![
            ("N", outputs),
            ("K", inputs),
            ("NB", u64::from(bias.is_some())),
            ("NR", u64::from(residual.is_some())),
        ];
        let operands = AudioOperands::Linear {
            x,
            weight,
            bias,
            residual,
            activation,
        };
        Ok(self.push(AudioEntry::Linear, elements, statics, outputs, operands))
    }

    pub(super) fn bias_element(&self, bias: Option<WeightRole>) -> Result<Element, PlanError> {
        match bias {
            Some(role) => (self.element)(role),
            None => Ok(Element::f32()),
        }
    }
}

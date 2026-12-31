//! Binding each audio operator to its prepared native kernel.

use super::super::super::graph::GraphError;
use super::super::super::graph::draft::{ElementBoundDraft, GraphDraft};
use super::super::super::native_constants::GraphConstant;
use crate::native::AudioKernels;
use crate::operators::audio::{AudioKernel, AudioProgram as AudioOps};
use magnitude_family_contracts::WeightRole;
use magnitude_kernels::{
    audio_conv1d, audio_linear, audio_position, vision_attention, vision_norm, vision_pool,
};
use seismic::{Element, NativeGraph, NativeKernel, NativePort, WorkflowTensor};
use std::collections::HashMap;

pub(in crate::programs::native_audio) trait AudioBindings<G: GraphDraft> {
    fn conv_stem(&self, index: usize) -> Result<G::Binding<'_, audio_conv1d::Entry>, GraphError>;
    fn norm(&self, index: usize) -> Result<G::Binding<'_, vision_norm::Entry>, GraphError>;
    fn linear(&self, index: usize) -> Result<G::Binding<'_, audio_linear::Entry>, GraphError>;
    fn attention(
        &self,
        index: usize,
    ) -> Result<G::Binding<'_, vision_attention::Entry>, GraphError>;
    fn pool(&self, index: usize) -> Result<G::Binding<'_, vision_pool::Entry>, GraphError>;
    fn position(&self, index: usize) -> Result<G::Binding<'_, audio_position::Entry>, GraphError>;
}

pub(crate) struct PreparedBindings<'a> {
    pub kernels: &'a AudioKernels,
    pub program: &'a AudioOps,
}

impl PreparedBindings<'_> {
    fn kernel(&self, index: usize) -> Result<&AudioKernel, GraphError> {
        self.program
            .ops
            .get(index)
            .map(|op| &op.kernel)
            .ok_or_else(|| "an audio invocation is out of its program".into())
    }
}

fn prepared<'a, K>(
    kernels: &'a HashMap<AudioKernel, K>,
    kernel: &AudioKernel,
) -> Result<&'a K, GraphError> {
    kernels
        .get(kernel)
        .ok_or_else(|| format!("audio kernel {kernel:?} was not prepared").into())
}

impl AudioBindings<NativeGraph> for PreparedBindings<'_> {
    fn conv_stem(&self, index: usize) -> Result<&NativeKernel<audio_conv1d::Entry>, GraphError> {
        prepared(&self.kernels.conv_stem, self.kernel(index)?)
    }
    fn norm(&self, index: usize) -> Result<&NativeKernel<vision_norm::Entry>, GraphError> {
        prepared(&self.kernels.norm, self.kernel(index)?)
    }
    fn linear(&self, index: usize) -> Result<&NativeKernel<audio_linear::Entry>, GraphError> {
        prepared(&self.kernels.linear, self.kernel(index)?)
    }
    fn attention(
        &self,
        index: usize,
    ) -> Result<&NativeKernel<vision_attention::Entry>, GraphError> {
        prepared(&self.kernels.attention, self.kernel(index)?)
    }
    fn pool(&self, index: usize) -> Result<&NativeKernel<vision_pool::Entry>, GraphError> {
        prepared(&self.kernels.pool, self.kernel(index)?)
    }
    fn position(&self, index: usize) -> Result<&NativeKernel<audio_position::Entry>, GraphError> {
        prepared(&self.kernels.position, self.kernel(index)?)
    }
}

pub(crate) struct ElementsBindings<'a> {
    pub program: &'a AudioOps,
}

impl ElementsBindings<'_> {
    fn elements(&self, index: usize) -> Result<&[(&'static str, Element)], GraphError> {
        self.program
            .ops
            .get(index)
            .map(|op| op.kernel.elements.as_slice())
            .ok_or_else(|| "an audio invocation is out of its program".into())
    }
}

impl<G: ElementBoundDraft> AudioBindings<G> for ElementsBindings<'_> {
    fn conv_stem(&self, index: usize) -> Result<G::Binding<'_, audio_conv1d::Entry>, GraphError> {
        Ok(G::bind(self.elements(index)?))
    }
    fn norm(&self, index: usize) -> Result<G::Binding<'_, vision_norm::Entry>, GraphError> {
        Ok(G::bind(self.elements(index)?))
    }
    fn linear(&self, index: usize) -> Result<G::Binding<'_, audio_linear::Entry>, GraphError> {
        Ok(G::bind(self.elements(index)?))
    }
    fn attention(
        &self,
        index: usize,
    ) -> Result<G::Binding<'_, vision_attention::Entry>, GraphError> {
        Ok(G::bind(self.elements(index)?))
    }
    fn pool(&self, index: usize) -> Result<G::Binding<'_, vision_pool::Entry>, GraphError> {
        Ok(G::bind(self.elements(index)?))
    }
    fn position(&self, index: usize) -> Result<G::Binding<'_, audio_position::Entry>, GraphError> {
        Ok(G::bind(self.elements(index)?))
    }
}

pub(crate) struct AudioGraphPorts {
    pub mel: NativePort,
    pub conv_positions: Vec<NativePort>,
    pub position_indices: NativePort,
    pub coordinates: NativePort,
    pub spans: NativePort,
    pub weights: Vec<(WeightRole, NativePort)>,
    pub constants: Vec<GraphConstant>,
    pub features: WorkflowTensor,
}

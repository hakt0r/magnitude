use crate::{AudioEntry, AudioKernel, CatalogFailure};
use magnitude_kernels::{
    audio_conv1d, audio_linear, audio_position, vision_attention, vision_norm, vision_pool,
};
use seismic::{Element, NativeKernel};
use std::collections::HashMap;

pub(super) fn element(
    entry: &'static str,
    kernel: &AudioKernel,
    name: &str,
) -> Result<Element, CatalogFailure> {
    kernel
        .elements
        .iter()
        .find(|(bound, _)| *bound == name)
        .map(|(_, element)| *element)
        .ok_or_else(|| CatalogFailure::Preparation {
            entry,
            bindings: format!("{kernel:?}"),
            outcome: format!("the audio kernel binds no element {name}"),
        })
}

#[derive(Clone, Debug, Default)]
pub struct AudioKernels {
    pub(crate) conv_stem: HashMap<AudioKernel, NativeKernel<audio_conv1d::Entry>>,
    pub(crate) norm: HashMap<AudioKernel, NativeKernel<vision_norm::Entry>>,
    pub(crate) linear: HashMap<AudioKernel, NativeKernel<audio_linear::Entry>>,
    pub(crate) attention: HashMap<AudioKernel, NativeKernel<vision_attention::Entry>>,
    pub(crate) pool: HashMap<AudioKernel, NativeKernel<vision_pool::Entry>>,
    pub(crate) position: HashMap<AudioKernel, NativeKernel<audio_position::Entry>>,
}

impl AudioKernels {
    pub(crate) fn contains(&self, kernel: &AudioKernel) -> bool {
        match kernel.entry {
            AudioEntry::ConvStem => self.conv_stem.contains_key(kernel),
            AudioEntry::Norm => self.norm.contains_key(kernel),
            AudioEntry::Linear => self.linear.contains_key(kernel),
            AudioEntry::Attention => self.attention.contains_key(kernel),
            AudioEntry::Pool => self.pool.contains_key(kernel),
            AudioEntry::Position => self.position.contains_key(kernel),
        }
    }
}

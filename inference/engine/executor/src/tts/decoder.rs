//! The TTS Llama decoder graph: one row per run, KV and positions persistent.

use super::graph::{f32_bytes, f32_values, i32_bytes, GraphRunner};
use magnitude_artifacts::gguf::GgufArtifact;
use magnitude_family_contracts::TtsDescription;
use seismic::{BoundNativeGraphPlan, Charges, Tensor, WorkflowTensor};

pub(crate) struct DecoderGraph {
    pub(crate) bound: BoundNativeGraphPlan,
    pub(crate) runner: GraphRunner,
    pub(crate) x: Tensor,
    pub(crate) positions: Tensor,
    pub(crate) logits: WorkflowTensor,
    pub(crate) hidden: WorkflowTensor,
    pub(crate) hidden_width: usize,
    pub(crate) audio_vocabulary: usize,
}

impl DecoderGraph {
    pub(crate) fn build(
        device: &seismic::Device,
        artifact: &GgufArtifact,
        description: &TtsDescription,
        charges: &Charges,
    ) -> Result<Self, String> {
        super::decoder_build::build(device, artifact, description, charges)
    }

    pub(crate) fn run(
        &mut self,
        charges: &Charges,
        x: &[f32],
        position: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if x.len() != self.hidden_width {
            return Err(format!(
                "a TTS decoder row has {} values, expected {}",
                x.len(),
                self.hidden_width
            ));
        }
        self.x
            .write_from_host(&f32_bytes(x))
            .map_err(|error| error.to_string())?;
        self.positions
            .write_from_host(&i32_bytes(&[position as i32]))
            .map_err(|error| error.to_string())?;
        let (logits, hidden) =
            self.runner
                .run_two(charges, &self.bound, &self.logits, &self.hidden)?;
        let logits = f32_values(&logits)?;
        if logits.len() != self.audio_vocabulary {
            return Err("a TTS logit row has the wrong width".to_owned());
        }
        let hidden = f32_values(&hidden)?;
        if hidden.len() != self.hidden_width {
            return Err("a TTS hidden row has the wrong width".to_owned());
        }
        Ok((logits, hidden))
    }
}

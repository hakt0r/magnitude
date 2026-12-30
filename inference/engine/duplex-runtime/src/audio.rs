//! Streaming mel preprocessing and prepared audio units for one duplex session.

use magnitude_artifacts::StreamingMel;
use magnitude_artifacts::media::{DType, PreparedTensor};
use magnitude_family_contracts::{
    AudioContextMeta, ModelDefinition, PreparedAudioInput,
};

use crate::error::{Error, Result};

pub(crate) struct AudioFrontend {
    definition: ModelDefinition,
    mel: StreamingMel,
}

impl AudioFrontend {
    pub fn new(definition: &ModelDefinition) -> Result<Option<Self>> {
        let Some(audio) = definition.audio.as_deref() else {
            return Ok(None);
        };
        let config = audio
            .audio_processor_config()
            .map_err(|error| Error::config(error.to_string()))?;
        let mel = StreamingMel::new(config).map_err(Error::config)?;
        Ok(Some(Self {
            definition: definition.clone(),
            mel,
        }))
    }

    pub fn prepare(&mut self, pcm: &[f32]) -> Result<PreparedAudioInput> {
        if pcm.is_empty() {
            return Err(Error::config("audio unit carries no samples"));
        }
        let output = self.mel.push(pcm).map_err(Error::config)?;
        let frames = output.mel.frames();
        if frames == 0 {
            return Err(Error::config("audio unit emitted no mel frames"));
        }
        let tensor = PreparedTensor::new(
            "mel".into(),
            DType::F32,
            vec![output.mel.n_mel(), frames],
            mel_bytes(&output.mel),
        )
        .map_err(Error::config)?;
        let context = AudioContextMeta::new(
            output.prefix_frames as u32,
            output.suffix_frames as u32,
            None,
        )
        .map_err(|error| Error::config(error.to_string()))?;
        PreparedAudioInput::new(
            &self.definition,
            tensor,
            frames,
            output.position_offset as u32,
            context,
        )
        .map_err(|error| Error::config(error.to_string()))
    }
}

fn mel_bytes(mel: &magnitude_artifacts::Mel) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(mel.data().len() * 4);
    for value in mel.data() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

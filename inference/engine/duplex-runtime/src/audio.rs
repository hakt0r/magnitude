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
    /// Streaming-mel row at which the current audio-position epoch started.
    /// The encoder's position table has 1500 rows; like the reference
    /// streaming encoder, a window that would reach its end restarts the
    /// position at row 0.
    position_origin: usize,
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
            position_origin: 0,
        }))
    }

    pub fn chunk_size(&self) -> usize {
        self.mel.chunk_size()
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
        let description = self
            .definition
            .audio
            .as_deref()
            .ok_or_else(|| Error::config("audio definition is absent"))?;
        let encoder_rows = description
            .encoder_frames(frames)
            .map_err(|error| Error::config(error.to_string()))?;
        let position_rows = usize::try_from(description.stem.positions.rows())
            .map_err(|_| Error::config("audio position table exceeds the host"))?;
        let absolute = output.position_offset;
        let mut offset = absolute.saturating_sub(self.position_origin);
        if offset.saturating_add(encoder_rows) >= position_rows {
            self.position_origin = absolute;
            offset = 0;
        }
        let position_offset = u32::try_from(offset)
            .map_err(|_| Error::config("audio position offset exceeds u32"))?;
        PreparedAudioInput::new(
            &self.definition,
            tensor,
            frames,
            position_offset,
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

//! Prepared audio input values and content identity.

use crate::{inputs::InputPreparationError, ModelDefinition};
use magnitude_artifacts::media::{DType, PreparedTensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Streaming context carried by one prepared audio clip.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioContextMeta {
    pub(crate) prefix_frames: u32,
    pub(crate) suffix_frames: u32,
    pub(crate) window_frames: Option<u32>,
}

impl AudioContextMeta {
    pub fn new(
        prefix_frames: u32,
        suffix_frames: u32,
        window_frames: Option<u32>,
    ) -> Result<Self, InputPreparationError> {
        if window_frames == Some(0) {
            return Err(InputPreparationError::AudioGeometry);
        }
        Ok(Self {
            prefix_frames,
            suffix_frames,
            window_frames,
        })
    }

    pub fn prefix_frames(&self) -> u32 {
        self.prefix_frames
    }

    pub fn suffix_frames(&self) -> u32 {
        self.suffix_frames
    }

    pub fn window_frames(&self) -> Option<u32> {
        self.window_frames
    }
}

/// One audio clip's encoder input: its mel rows and streaming context. Which
/// clip it is (its content identity) is the key it is held under in
/// [`PreparedModelInput`](crate::PreparedModelInput).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedAudioInput {
    pub(crate) mel: PreparedTensor,
    pub(crate) valid_frames: usize,
    pub(crate) position_offset: u32,
    pub(crate) streaming: AudioContextMeta,
}

impl PreparedAudioInput {
    pub fn new(
        definition: &ModelDefinition,
        mel: PreparedTensor,
        valid_frames: usize,
        position_offset: u32,
        streaming: AudioContextMeta,
    ) -> Result<Self, InputPreparationError> {
        let audio = definition
            .audio
            .as_ref()
            .ok_or(InputPreparationError::UnsupportedMedia)?;
        let n_mel = usize::try_from(audio.preprocessing.n_mel)
            .map_err(|_| InputPreparationError::AudioGeometry)?;
        if valid_frames == 0
            || mel.dtype() != DType::F32
            || mel.shape().len() != 2
            || mel.shape()[0] != n_mel
            || mel.shape()[1] != valid_frames
            || mel.data().chunks_exact(4).any(|bytes| {
                !f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).is_finite()
            })
        {
            return Err(InputPreparationError::AudioGeometry);
        }
        let encoder = audio
            .encoder_frames(valid_frames)
            .map_err(|_| InputPreparationError::AudioGeometry)?;
        if encoder == 0
            || u64::from(position_offset)
                .checked_add(encoder as u64)
                .is_none_or(|end| end > audio.stem.positions.rows())
        {
            return Err(InputPreparationError::AudioGeometry);
        }
        let prefix = streaming.prefix_frames() as usize;
        let suffix = streaming.suffix_frames() as usize;
        if prefix > valid_frames
            || suffix > valid_frames
            || prefix
                .checked_add(suffix)
                .is_none_or(|total| total > valid_frames)
            || streaming
                .window_frames()
                .is_some_and(|window| window as usize > valid_frames)
        {
            return Err(InputPreparationError::AudioGeometry);
        }
        let rows = audio
            .output_rows(valid_frames)
            .map_err(|_| InputPreparationError::AudioGeometry)?;
        if rows == 0 {
            return Err(InputPreparationError::AudioGeometry);
        }
        Ok(Self {
            mel,
            valid_frames,
            position_offset,
            streaming,
        })
    }

    pub fn mel(&self) -> &PreparedTensor {
        &self.mel
    }

    pub fn valid_frames(&self) -> usize {
        self.valid_frames
    }

    pub fn position_offset(&self) -> u32 {
        self.position_offset
    }

    pub fn streaming(&self) -> &AudioContextMeta {
        &self.streaming
    }
}

/// The content identity of one audio clip: its processor, mel rows, valid
/// frame count and streaming context.
pub fn audio_clip_identity(
    processor: &str,
    mel: &PreparedTensor,
    valid_frames: usize,
    position_offset: u32,
    streaming: &AudioContextMeta,
) -> String {
    let mut digest = Sha256::new();
    digest.update((processor.len() as u64).to_le_bytes());
    digest.update(processor.as_bytes());
    let dtype = format!("{:?}", mel.dtype());
    digest.update((dtype.len() as u64).to_le_bytes());
    digest.update(dtype.as_bytes());
    digest.update((mel.shape().len() as u64).to_le_bytes());
    for extent in mel.shape() {
        digest.update((*extent as u64).to_le_bytes());
    }
    digest.update((valid_frames as i64).to_le_bytes());
    digest.update(position_offset.to_le_bytes());
    digest.update(streaming.prefix_frames().to_le_bytes());
    digest.update(streaming.suffix_frames().to_le_bytes());
    match streaming.window_frames() {
        Some(window) => {
            digest.update([1]);
            digest.update(window.to_le_bytes());
        }
        None => digest.update([0]),
    }
    digest.update((mel.data().len() as u64).to_le_bytes());
    digest.update(mel.data());
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

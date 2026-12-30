//! One prepared audio unit and its planned physical mel-frame class.

use crate::{PREFILL_ROW_QUANTUM, SMALL_CLASS_ROWS};
use magnitude_family_contracts::PreparedAudioInput;
use std::fmt;

/// The mel-frame class a clip of `frames` mel columns encodes in: the
/// launch row ladder (the next power of two up to [`SMALL_CLASS_ROWS`],
/// otherwise the next multiple of [`PREFILL_ROW_QUANTUM`]). `None` for
/// zero frames or if the rounded class would overflow `usize`.
pub const fn audio_frame_class(frames: usize) -> Option<usize> {
    if frames == 0 {
        return None;
    }
    if frames <= SMALL_CLASS_ROWS {
        return Some(frames.next_power_of_two());
    }
    frames
        .div_ceil(PREFILL_ROW_QUANTUM)
        .checked_mul(PREFILL_ROW_QUANTUM)
}

/// Every mel-frame class of clips of at most `limit` frames, in ascending
/// order.
pub fn audio_frame_classes(limit: usize) -> Vec<usize> {
    let Some(last) = audio_frame_class(limit) else {
        return Vec::new();
    };
    std::iter::successors(Some(1usize), |&frames| {
        frames
            .checked_add(1)
            .and_then(audio_frame_class)
            .filter(|&next| next <= last)
    })
    .collect()
}

#[derive(Clone, Debug)]
pub struct ValidatedAudioBatch {
    input: PreparedAudioInput,
    class_frames: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioBatchError {
    pub required_frames: usize,
    pub available_frames: usize,
}

impl fmt::Display for AudioBatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "audio needs {} mel frames but its class has {}",
            self.required_frames, self.available_frames
        )
    }
}

impl std::error::Error for AudioBatchError {}

impl ValidatedAudioBatch {
    pub fn new(input: PreparedAudioInput, class_frames: usize) -> Result<Self, AudioBatchError> {
        let frames = input.valid_frames();
        if frames == 0 || frames > class_frames {
            return Err(AudioBatchError {
                required_frames: frames,
                available_frames: class_frames,
            });
        }
        Ok(Self {
            input,
            class_frames,
        })
    }

    pub fn input(&self) -> &PreparedAudioInput {
        &self.input
    }

    pub fn valid_frames(&self) -> usize {
        self.input.valid_frames()
    }

    pub fn class_frames(&self) -> usize {
        self.class_frames
    }
}

#[cfg(test)]
mod tests {
    use super::{audio_frame_class, audio_frame_classes};

    #[test]
    fn audio_frame_classes_round_the_launch_ladder() {
        assert_eq!(audio_frame_class(0), None);
        assert_eq!(audio_frame_class(1), Some(1));
        assert_eq!(audio_frame_class(104), Some(128));
        assert_eq!(audio_frame_class(128), Some(128));
        assert_eq!(audio_frame_class(129), Some(192));
        let classes = audio_frame_classes(300);
        assert_eq!(&classes[..6], &[1, 2, 4, 8, 16, 32]);
        assert!(classes.contains(&128) && classes.contains(&192) && classes.contains(&256));
        for frames in 1..=300 {
            let class = audio_frame_class(frames).unwrap();
            assert!(classes.contains(&class) && class >= frames);
        }
    }
}

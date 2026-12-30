//! Executing one prepared audio clip through its class's native graph.

use super::super::{AudioProgram as AudioProgramTrait, ReadySubmission};
use super::graphs::{AudioGraphUploads, BoundAudioGraphs};
use super::numbers::conv_length;
use crate::{
    AudioLaunchCore, GraphOutputTensor, NativeGraphOutputLease, NativeGraphWorkspaceLease,
    SubmitError, ValidatedAudioLaunch,
};
use magnitude_family_contracts::AudioDescription;

pub struct NativeAudioProgram {
    graphs: BoundAudioGraphs,
    description: AudioDescription,
}

impl NativeAudioProgram {
    pub(crate) fn new(graphs: BoundAudioGraphs, description: AudioDescription) -> Self {
        Self {
            graphs,
            description,
        }
    }

    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        self.graphs.constant_bytes()
    }

    fn execute_graph(
        &self,
        core: &AudioLaunchCore,
        workspace: &mut NativeGraphWorkspaceLease,
        output: &mut NativeGraphOutputLease,
    ) -> Result<GraphOutputTensor, SubmitError> {
        let batch = core.batch();
        let input = batch.input();
        let class = batch.class_frames() as u64;
        let valid = input.valid_frames();
        let uploads = uploads(&self.description, input, class, valid)?;
        let (prepared, bound) = self.graphs.class(class)?;
        Ok(prepared
            .run(
                class,
                bound,
                workspace.slot_mut(),
                output,
                AudioGraphUploads {
                    mel: &uploads.mel,
                    conv_positions: uploads.conv_positions.iter().map(Vec::as_slice).collect(),
                    position_indices: &uploads.position_indices,
                    coordinates: &uploads.coordinates,
                    spans: &uploads.spans,
                },
            )?
            .features)
    }
}

struct Uploads {
    mel: Vec<u8>,
    conv_positions: Vec<Vec<u8>>,
    position_indices: Vec<u8>,
    coordinates: Vec<u8>,
    spans: Vec<u8>,
}

fn uploads(
    description: &AudioDescription,
    input: &magnitude_family_contracts::PreparedAudioInput,
    class: u64,
    valid: usize,
) -> Result<Uploads, SubmitError> {
    let mel = transpose_mel(description, input, class, valid)?;
    let conv_positions = conv_positions(description, class, valid)?;
    let conv2_rows = conv2_rows(description, class)?;
    let position_indices = position_indices(description, input, conv2_rows)?;
    let coordinates = vec![0u8; usize_rows(conv2_rows)? * 2 * 4];
    let valid_encoder = description
        .encoder_frames(valid)
        .map_err(|error| invalid_crate(error.to_string()))?;
    let spans = spans(conv2_rows, valid_encoder)?;
    Ok(Uploads {
        mel,
        conv_positions,
        position_indices,
        coordinates,
        spans,
    })
}

fn invalid_crate(detail: String) -> SubmitError {
    SubmitError::Invariant(crate::InvariantError {
        context: "native audio program",
        detail,
    })
}

fn conv2_rows(description: &AudioDescription, class: u64) -> Result<u64, SubmitError> {
    let conv1 = &description.stem.conv1;
    let conv2 = &description.stem.conv2;
    let rows1 = conv_length(class, conv1.kernel(), conv1.stride, conv1.padding)
        .map_err(|error| invalid_crate(error.to_string()))?;
    conv_length(rows1, conv2.kernel(), conv2.stride, conv2.padding)
        .map_err(|error| invalid_crate(error.to_string()))
}

fn usize_rows(rows: u64) -> Result<usize, SubmitError> {
    usize::try_from(rows).map_err(|_| invalid_crate("audio rows exceed host".into()))
}

fn transpose_mel(
    description: &AudioDescription,
    input: &magnitude_family_contracts::PreparedAudioInput,
    class: u64,
    valid: usize,
) -> Result<Vec<u8>, SubmitError> {
    let class_rows = usize_rows(class)?;
    let channels = usize::try_from(description.preprocessing.n_mel)
        .map_err(|_| invalid_crate("audio mel channels exceed host".into()))?;
    let bytes = input.mel().data();
    let mut mel = vec![0u8; class_rows * channels * 4];
    for frame in 0..valid.min(class_rows) {
        for channel in 0..channels {
            let source = (channel * valid + frame) * 4;
            let target = (frame * channels + channel) * 4;
            if let Some(word) = bytes.get(source..source + 4) {
                mel[target..target + 4].copy_from_slice(word);
            }
        }
    }
    Ok(mel)
}

fn conv_positions(
    description: &AudioDescription,
    class: u64,
    valid: usize,
) -> Result<Vec<Vec<u8>>, SubmitError> {
    let (conv1, conv2) = (&description.stem.conv1, &description.stem.conv2);
    let class1 = conv_length(class, conv1.kernel(), conv1.stride, conv1.padding)
        .map_err(|error| invalid_crate(error.to_string()))?;
    let class2 = conv_length(class1, conv2.kernel(), conv2.stride, conv2.padding)
        .map_err(|error| invalid_crate(error.to_string()))?;
    let valid1 = conv_length(valid as u64, conv1.kernel(), conv1.stride, conv1.padding)
        .map_err(|error| invalid_crate(error.to_string()))?;
    Ok(vec![
        positions(
            class1,
            conv1.kernel(),
            conv1.stride,
            conv1.padding,
            valid as u64,
        )?,
        positions(class2, conv2.kernel(), conv2.stride, conv2.padding, valid1)?,
    ])
}

fn positions(
    rows: u64,
    taps: u64,
    stride: u64,
    padding: u64,
    limit: u64,
) -> Result<Vec<u8>, SubmitError> {
    let rows = usize_rows(rows)?;
    let taps = usize_rows(taps)?;
    let mut bytes = Vec::with_capacity(rows * taps * 4);
    for row in 0..rows {
        for tap in 0..taps {
            let at = row as i64 * stride as i64 + tap as i64 - padding as i64;
            let value = if at >= 0 && (at as u64) < limit {
                at as i32
            } else {
                -1
            };
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn position_indices(
    description: &AudioDescription,
    input: &magnitude_family_contracts::PreparedAudioInput,
    rows: u64,
) -> Result<Vec<u8>, SubmitError> {
    let rows = usize_rows(rows)?;
    let last = i64::try_from(description.stem.positions.rows())
        .map_err(|_| invalid_crate("audio position table exceeds i64".into()))?
        .saturating_sub(1);
    let offset = i64::from(input.position_offset());
    let mut bytes = Vec::with_capacity(rows * 4);
    for row in 0..rows {
        let index = (offset + row as i64).clamp(0, last.max(0)) as i32;
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    Ok(bytes)
}

fn spans(rows: u64, valid_encoder: usize) -> Result<Vec<u8>, SubmitError> {
    let rows = usize_rows(rows)?;
    let end = i32::try_from(valid_encoder)
        .map_err(|_| invalid_crate("audio encoder rows exceed i32".into()))?;
    let mut bytes = Vec::with_capacity(rows * 8);
    for _ in 0..rows {
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.extend_from_slice(&end.to_le_bytes());
    }
    Ok(bytes)
}

impl AudioProgramTrait for NativeAudioProgram {
    type Submission =
        ReadySubmission<AudioLaunchCore, NativeGraphWorkspaceLease, GraphOutputTensor>;

    fn submit(
        &mut self,
        mut launch: ValidatedAudioLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedAudioLaunch)> {
        let result = {
            let (core, workspace, output) = launch.execution_parts_mut();
            self.execute_graph(core, workspace, output)
        };
        let features = match result {
            Ok(features) => features,
            Err(error) => return Err((error, launch)),
        };
        let (core, workspace, _) = launch.into_submission_parts();
        Ok(ReadySubmission::new(core, workspace, features))
    }
}

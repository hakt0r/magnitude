//! Row counts of the audio program at one mel-frame class.

use super::super::graph::GraphError;
use super::super::graph::facts::Numbers;
use crate::operators::audio::{AudioOperands, AudioProgram, AudioValue};

pub(super) fn conv_length(
    length: u64,
    kernel: u64,
    stride: u64,
    padding: u64,
) -> Result<u64, GraphError> {
    if length == 0 || stride == 0 {
        return Ok(0);
    }
    let padded = length
        .checked_add(padding.saturating_mul(2))
        .ok_or("audio conv length overflows")?;
    if padded < kernel {
        return Ok(0);
    }
    Ok((padded - kernel) / stride + 1)
}

pub(super) fn pool_length(length: u64, kernel: u64, stride: u64) -> Result<u64, GraphError> {
    if kernel == 0 || stride == 0 {
        return Err("audio pool kernel and stride must be positive".into());
    }
    if length < kernel {
        return Ok(0);
    }
    Ok((length - kernel) / stride + 1)
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct OpNumbers<D> {
    pub rows: D,
    pub source_rows: D,
    pub width: D,
}

impl<D> Numbers<D> for OpNumbers<D> {
    type Of<E> = OpNumbers<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> OpNumbers<E> {
        OpNumbers {
            rows: f(self.rows),
            source_rows: f(self.source_rows),
            width: f(self.width),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct AudioNumbers<D> {
    pub class_frames: D,
    pub ops: Vec<OpNumbers<D>>,
}

impl<D> Numbers<D> for AudioNumbers<D> {
    type Of<E> = AudioNumbers<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> AudioNumbers<E> {
        AudioNumbers {
            class_frames: f(self.class_frames),
            ops: self.ops.into_iter().map(|op| op.map(&mut *f)).collect(),
        }
    }
}

fn value_rows(value: AudioValue, rows: &[u64], class_frames: u64) -> Result<u64, GraphError> {
    match value {
        AudioValue::Mel => Ok(class_frames),
        AudioValue::Result(index) => rows
            .get(index)
            .copied()
            .ok_or_else(|| "an audio operand precedes its producer".into()),
    }
}

pub(super) fn audio_numbers(
    program: &AudioProgram,
    class_frames: u64,
) -> Result<AudioNumbers<u64>, GraphError> {
    let mut rows: Vec<u64> = Vec::with_capacity(program.ops.len());
    let mut ops = Vec::with_capacity(program.ops.len());
    for op in &program.ops {
        let source_rows = op
            .operands
            .values()
            .first()
            .copied()
            .map(|value| value_rows(value, &rows, class_frames))
            .transpose()?
            .unwrap_or(class_frames);
        let produced = match &op.operands {
            AudioOperands::ConvStem {
                stride, padding, ..
            } => {
                let kernel = op
                    .kernel
                    .dimension("K")
                    .ok_or("audio conv kernel has no K dimension")?;
                conv_length(source_rows, kernel, *stride, *padding)?
            }
            AudioOperands::Pool { stride, .. } => {
                let kernel = op
                    .kernel
                    .dimension("G")
                    .ok_or("audio pool kernel has no G dimension")?;
                pool_length(source_rows, kernel, *stride)?
            }
            AudioOperands::Norm { .. }
            | AudioOperands::Linear { .. }
            | AudioOperands::Attention { .. }
            | AudioOperands::Position { .. } => source_rows,
        };
        if produced == 0 {
            return Err("an audio class has no encoder rows".into());
        }
        rows.push(produced);
        ops.push(OpNumbers {
            rows: produced,
            source_rows,
            width: op.width,
        });
    }
    Ok(AudioNumbers { class_frames, ops })
}

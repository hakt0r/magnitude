use magnitude_artifacts::{Mel, StreamingMel};

use crate::attention::EncoderCache;
use crate::encoder::AudioEncoder;
use crate::error::{invalid, Error};
use crate::layout::{LATER_PREFIX_EXTRA_FRAMES, SUFFIX_EXTRA_FRAMES};

#[derive(Clone, Debug)]
pub struct StreamingUnit {
    pub index: usize,
    pub mel_frames: usize,
    pub conv_frames: usize,
    pub tokens: usize,
    pub embeddings: Vec<f32>,
}

/// Owned streaming encoder state, separated from the borrowed encoder so a
/// caller (the duplex runtime) can hold both beside each other without a
/// self-reference.
pub struct StreamingState {
    mel: StreamingMel,
    cache: EncoderCache,
    pending: Vec<f32>,
    unit_index: usize,
    chunks_processed: usize,
    last_chunk_emitted: bool,
    finished: bool,
}

impl StreamingState {
    pub fn reset(&mut self) {
        self.mel.reset();
        self.cache.clear();
        self.pending.clear();
        self.unit_index = 0;
        self.chunks_processed = 0;
        self.last_chunk_emitted = false;
        self.finished = false;
    }

    pub fn chunk_size(&self) -> usize {
        self.mel.chunk_size()
    }

    pub fn position_offset(&self) -> usize {
        self.cache.len()
    }
}

pub struct StreamingAudioEncoder<'a> {
    encoder: &'a AudioEncoder,
    state: StreamingState,
}

impl<'a> StreamingAudioEncoder<'a> {
    pub fn new(encoder: &'a AudioEncoder) -> Result<Self, Error> {
        Ok(Self {
            encoder,
            state: encoder.streaming_state()?,
        })
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    pub fn chunk_size(&self) -> usize {
        self.state.chunk_size()
    }

    pub fn position_offset(&self) -> usize {
        self.state.position_offset()
    }

    pub fn push_chunk(&mut self, pcm: &[f32]) -> Result<Vec<StreamingUnit>, Error> {
        self.encoder.push_streaming(&mut self.state, pcm)
    }

    pub fn push_unit(&mut self, pcm: &[f32]) -> Result<Option<StreamingUnit>, Error> {
        self.encoder.push_streaming_unit(&mut self.state, pcm)
    }

    pub fn finish(&mut self) -> Result<Vec<StreamingUnit>, Error> {
        self.encoder.finish_streaming(&mut self.state)
    }
}

impl AudioEncoder {
    pub fn streaming_state(&self) -> Result<StreamingState, Error> {
        Ok(StreamingState {
            mel: self.streaming_mel()?,
            cache: EncoderCache::new(self.dims().layers),
            pending: Vec::new(),
            unit_index: 0,
            chunks_processed: 0,
            last_chunk_emitted: false,
            finished: false,
        })
    }

    pub fn push_streaming(
        &self,
        state: &mut StreamingState,
        pcm: &[f32],
    ) -> Result<Vec<StreamingUnit>, Error> {
        if state.finished {
            return Err(invalid("streaming audio encoder is finished"));
        }
        state.pending.extend_from_slice(pcm);
        let mut units = Vec::new();
        while state.pending.len() >= state.mel.chunk_size() {
            if let Some(unit) = self.drain_chunk(state)? {
                units.push(unit);
            }
        }
        Ok(units)
    }

    pub fn push_streaming_unit(
        &self,
        state: &mut StreamingState,
        pcm: &[f32],
    ) -> Result<Option<StreamingUnit>, Error> {
        if state.finished {
            return Err(invalid("streaming audio encoder is finished"));
        }
        if pcm.len() > state.mel.chunk_size() {
            return Err(invalid("push_unit expects at most one unit chunk of pcm"));
        }
        state.pending.extend_from_slice(pcm);
        self.drain_chunk(state)
    }

    pub fn finish_streaming(
        &self,
        state: &mut StreamingState,
    ) -> Result<Vec<StreamingUnit>, Error> {
        if state.finished {
            return Ok(Vec::new());
        }
        let mut units = Vec::new();
        while state.pending.len() >= state.mel.chunk_size() {
            if let Some(unit) = self.drain_chunk(state)? {
                units.push(unit);
            }
        }
        if !state.pending.is_empty() {
            let chunk = std::mem::take(&mut state.pending);
            let output = state.mel.push_last(&chunk).map_err(Error::Invalid)?;
            let emitted = output.mel.frames() > 0;
            state.last_chunk_emitted = emitted;
            state.chunks_processed += 1;
            if emitted {
                units.push(self.encode_emitted(state, output.mel)?);
            }
        } else if state.chunks_processed > 0 && !state.last_chunk_emitted {
            let output = state.mel.push_last(&[]).map_err(Error::Invalid)?;
            let emitted = output.mel.frames() > 0;
            state.last_chunk_emitted = emitted;
            if emitted {
                units.push(self.encode_emitted(state, output.mel)?);
            }
        }
        state.finished = true;
        Ok(units)
    }

    fn drain_chunk(&self, state: &mut StreamingState) -> Result<Option<StreamingUnit>, Error> {
        let want = state.mel.chunk_size();
        if state.pending.len() < want {
            return Ok(None);
        }
        let tail = state.pending.split_off(want);
        let chunk = std::mem::replace(&mut state.pending, tail);
        let output = state.mel.push(&chunk).map_err(Error::Invalid)?;
        let emitted = output.mel.frames() > 0;
        state.last_chunk_emitted = emitted;
        state.chunks_processed += 1;
        if !emitted {
            return Ok(None);
        }
        self.encode_emitted(state, output.mel).map(Some)
    }

    fn encode_emitted(&self, state: &mut StreamingState, mel: Mel) -> Result<StreamingUnit, Error> {
        let mel_frames = mel.frames();
        let prefix = if state.unit_index == 0 {
            0
        } else {
            LATER_PREFIX_EXTRA_FRAMES
        };
        let stages =
            self.encode_mel_streaming(&mel, prefix, SUFFIX_EXTRA_FRAMES, &mut state.cache)?;
        let unit = StreamingUnit {
            index: state.unit_index,
            mel_frames,
            conv_frames: stages.frames,
            tokens: stages.tokens,
            embeddings: stages.embeddings,
        };
        state.unit_index += 1;
        Ok(unit)
    }
}

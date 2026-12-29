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

pub struct StreamingAudioEncoder<'a> {
    encoder: &'a AudioEncoder,
    mel: StreamingMel,
    cache: EncoderCache,
    pending: Vec<f32>,
    unit_index: usize,
    chunks_processed: usize,
    last_chunk_emitted: bool,
    finished: bool,
}

impl<'a> StreamingAudioEncoder<'a> {
    pub fn new(encoder: &'a AudioEncoder) -> Result<Self, Error> {
        Ok(Self {
            encoder,
            mel: encoder.streaming_mel()?,
            cache: EncoderCache::new(encoder.dims().layers),
            pending: Vec::new(),
            unit_index: 0,
            chunks_processed: 0,
            last_chunk_emitted: false,
            finished: false,
        })
    }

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

    pub fn push_chunk(&mut self, pcm: &[f32]) -> Result<Vec<StreamingUnit>, Error> {
        if self.finished {
            return Err(invalid("streaming audio encoder is finished"));
        }
        self.pending.extend_from_slice(pcm);
        let mut units = Vec::new();
        while self.pending.len() >= self.mel.chunk_size() {
            if let Some(unit) = self.drain_chunk()? {
                units.push(unit);
            }
        }
        Ok(units)
    }

    pub fn push_unit(&mut self, pcm: &[f32]) -> Result<Option<StreamingUnit>, Error> {
        if self.finished {
            return Err(invalid("streaming audio encoder is finished"));
        }
        if pcm.len() > self.chunk_size() {
            return Err(invalid("push_unit expects at most one unit chunk of pcm"));
        }
        self.pending.extend_from_slice(pcm);
        self.drain_chunk()
    }

    pub fn finish(&mut self) -> Result<Vec<StreamingUnit>, Error> {
        if self.finished {
            return Ok(Vec::new());
        }
        let mut units = Vec::new();
        while self.pending.len() >= self.mel.chunk_size() {
            if let Some(unit) = self.drain_chunk()? {
                units.push(unit);
            }
        }
        if !self.pending.is_empty() {
            let chunk = std::mem::take(&mut self.pending);
            let output = self.mel.push_last(&chunk).map_err(Error::Invalid)?;
            let emitted = output.mel.frames() > 0;
            self.last_chunk_emitted = emitted;
            self.chunks_processed += 1;
            if emitted {
                units.push(self.encode_emitted(output.mel)?);
            }
        } else if self.chunks_processed > 0 && !self.last_chunk_emitted {
            let output = self.mel.push_last(&[]).map_err(Error::Invalid)?;
            let emitted = output.mel.frames() > 0;
            self.last_chunk_emitted = emitted;
            if emitted {
                units.push(self.encode_emitted(output.mel)?);
            }
        }
        self.finished = true;
        Ok(units)
    }

    fn drain_chunk(&mut self) -> Result<Option<StreamingUnit>, Error> {
        let want = self.mel.chunk_size();
        if self.pending.len() < want {
            return Ok(None);
        }
        let tail = self.pending.split_off(want);
        let chunk = std::mem::replace(&mut self.pending, tail);
        let output = self.mel.push(&chunk).map_err(Error::Invalid)?;
        let emitted = output.mel.frames() > 0;
        self.last_chunk_emitted = emitted;
        self.chunks_processed += 1;
        if !emitted {
            return Ok(None);
        }
        self.encode_emitted(output.mel).map(Some)
    }

    fn encode_emitted(&mut self, mel: Mel) -> Result<StreamingUnit, Error> {
        let mel_frames = mel.frames();
        let prefix = if self.unit_index == 0 {
            0
        } else {
            LATER_PREFIX_EXTRA_FRAMES
        };
        let stages = self.encoder.encode_mel_streaming(
            &mel,
            prefix,
            SUFFIX_EXTRA_FRAMES,
            &mut self.cache,
        )?;
        let unit = StreamingUnit {
            index: self.unit_index,
            mel_frames,
            conv_frames: stages.frames,
            tokens: stages.tokens,
            embeddings: stages.embeddings,
        };
        self.unit_index += 1;
        Ok(unit)
    }
}

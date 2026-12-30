//! Audio input decoding (raw float32 or WAV) and unit-chunk framing for the
//! realtime transport.
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use thiserror::Error;

pub const INPUT_SAMPLE_RATE: u32 = 16_000;
pub const FIRST_UNIT_SAMPLES: usize = 16_480;
pub const UNIT_SAMPLES: usize = 16_000;
pub const OUTPUT_SAMPLE_RATE: u32 = 24_000;
pub const OUTPUT_AUDIO_CHUNK_SAMPLES: usize = 8_192;
pub const MAX_AUDIO_SAMPLES: usize = INPUT_SAMPLE_RATE as usize * 60;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("invalid base64: {0}")]
    Base64(#[from] base64::DecodeError),
    #[error("audio: {0}")]
    Format(String),
}

pub fn decode_audio_base64(encoded: &str) -> Result<Vec<f32>, AudioError> {
    let bytes = STANDARD.decode(encoded.trim())?;
    if bytes.starts_with(b"RIFF") {
        decode_wav(&bytes)
    } else {
        decode_raw_f32(&bytes)
    }
}

pub fn decode_raw_f32(bytes: &[u8]) -> Result<Vec<f32>, AudioError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(AudioError::Format(format!(
            "raw float32 PCM length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

pub fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, AudioError> {
    if bytes.len() < 12 || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::Format(
            "WAV header is missing the WAVE tag".into(),
        ));
    }
    let mut format: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let start = offset + 8;
        let end = start
            .checked_add(size)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| AudioError::Format("WAV chunk exceeds the buffer".into()))?;
        match id {
            b"fmt " => format = Some(parse_fmt(&bytes[start..end])?),
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        offset = end + (size % 2);
    }
    let (tag, channels, rate, bits) =
        format.ok_or_else(|| AudioError::Format("WAV has no fmt chunk".into()))?;
    let data = data.ok_or_else(|| AudioError::Format("WAV has no data chunk".into()))?;
    if channels != 1 {
        return Err(AudioError::Format(format!(
            "WAV must be mono, got {channels} channels"
        )));
    }
    if rate != INPUT_SAMPLE_RATE {
        return Err(AudioError::Format(format!(
            "WAV must be {INPUT_SAMPLE_RATE} Hz, got {rate} Hz"
        )));
    }
    match (tag, bits) {
        (1, 16) => decode_wav_pcm16(data),
        (3, 32) => decode_raw_f32(data),
        _ => Err(AudioError::Format(format!(
            "unsupported WAV encoding tag {tag} with {bits} bits"
        ))),
    }
}

fn parse_fmt(chunk: &[u8]) -> Result<(u16, u16, u32, u16), AudioError> {
    if chunk.len() < 16 {
        return Err(AudioError::Format("WAV fmt chunk is truncated".into()));
    }
    let tag = u16::from_le_bytes([chunk[0], chunk[1]]);
    let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
    let rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
    let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
    Ok((tag, channels, rate, bits))
}

fn decode_wav_pcm16(data: &[u8]) -> Result<Vec<f32>, AudioError> {
    if !data.len().is_multiple_of(2) {
        return Err(AudioError::Format(
            "WAV PCM16 data has an odd byte length".into(),
        ));
    }
    Ok(data
        .chunks_exact(2)
        .map(|word| f32::from(i16::from_le_bytes([word[0], word[1]])) / 32_768.0)
        .collect())
}

pub fn encode_f32_base64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    STANDARD.encode(bytes)
}

/// Splits an arbitrary stream of 16 kHz samples into the encoder's unit chunks:
/// 16 480 samples for the first unit (1 035 ms aligned to 10 ms), then 16 000.
pub struct PcmFramer {
    first: bool,
    pending: Vec<f32>,
}

impl Default for PcmFramer {
    fn default() -> Self {
        Self::new()
    }
}

impl PcmFramer {
    pub fn new() -> Self {
        Self {
            first: true,
            pending: Vec::new(),
        }
    }

    pub fn pending_samples(&self) -> usize {
        self.pending.len()
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        self.pending.extend_from_slice(samples);
        let mut units = Vec::new();
        loop {
            let want = if self.first {
                FIRST_UNIT_SAMPLES
            } else {
                UNIT_SAMPLES
            };
            if self.pending.len() < want {
                break;
            }
            let tail = self.pending.split_off(want);
            let unit = std::mem::replace(&mut self.pending, tail);
            self.first = false;
            units.push(unit);
        }
        units
    }
}

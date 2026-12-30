use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{Error, Result};

/// Write mono 16-bit PCM at 24 kHz from f32 samples in [-1, 1].
pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let sample_bytes = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| Error::config("wav sample bytes overflow"))?;
    let data_bytes = u32::try_from(sample_bytes)
        .map_err(|_| Error::config("wav data exceeds the RIFF size limit"))?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or_else(|| Error::config("wav byte rate overflows"))?;
    let riff_bytes = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| Error::config("wav file exceeds the RIFF size limit"))?;
    let mut writer = BufWriter::new(std::fs::File::create(path)?);
    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_bytes.to_le_bytes())?;
    writer.write_all(b"WAVE")?;
    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&2u16.to_le_bytes())?;
    writer.write_all(&16u16.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush().map_err(Error::Io)?;
    Ok(())
}

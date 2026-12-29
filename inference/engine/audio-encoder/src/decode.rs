use magnitude_artifacts::gguf::Encoding;

use crate::error::{invalid, Error};

pub(crate) fn decode_f32(bytes: &[u8], encoding: Encoding, name: &str) -> Result<Vec<f32>, Error> {
    match encoding {
        Encoding::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(invalid(format!(
                    "{name}: F32 byte length is not a multiple of 4"
                )));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect())
        }
        Encoding::F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(invalid(format!(
                    "{name}: F16 byte length is not a multiple of 2"
                )));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|word| f16_to_f32(u16::from_le_bytes([word[0], word[1]])))
                .collect())
        }
        Encoding::BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(invalid(format!(
                    "{name}: BF16 byte length is not a multiple of 2"
                )));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|word| {
                    let bits = u16::from_le_bytes([word[0], word[1]]);
                    f32::from_bits(u32::from(bits) << 16)
                })
                .collect())
        }
        Encoding::F64 => {
            if !bytes.len().is_multiple_of(8) {
                return Err(invalid(format!(
                    "{name}: F64 byte length is not a multiple of 8"
                )));
            }
            Ok(bytes
                .chunks_exact(8)
                .map(|word| {
                    f64::from_le_bytes([
                        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
                    ]) as f32
                })
                .collect())
        }
        other => Err(invalid(format!(
            "{name}: unsupported tensor encoding {other:?}"
        ))),
    }
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits >> 15)) << 31;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x3ff);
    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        let mut exponent = -14i32;
        let mut mantissa = mantissa;
        while mantissa & 0x400 == 0 {
            mantissa <<= 1;
            exponent -= 1;
        }
        mantissa &= 0x3ff;
        let biased = (exponent + 127) as u32;
        return f32::from_bits(sign | (biased << 23) | (mantissa << 13));
    }
    if exponent == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13));
    }
    let biased = (u32::from(exponent) + 112) << 23;
    f32::from_bits(sign | biased | (mantissa << 13))
}

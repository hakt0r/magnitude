use magnitude_executor::{FeatureRef, FeatureRows, LogitsRef, RowResult, Selected, TokenId};
use magnitude_family_contracts::ActivationDType;

use crate::error::{Error, Result};

pub(crate) fn summarize_rows(
    rows: &[RowResult],
) -> Result<(Option<u32>, Option<FeatureRef>, Option<LogitsRef>)> {
    let last = rows
        .last()
        .ok_or_else(|| Error::domain("a forward returned no rows"))?;
    let selected = match last.selected {
        Some(Selected::Token(TokenId(token))) => Some(token),
        _ => None,
    };
    let features = rows.iter().find_map(|row| row.features.clone());
    let logits = last.logits.clone();
    Ok((selected, features, logits))
}

pub(crate) fn decode_feature_rows(
    rows: &FeatureRows,
    hidden: usize,
    activation: ActivationDType,
) -> Result<Vec<Vec<f32>>> {
    let row_bytes = rows.row_bytes();
    let mut out = Vec::with_capacity(rows.rows());
    for index in 0..rows.rows() {
        let bytes = &rows.bytes()[index * row_bytes..(index + 1) * row_bytes];
        out.push(decode_row(bytes, hidden, activation)?);
    }
    Ok(out)
}

pub fn decode_row(bytes: &[u8], hidden: usize, activation: ActivationDType) -> Result<Vec<f32>> {
    let f32_bytes = hidden
        .checked_mul(4)
        .ok_or_else(|| Error::domain("feature row width overflows"))?;
    if bytes.len() == f32_bytes {
        return Ok(bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect());
    }
    let narrow_bytes = hidden
        .checked_mul(2)
        .ok_or_else(|| Error::domain("feature row width overflows"))?;
    if bytes.len() != narrow_bytes {
        return Err(Error::domain(format!(
            "feature row has {} bytes for hidden width {hidden}",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|word| {
            let bits = u16::from_le_bytes([word[0], word[1]]);
            match activation {
                ActivationDType::BF16 => f32::from_bits(u32::from(bits) << 16),
                ActivationDType::F16 => f16_to_f32(bits),
            }
        })
        .collect())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let value = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let mut mantissa = mantissa;
            let mut exponent = 0u32;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                exponent += 1;
            }
            mantissa &= 0x03ff;
            sign | ((127 - 15 - exponent + 1) << 23) | (mantissa << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        exponent => sign | ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(value)
}

use std::path::Path;

use magnitude_artifacts::gguf::{Encoding, GgufArtifact};

use crate::error::Error;

pub(crate) struct GgufReader {
    artifact: GgufArtifact,
    file: String,
}

impl GgufReader {
    pub(crate) fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path_ref = path.as_ref();
        let artifact = GgufArtifact::open(path_ref)?;
        Ok(Self {
            artifact,
            file: path_ref.display().to_string(),
        })
    }

    pub(crate) fn tensor_checked(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, Error> {
        let slice = self
            .artifact
            .tensor(name)
            .map_err(|error| Error::Artifact(format!("{}: {name}: {error}", self.file)))?;
        let shape = slice
            .shape
            .iter()
            .map(|&dim| {
                usize::try_from(dim).map_err(|_| {
                    Error::Invalid(format!("{}: {name} dimension overflow", self.file))
                })
            })
            .collect::<Result<Vec<usize>, Error>>()?;
        if shape != expected {
            return Err(Error::Shape {
                tensor: format!("{}:{name}", self.file),
                expected: format!("{expected:?}"),
                found: format!("{shape:?}"),
            });
        }
        let count = expected
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| {
                Error::Invalid(format!("{}: {name} element count overflow", self.file))
            })?;
        let bytes = slice
            .read()
            .map_err(|error| Error::Artifact(format!("{}: {name}: {error}", self.file)))?;
        let values = decode_f32(&bytes, slice.encoding, name)?;
        if values.len() != count {
            return Err(Error::Invalid(format!(
                "{}: {name} decoded {} values, expected {count}",
                self.file,
                values.len()
            )));
        }
        Ok(values)
    }

    pub(crate) fn vec(&self, name: &str, len: usize) -> Result<Vec<f32>, Error> {
        self.tensor_checked(name, &[len])
    }

    pub(crate) fn embedding(
        &self,
        name: &str,
        vocab: usize,
        dim: usize,
    ) -> Result<Embedding, Error> {
        let data = self.tensor_checked(name, &[vocab, dim])?;
        Ok(Embedding { vocab, dim, data })
    }

    pub(crate) fn linear(&self, name: &str, out: usize, inp: usize) -> Result<Linear, Error> {
        let weight = self.tensor_checked(&format!("{name}.weight"), &[out, inp])?;
        let bias = self.vec(&format!("{name}.bias"), out)?;
        Ok(Linear {
            out,
            inp,
            weight,
            bias,
        })
    }

    pub(crate) fn linear_no_bias(
        &self,
        name: &str,
        out: usize,
        inp: usize,
    ) -> Result<Linear, Error> {
        let weight = self.tensor_checked(&format!("{name}.weight"), &[out, inp])?;
        Ok(Linear {
            out,
            inp,
            weight,
            bias: vec![0.0f32; out],
        })
    }
}

fn decode_f32(bytes: &[u8], encoding: Encoding, name: &str) -> Result<Vec<f32>, Error> {
    match encoding {
        Encoding::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(Error::Invalid(format!("{name}: F32 byte length")));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        Encoding::F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(Error::Invalid(format!("{name}: F16 byte length")));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        Encoding::BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(Error::Invalid(format!("{name}: BF16 byte length")));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect())
        }
        Encoding::F64 => {
            if !bytes.len().is_multiple_of(8) {
                return Err(Error::Invalid(format!("{name}: F64 byte length")));
            }
            Ok(bytes
                .chunks_exact(8)
                .map(|c| {
                    let raw = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    raw as f32
                })
                .collect())
        }
        other => Err(Error::Encoding {
            tensor: name.to_string(),
            encoding: format!("{other:?}"),
        }),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut exp = -14i32;
        let mut mant = mant;
        while mant & 0x400 == 0 {
            mant <<= 1;
            exp -= 1;
        }
        mant &= 0x3ff;
        let biased = (exp + 127) as u32;
        return f32::from_bits(sign | (biased << 23) | (mant << 13));
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let biased = (exp as i32 - 15 + 127) as u32;
    f32::from_bits(sign | (biased << 23) | (mant << 13))
}

pub(crate) struct Linear {
    pub(crate) out: usize,
    pub(crate) inp: usize,
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

impl Linear {
    /// x is time-major `[rows][inp]`; returns `[rows][out]`.
    pub(crate) fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; rows * self.out];
        for r in 0..rows {
            let xrow = &x[r * self.inp..(r + 1) * self.inp];
            let yrow = &mut y[r * self.out..(r + 1) * self.out];
            for (o, slot) in yrow.iter_mut().enumerate() {
                let wrow = &self.weight[o * self.inp..(o + 1) * self.inp];
                let mut acc = self.bias[o];
                for (xv, wv) in xrow.iter().zip(wrow) {
                    acc += xv * wv;
                }
                *slot = acc;
            }
        }
        y
    }

    pub(crate) fn forward_row(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x, 1)
    }

    pub(crate) fn same_params(&self, other: &Self) -> bool {
        self.out == other.out
            && self.inp == other.inp
            && self.weight == other.weight
            && self.bias == other.bias
    }
}

pub(crate) struct Embedding {
    pub(crate) vocab: usize,
    pub(crate) dim: usize,
    data: Vec<f32>,
}

impl Embedding {
    pub(crate) fn row(&self, id: u32) -> Result<&[f32], Error> {
        let index = id as usize;
        if index >= self.vocab {
            return Err(Error::Invalid(format!(
                "embedding token {id} out of range (vocab {})",
                self.vocab
            )));
        }
        Ok(&self.data[index * self.dim..(index + 1) * self.dim])
    }

    #[cfg(test)]
    pub(crate) fn from_rows(vocab: usize, dim: usize, data: Vec<f32>) -> Self {
        Self { vocab, dim, data }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decode_matches_reference_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    }

    #[test]
    fn embedding_row_rejects_out_of_range() {
        let emb = Embedding::from_rows(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(emb.row(1).unwrap(), &[3.0, 4.0]);
        assert!(emb.row(2).is_err());
    }

    #[test]
    fn linear_applies_bias_and_weights() {
        let layer = Linear {
            out: 2,
            inp: 2,
            weight: vec![1.0, 2.0, 3.0, 4.0],
            bias: vec![0.5, -0.5],
        };
        let y = layer.forward(&[2.0, 1.0], 1);
        assert_eq!(y, vec![4.5, 9.5]);
    }
}

use std::path::Path;

use magnitude_artifacts::gguf::{Encoding, GgufArtifact};

use crate::error::Error;

pub struct GgufReader {
    artifact: GgufArtifact,
    file: String,
}

impl GgufReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path_ref = path.as_ref();
        let artifact = GgufArtifact::open(path_ref)?;
        Ok(Self {
            artifact,
            file: path_ref.display().to_string(),
        })
    }

    fn shape_of(&self, name: &str) -> Result<Vec<usize>, Error> {
        let slice = self
            .artifact
            .tensor(name)
            .map_err(|error| Error::Artifact(format!("{}: {name}: {error}", self.file)))?;
        slice
            .shape
            .iter()
            .map(|&dim| {
                usize::try_from(dim).map_err(|_| {
                    Error::Invalid(format!("{}: {name} dimension overflow", self.file))
                })
            })
            .collect()
    }

    pub fn tensor_checked(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, Error> {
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

    pub fn vec(&self, name: &str, len: usize) -> Result<Vec<f32>, Error> {
        self.tensor_checked(name, &[len])
    }

    pub fn linear(&self, name: &str, out: usize, inp: usize) -> Result<Linear, Error> {
        let weight = self.tensor_checked(&format!("{name}.weight"), &[out, inp])?;
        let bias = self.vec(&format!("{name}.bias"), out)?;
        Ok(Linear::new(out, inp, weight, bias))
    }

    pub fn linear_no_bias(&self, name: &str, out: usize, inp: usize) -> Result<Linear, Error> {
        let weight = self.tensor_checked(&format!("{name}.weight"), &[out, inp])?;
        Ok(Linear::new(out, inp, weight, vec![0.0f32; out]))
    }

    pub fn conv(&self, name: &str, out_ch: usize, in_ch: usize, k: usize) -> Result<Conv1d, Error> {
        let weight = self.tensor_checked(&format!("{name}.weight"), &[out_ch, in_ch, k])?;
        let bias = self.vec(&format!("{name}.bias"), out_ch)?;
        Ok(Conv1d {
            out_ch,
            in_ch,
            k,
            weight,
            bias,
        })
    }

    pub fn conv_f64(
        &self,
        name: &str,
        out_ch: usize,
        in_ch: usize,
        k: usize,
    ) -> Result<Conv1dF64, Error> {
        let weight = self.tensor_checked(&format!("{name}.weight"), &[out_ch, in_ch, k])?;
        let bias = self.vec(&format!("{name}.bias"), out_ch)?;
        Ok(Conv1dF64 {
            out_ch,
            in_ch,
            k,
            weight: weight.into_iter().map(f64::from).collect(),
            bias: bias.into_iter().map(f64::from).collect(),
        })
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>, Error> {
        self.shape_of(name)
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

/// A linear layer stored transposed as `[inp][out]` so time-contiguous output
/// updates vectorize as axpy.
pub struct Linear {
    pub out: usize,
    pub inp: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    pub fn new(out: usize, inp: usize, weight_row_major: Vec<f32>, bias: Vec<f32>) -> Self {
        let mut weight = vec![0.0f32; out * inp];
        for o in 0..out {
            for i in 0..inp {
                weight[i * out + o] = weight_row_major[o * inp + i];
            }
        }
        Self {
            out,
            inp,
            weight,
            bias,
        }
    }

    /// x is time-major `[t][inp]`; returns `[t][out]`.
    pub fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; t * self.out];
        for ti in 0..t {
            let xrow = &x[ti * self.inp..(ti + 1) * self.inp];
            let yrow = &mut y[ti * self.out..(ti + 1) * self.out];
            yrow.copy_from_slice(&self.bias);
            for (i, &xv) in xrow.iter().enumerate() {
                if xv == 0.0 {
                    continue;
                }
                let wrow = &self.weight[i * self.out..(i + 1) * self.out];
                for (acc, wv) in yrow.iter_mut().zip(wrow) {
                    *acc += xv * *wv;
                }
            }
        }
        y
    }

    pub fn forward_one(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x, 1)
    }
}

pub struct Conv1d {
    pub out_ch: usize,
    pub in_ch: usize,
    pub k: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv1d {
    #[cfg(test)]
    pub(crate) fn from_parts(
        out_ch: usize,
        in_ch: usize,
        k: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Self {
        Self {
            out_ch,
            in_ch,
            k,
            weight,
            bias,
        }
    }

    /// Channel-major input `[in_ch][len]`; returns `[out_ch][out_len]`.
    pub fn forward(
        &self,
        x: &[f32],
        len: usize,
        stride: usize,
        dilation: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> (Vec<f32>, usize) {
        let padded = len + pad_left + pad_right;
        if self.k == 0 {
            return (Vec::new(), 0);
        }
        let effective = dilation * (self.k - 1) + 1;
        if padded < effective {
            return (Vec::new(), 0);
        }
        let out_len = (padded - effective) / stride + 1;
        let mut out = vec![0.0f32; self.out_ch * out_len];
        let stride_i = stride as isize;
        for o in 0..self.out_ch {
            let outrow = &mut out[o * out_len..(o + 1) * out_len];
            outrow.fill(self.bias[o]);
            for i in 0..self.in_ch {
                let xrow = &x[i * len..(i + 1) * len];
                let wbase = (o * self.in_ch + i) * self.k;
                for kk in 0..self.k {
                    let wv = self.weight[wbase + kk];
                    let off = kk as isize * dilation as isize - pad_left as isize;
                    let t_min = if off >= 0 {
                        0
                    } else {
                        ((stride_i - 1 - off) / stride_i) as usize
                    };
                    if t_min >= out_len {
                        continue;
                    }
                    let remaining = len as isize - 1 - off;
                    if remaining < 0 {
                        continue;
                    }
                    let t_max = ((remaining / stride_i) as usize).min(out_len - 1);
                    if t_min > t_max {
                        continue;
                    }
                    if stride == 1 {
                        let start = (t_min as isize + off) as usize;
                        let count = t_max - t_min + 1;
                        let xs = &xrow[start..start + count];
                        let os = &mut outrow[t_min..=t_max];
                        for (acc, xv) in os.iter_mut().zip(xs) {
                            *acc += wv * *xv;
                        }
                    } else {
                        let mut t = t_min;
                        let mut pos = t_min as isize * stride_i + off;
                        while t <= t_max {
                            outrow[t] += wv * xrow[pos as usize];
                            t += 1;
                            pos += stride_i;
                        }
                    }
                }
            }
        }
        (out, out_len)
    }
}

pub struct Conv1dF64 {
    pub out_ch: usize,
    pub in_ch: usize,
    pub k: usize,
    weight: Vec<f64>,
    bias: Vec<f64>,
}

impl Conv1dF64 {
    /// Channel-major float64 input `[in_ch][len]`, stride 1, dilation 1.
    pub fn forward(
        &self,
        x: &[f64],
        len: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> (Vec<f64>, usize) {
        let padded = len + pad_left + pad_right;
        if self.k == 0 || padded < self.k {
            return (Vec::new(), 0);
        }
        let out_len = padded - self.k + 1;
        let mut out = vec![0.0f64; self.out_ch * out_len];
        for o in 0..self.out_ch {
            let outrow = &mut out[o * out_len..(o + 1) * out_len];
            outrow.fill(self.bias[o]);
            for i in 0..self.in_ch {
                let xrow = &x[i * len..(i + 1) * len];
                let wbase = (o * self.in_ch + i) * self.k;
                for kk in 0..self.k {
                    let wv = self.weight[wbase + kk];
                    let off = kk as isize - pad_left as isize;
                    let t_min = if off >= 0 { 0usize } else { (-off) as usize };
                    if t_min >= out_len {
                        continue;
                    }
                    let remaining = len as isize - 1 - off;
                    if remaining < 0 {
                        continue;
                    }
                    let t_max = (remaining as usize).min(out_len - 1);
                    if t_min > t_max {
                        continue;
                    }
                    let start = (t_min as isize + off) as usize;
                    let count = t_max - t_min + 1;
                    let xs = &xrow[start..start + count];
                    let os = &mut outrow[t_min..=t_max];
                    for (acc, xv) in os.iter_mut().zip(xs) {
                        *acc += wv * *xv;
                    }
                }
            }
        }
        (out, out_len)
    }
}

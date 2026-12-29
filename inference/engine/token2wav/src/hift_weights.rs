use crate::error::Error;
use crate::tensor::{Conv1d, Conv1dF64, GgufReader};

pub struct ResBlockWeights {
    pub convs1: Vec<Conv1d>,
    pub convs2: Vec<Conv1d>,
    pub activations1: Vec<Vec<f32>>,
    pub activations2: Vec<Vec<f32>>,
}

impl ResBlockWeights {
    fn load(reader: &GgufReader, prefix: &str, channels: usize) -> Result<Self, Error> {
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);
        let mut activations1 = Vec::with_capacity(3);
        let mut activations2 = Vec::with_capacity(3);
        for index in 0..3 {
            let name1 = format!("{prefix}.convs1.{index}");
            let shape1 = reader.shape(&format!("{name1}.weight"))?;
            let k1 = *shape1
                .last()
                .ok_or_else(|| Error::Invalid(format!("{name1} has no kernel axis")))?;
            if k1 == 0 {
                return Err(Error::Invalid(format!("{name1} has zero kernel size")));
            }
            convs1.push(reader.conv(&name1, channels, channels, k1)?);
            let name2 = format!("{prefix}.convs2.{index}");
            let shape2 = reader.shape(&format!("{name2}.weight"))?;
            let k2 = *shape2
                .last()
                .ok_or_else(|| Error::Invalid(format!("{name2} has no kernel axis")))?;
            if k2 == 0 {
                return Err(Error::Invalid(format!("{name2} has zero kernel size")));
            }
            convs2.push(reader.conv(&name2, channels, channels, k2)?);
            activations1
                .push(reader.vec(&format!("{prefix}.activations1.{index}.alpha"), channels)?);
            activations2
                .push(reader.vec(&format!("{prefix}.activations2.{index}.alpha"), channels)?);
        }
        Ok(Self {
            convs1,
            convs2,
            activations1,
            activations2,
        })
    }
}

pub struct F0Weights {
    pub condnet: Vec<Conv1dF64>,
    pub classifier_w: Vec<f64>,
    pub classifier_b: f64,
}

pub struct HiFTWeights {
    pub source_w: Vec<f32>,
    pub source_b: f32,
    pub conv_pre: Conv1d,
    pub ups: Vec<Conv1d>,
    pub source_downs: Vec<Conv1d>,
    pub source_resblocks: Vec<ResBlockWeights>,
    pub resblocks: Vec<ResBlockWeights>,
    pub conv_post: Conv1d,
    pub f0: F0Weights,
}

impl HiFTWeights {
    pub fn load(reader: &GgufReader) -> Result<Self, Error> {
        let source_w = reader.tensor_checked("m_source.l_linear.weight", &[1, 9])?;
        let source_b = reader.vec("m_source.l_linear.bias", 1)?[0];
        let conv_pre = reader.conv("conv_pre", 512, 80, 5)?;
        let up_specs = [(256usize, 512usize, 16usize), (128, 256, 11), (64, 128, 7)];
        let mut ups = Vec::with_capacity(3);
        for (index, (out_ch, in_ch, k)) in up_specs.into_iter().enumerate() {
            ups.push(reader.conv(&format!("ups.{index}"), out_ch, in_ch, k)?);
        }
        let down_specs = [(256usize, 18usize, 30usize), (128, 18, 6), (64, 18, 1)];
        let mut source_downs = Vec::with_capacity(3);
        for (index, (out_ch, in_ch, k)) in down_specs.into_iter().enumerate() {
            source_downs.push(reader.conv(&format!("source_downs.{index}"), out_ch, in_ch, k)?);
        }
        let mut source_resblocks = Vec::with_capacity(3);
        for (index, channels) in [256usize, 128, 64].into_iter().enumerate() {
            source_resblocks.push(ResBlockWeights::load(
                reader,
                &format!("source_resblocks.{index}"),
                channels,
            )?);
        }
        let mut resblocks = Vec::with_capacity(9);
        for stage in 0..3 {
            let channels = [256usize, 128, 64][stage];
            for sub in 0..3 {
                let index = stage * 3 + sub;
                resblocks.push(ResBlockWeights::load(
                    reader,
                    &format!("resblocks.{index}"),
                    channels,
                )?);
            }
        }
        let conv_post = reader.conv("conv_post", 18, 64, 7)?;
        let mut condnet = Vec::with_capacity(5);
        condnet.push(reader.conv_f64("f0_predictor.condnet.0", 512, 80, 4)?);
        for index in [2usize, 4, 6, 8] {
            condnet.push(reader.conv_f64(&format!("f0_predictor.condnet.{index}"), 512, 512, 3)?);
        }
        let classifier_w = reader
            .tensor_checked("f0_predictor.classifier.weight", &[1, 512])?
            .into_iter()
            .map(f64::from)
            .collect();
        let classifier_b = reader.vec("f0_predictor.classifier.bias", 1)?[0] as f64;
        Ok(Self {
            source_w,
            source_b,
            conv_pre,
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post,
            f0: F0Weights {
                condnet,
                classifier_w,
                classifier_b,
            },
        })
    }
}

//! The five token2wav GGUF artifacts bound once into device tensors.

use std::collections::HashMap;

use magnitude_artifacts::gguf::GgufArtifact;
use seismic::{Charges, Element, Tensor};

pub(crate) struct Token2WavArtifacts<'a> {
    pub encoder: &'a GgufArtifact,
    pub flow: &'a GgufArtifact,
    pub extra: &'a GgufArtifact,
    pub hift: &'a GgufArtifact,
    pub prompt: &'a GgufArtifact,
}

pub(crate) struct WeightBank {
    tensors: HashMap<String, Tensor>,
}

impl WeightBank {
    pub(crate) fn load(
        artifacts: &Token2WavArtifacts<'_>,
        charges: &Charges,
    ) -> Result<Self, String> {
        let mut bank = Self {
            tensors: HashMap::new(),
        };
        bank.load_encoder(artifacts.encoder, charges)?;
        bank.load_extra(artifacts.extra, charges)?;
        bank.load_flow(artifacts.flow, charges)?;
        bank.load_hift(artifacts.hift, charges)?;
        Ok(bank)
    }

    pub(crate) fn get(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("the token2wav weight bank has no {name:?}"))
    }

    fn insert(&mut self, name: String, tensor: Tensor) {
        self.tensors.insert(name, tensor);
    }

    fn load_as(
        &mut self,
        artifact: &GgufArtifact,
        name: &str,
        device_shape: &[u64],
        charges: &Charges,
    ) -> Result<(), String> {
        let slice = artifact
            .tensor(name)
            .map_err(|error| format!("token2wav weight {name:?}: {error}"))?;
        let stored: u64 = slice.shape.iter().product();
        let wanted: u64 = device_shape.iter().product();
        if stored != wanted {
            return Err(format!(
                "token2wav weight {name:?} has shape {:?}, expected {device_shape:?}",
                slice.shape
            ));
        }
        if slice.encoding != magnitude_artifacts::gguf::Encoding::F32 {
            return Err(format!(
                "token2wav weight {name:?} has encoding {:?}, expected F32",
                slice.encoding
            ));
        }
        let bytes = slice
            .read()
            .map_err(|error| format!("token2wav weight {name:?}: {error}"))?;
        let tensor = Tensor::from_host(charges, Element::f32(), device_shape, &bytes)
            .map_err(|error| format!("token2wav weight {name:?}: {error}"))?;
        self.insert(name.to_owned(), tensor);
        Ok(())
    }

    fn load_split(
        &mut self,
        artifact: &GgufArtifact,
        name: &str,
        parts: usize,
        out: usize,
        input: Option<usize>,
        charges: &Charges,
    ) -> Result<(), String> {
        let slice = artifact
            .tensor(name)
            .map_err(|error| format!("token2wav weight {name:?}: {error}"))?;
        let bytes = slice
            .read()
            .map_err(|error| format!("token2wav weight {name:?}: {error}"))?;
        let shape = match input {
            Some(k) => vec![out as u64, k as u64],
            None => vec![1, out as u64],
        };
        let per = out * input.unwrap_or(1);
        if bytes.len() != per * parts * 4 {
            return Err(format!(
                "token2wav split weight {name:?} has {} bytes for {parts} parts",
                bytes.len()
            ));
        }
        for part in 0..parts {
            let range = part * per * 4..(part + 1) * per * 4;
            let tensor = Tensor::from_host(charges, Element::f32(), &shape, &bytes[range])
                .map_err(|error| format!("token2wav split weight {name:?}: {error}"))?;
            self.insert(format!("{name}.{part}"), tensor);
        }
        Ok(())
    }

    fn load_encoder(&mut self, a: &GgufArtifact, c: &Charges) -> Result<(), String> {
        self.load_as(a, "embed.out.0.weight", &[512, 512], c)?;
        self.load_as(a, "embed.out.0.bias", &[1, 512], c)?;
        self.load_as(a, "embed.out.1.weight", &[1, 512], c)?;
        self.load_as(a, "embed.out.1.bias", &[1, 512], c)?;
        self.load_as(a, "after_norm.weight", &[1, 512], c)?;
        self.load_as(a, "after_norm.bias", &[1, 512], c)?;
        self.load_as(a, "pre_lookahead_layer.conv1.weight", &[512, 512, 4], c)?;
        self.load_as(a, "pre_lookahead_layer.conv1.bias", &[512], c)?;
        self.load_as(a, "pre_lookahead_layer.conv2.weight", &[512, 512, 3], c)?;
        self.load_as(a, "pre_lookahead_layer.conv2.bias", &[512], c)?;
        self.load_as(a, "up_layer.conv.weight", &[512, 512, 5], c)?;
        self.load_as(a, "up_layer.conv.bias", &[512], c)?;
        self.load_as(a, "up_embed.out.0.weight", &[512, 512], c)?;
        self.load_as(a, "up_embed.out.0.bias", &[1, 512], c)?;
        self.load_as(a, "up_embed.out.1.weight", &[1, 512], c)?;
        self.load_as(a, "up_embed.out.1.bias", &[1, 512], c)?;
        for group in ["encoders", "up_encoders"] {
            let count = if group == "encoders" { 6 } else { 4 };
            for i in 0..count {
                let p = format!("{group}.{i}");
                let attn = format!("{p}.self_attn");
                self.load_as(a, &format!("{attn}.pos_bias_u"), &[8, 64], c)?;
                self.load_as(a, &format!("{attn}.pos_bias_v"), &[8, 64], c)?;
                for part in ["linear_q", "linear_k", "linear_v", "linear_out"] {
                    self.load_as(a, &format!("{attn}.{part}.weight"), &[512, 512], c)?;
                    self.load_as(a, &format!("{attn}.{part}.bias"), &[1, 512], c)?;
                }
                self.load_as(a, &format!("{attn}.linear_pos.weight"), &[512, 512], c)?;
                self.load_as(a, &format!("{p}.norm_mha.weight"), &[1, 512], c)?;
                self.load_as(a, &format!("{p}.norm_mha.bias"), &[1, 512], c)?;
                self.load_as(a, &format!("{p}.norm_ff.weight"), &[1, 512], c)?;
                self.load_as(a, &format!("{p}.norm_ff.bias"), &[1, 512], c)?;
                self.load_as(a, &format!("{p}.feed_forward.w_1.weight"), &[2048, 512], c)?;
                self.load_as(a, &format!("{p}.feed_forward.w_1.bias"), &[1, 2048], c)?;
                self.load_as(a, &format!("{p}.feed_forward.w_2.weight"), &[512, 2048], c)?;
                self.load_as(a, &format!("{p}.feed_forward.w_2.bias"), &[1, 512], c)?;
            }
        }
        Ok(())
    }

    fn load_extra(&mut self, a: &GgufArtifact, c: &Charges) -> Result<(), String> {
        self.load_as(a, "input_embedding.weight", &[6561, 512], c)?;
        self.load_as(a, "spk_embed_affine_layer.weight", &[80, 192], c)?;
        self.load_as(a, "spk_embed_affine_layer.bias", &[1, 80], c)?;
        self.load_as(a, "encoder_proj.weight", &[80, 512], c)?;
        self.load_as(a, "encoder_proj.bias", &[1, 80], c)?;
        Ok(())
    }

    fn load_flow(&mut self, a: &GgufArtifact, c: &Charges) -> Result<(), String> {
        for part in ["t_embedder.mlp.0", "t_embedder.mlp.2", "in_proj"] {
            let (out, inp) = match part {
                "t_embedder.mlp.0" => (512, 256),
                _ => (512, 512),
            };
            let inp = if part == "in_proj" { 320 } else { inp };
            self.load_as(a, &format!("estimator.{part}.weight"), &[out, inp], c)?;
            self.load_as(a, &format!("estimator.{part}.bias"), &[1, out], c)?;
        }
        for i in 0..16 {
            let p = format!("estimator.blocks.{i}");
            let attn = format!("{p}.attn");
            self.load_split(
                a,
                &format!("{p}.adaLN_modulation.1.weight"),
                9,
                512,
                Some(512),
                c,
            )?;
            self.load_split(a, &format!("{p}.adaLN_modulation.1.bias"), 9, 512, None, c)?;
            for part in ["to_q", "to_k", "to_v", "proj"] {
                self.load_as(a, &format!("{attn}.{part}.weight"), &[512, 512], c)?;
                self.load_as(a, &format!("{attn}.{part}.bias"), &[1, 512], c)?;
            }
            for part in ["q_norm", "k_norm"] {
                self.load_as(a, &format!("{attn}.{part}.weight"), &[1, 64], c)?;
                self.load_as(a, &format!("{attn}.{part}.bias"), &[1, 64], c)?;
            }
            for (part, out, inp) in [("mlp.fc1", 2048, 512), ("mlp.fc2", 512, 2048)] {
                self.load_as(a, &format!("{p}.{part}.weight"), &[out, inp], c)?;
                self.load_as(a, &format!("{p}.{part}.bias"), &[1, out], c)?;
            }
            for part in ["conv.block.1", "conv.block.6"] {
                self.load_as(a, &format!("{p}.{part}.weight"), &[512, 512, 3], c)?;
                self.load_as(a, &format!("{p}.{part}.bias"), &[512], c)?;
            }
            self.load_as(a, &format!("{p}.conv.block.3.weight"), &[1, 512], c)?;
            self.load_as(a, &format!("{p}.conv.block.3.bias"), &[1, 512], c)?;
        }
        self.load_split(
            a,
            "estimator.final_layer.adaLN_modulation.1.weight",
            2,
            512,
            Some(512),
            c,
        )?;
        self.load_split(
            a,
            "estimator.final_layer.adaLN_modulation.1.bias",
            2,
            512,
            None,
            c,
        )?;
        self.load_as(a, "estimator.final_layer.linear.weight", &[80, 512], c)?;
        self.load_as(a, "estimator.final_layer.linear.bias", &[1, 80], c)?;
        Ok(())
    }

    fn load_hift(&mut self, a: &GgufArtifact, c: &Charges) -> Result<(), String> {
        self.load_as(a, "m_source.l_linear.weight", &[1, 9], c)?;
        self.load_as(a, "m_source.l_linear.bias", &[1], c)?;
        self.load_as(a, "conv_pre.weight", &[512, 80, 5], c)?;
        self.load_as(a, "conv_pre.bias", &[512], c)?;
        for (i, out, inp, k) in [(0, 256, 512, 16), (1, 128, 256, 11), (2, 64, 128, 7)] {
            self.load_as(a, &format!("ups.{i}.weight"), &[out, inp, k], c)?;
            self.load_as(a, &format!("ups.{i}.bias"), &[out], c)?;
        }
        for (i, out, k) in [(0, 256, 30), (1, 128, 6), (2, 64, 1)] {
            self.load_as(a, &format!("source_downs.{i}.weight"), &[out, 18, k], c)?;
            self.load_as(a, &format!("source_downs.{i}.bias"), &[out], c)?;
        }
        for i in 0..3 {
            let ch = [256u64, 128, 64][i];
            let p = format!("source_resblocks.{i}");
            let taps = [7u64, 7, 11][i];
            for sub in 0..3 {
                for which in ["convs1", "convs2"] {
                    self.load_as(a, &format!("{p}.{which}.{sub}.weight"), &[ch, ch, taps], c)?;
                    self.load_as(a, &format!("{p}.{which}.{sub}.bias"), &[ch], c)?;
                }
                self.load_as(a, &format!("{p}.activations1.{sub}.alpha"), &[ch], c)?;
                self.load_as(a, &format!("{p}.activations2.{sub}.alpha"), &[ch], c)?;
            }
        }
        for i in 0..9 {
            let ch = [256u64, 128, 64][i / 3];
            let p = format!("resblocks.{i}");
            let taps = [3u64, 7, 11][i % 3];
            for sub in 0..3 {
                for which in ["convs1", "convs2"] {
                    self.load_as(a, &format!("{p}.{which}.{sub}.weight"), &[ch, ch, taps], c)?;
                    self.load_as(a, &format!("{p}.{which}.{sub}.bias"), &[ch], c)?;
                }
                self.load_as(a, &format!("{p}.activations1.{sub}.alpha"), &[ch], c)?;
                self.load_as(a, &format!("{p}.activations2.{sub}.alpha"), &[ch], c)?;
            }
        }
        self.load_as(a, "conv_post.weight", &[18, 64, 7], c)?;
        self.load_as(a, "conv_post.bias", &[18], c)?;
        self.load_as(a, "f0_predictor.condnet.0.weight", &[512, 80, 4], c)?;
        self.load_as(a, "f0_predictor.condnet.0.bias", &[512], c)?;
        for i in [2, 4, 6, 8] {
            self.load_as(
                a,
                &format!("f0_predictor.condnet.{i}.weight"),
                &[512, 512, 3],
                c,
            )?;
            self.load_as(a, &format!("f0_predictor.condnet.{i}.bias"), &[512], c)?;
        }
        self.load_as(a, "f0_predictor.classifier.weight", &[1, 512], c)?;
        self.load_as(a, "f0_predictor.classifier.bias", &[1, 1], c)?;
        Ok(())
    }
}

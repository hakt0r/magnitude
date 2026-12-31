//! Prompt caches and per-session streaming state tensors for token2wav.

use magnitude_artifacts::gguf::GgufArtifact;
use seismic::{Charges, Element, Tensor};

pub(crate) struct PromptTensors {
    pub(crate) conformer: Tensor,
    pub(crate) flow: Tensor,
    pub(crate) spk: Tensor,
}

pub(crate) struct Caches {
    pub(crate) tail: Tensor,
    pub(crate) pre_cache: Tensor,
    pub(crate) up_cache: Tensor,
    pub(crate) flow_ring: Tensor,
    pub(crate) flow_cnn1: Tensor,
    pub(crate) flow_cnn2: Tensor,
    initial: Vec<(&'static str, Vec<u8>)>,
}

fn read_f32(artifact: &GgufArtifact, name: &str, shape: &[u64]) -> Result<Vec<f32>, String> {
    let slice = artifact
        .tensor(name)
        .map_err(|error| format!("token2wav prompt {name:?}: {error}"))?;
    let actual: Vec<u64> = slice.shape.clone();
    let expected: u64 = shape.iter().product();
    let found: u64 = actual.iter().product();
    if expected != found {
        return Err(format!(
            "token2wav prompt {name:?} has shape {actual:?}, expected {shape:?}"
        ));
    }
    let bytes = slice
        .read()
        .map_err(|error| format!("token2wav prompt {name:?}: {error}"))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn tensor(charges: &Charges, shape: &[u64], values: Option<&[f32]>) -> Result<Tensor, String> {
    match values {
        Some(values) => Tensor::from_host(charges, Element::f32(), shape, &bytes_of(values))
            .map_err(|error| error.to_string()),
        None => Tensor::zeros(charges, Element::f32(), shape).map_err(|error| error.to_string()),
    }
}

pub(crate) fn load_prompt(
    prompt: &GgufArtifact,
    charges: &Charges,
) -> Result<PromptTensors, String> {
    let conformer = tensor(
        charges,
        &[10, 8, 302, 128],
        Some(&read_f32(
            prompt,
            "prompt_cache.conformer_att_cache",
            &[10, 8, 302, 128],
        )?),
    )?;
    let flow = tensor(
        charges,
        &[2, 640, 302, 128],
        Some(&read_f32(
            prompt,
            "prompt_cache.estimator_att_cache",
            &[2, 640, 302, 128],
        )?),
    )?;
    let spk = tensor(
        charges,
        &[1, 192],
        Some(&read_f32(prompt, "prompt_cache.spk_cb", &[1, 192])?),
    )?;
    Ok(PromptTensors {
        conformer,
        flow,
        spk,
    })
}

pub(crate) fn build_caches(prompt: &GgufArtifact, charges: &Charges) -> Result<Caches, String> {
    let cnn = read_f32(prompt, "prompt_cache.conformer_cnn_cache", &[1, 6, 512])?;
    let mut pre = vec![0.0f32; 2 * 2 * 512];
    let mut up = vec![0.0f32; 2 * 4 * 512];
    let mut pre_initial = vec![0.0f32; 2 * 2 * 512];
    let mut up_initial = vec![0.0f32; 2 * 4 * 512];
    for t in 0..2 {
        for c in 0..512 {
            let value = cnn[t * 512 + c];
            pre[(0 * 2 + 0) * 2 * 512 + t * 512 + c] = value;
            pre_initial[t * 512 + c] = value;
        }
    }
    for t in 0..4 {
        for c in 0..512 {
            let value = cnn[(t + 2) * 512 + c];
            up[(0 * 2 + 0) * 4 * 512 + t * 512 + c] = value;
            up_initial[t * 512 + c] = value;
        }
    }
    let pre_cache = tensor(charges, &[1, 1, 1, 2, 2, 512], Some(&pre))?;
    let up_cache = tensor(charges, &[1, 1, 1, 2, 4, 512], Some(&up))?;
    let ecnn = read_f32(
        prompt,
        "prompt_cache.estimator_cnn_cache",
        &[2, 80, 2, 1024],
    )?;
    let cache_shape = [2u64, 5, 16, 2, 2, 512];
    let total: usize = cache_shape.iter().product::<u64>() as usize;
    let mut cnn1 = vec![0.0f32; total];
    let mut cnn2 = vec![0.0f32; total];
    let mut initial1 = vec![0.0f32; total];
    let mut initial2 = vec![0.0f32; total];
    for b in 0..2usize {
        for step in 0..5usize {
            for layer in 0..16usize {
                let sd = step * 16 + layer;
                for t in 0..2usize {
                    for c in 0..1024usize {
                        let value = ecnn[(((b * 80 + sd) * 2 + t) * 1024) + c];
                        let index =
                            (((((b * 5 + step) * 16 + layer) * 2 + 0) * 2 + t) * 512) + (c % 512);
                        if c < 512 {
                            cnn1[index] = value;
                        } else {
                            cnn2[index] = value;
                        }
                    }
                }
            }
        }
    }
    initial1.copy_from_slice(&cnn1);
    initial2.copy_from_slice(&cnn2);
    let flow_cnn1 = tensor(charges, &cache_shape, Some(&cnn1))?;
    let flow_cnn2 = tensor(charges, &cache_shape, Some(&cnn2))?;
    let tail = Tensor::zeros(charges, Element::f32(), &[10, 8, 256, 128])
        .map_err(|error| error.to_string())?;
    let flow_ring = Tensor::zeros(charges, Element::f32(), &[2, 640, 384, 128])
        .map_err(|error| error.to_string())?;
    let initial = vec![
        ("pre", bytes_of(&pre_initial)),
        ("up", bytes_of(&up_initial)),
        ("cnn1", bytes_of(&initial1)),
        ("cnn2", bytes_of(&initial2)),
    ];
    Ok(Caches {
        tail,
        pre_cache,
        up_cache,
        flow_ring,
        flow_cnn1,
        flow_cnn2,
        initial,
    })
}

impl Caches {
    pub(crate) fn restore(&mut self) -> Result<(), String> {
        let initial = std::mem::take(&mut self.initial);
        for (name, bytes) in &initial {
            let tensor = match *name {
                "pre" => &mut self.pre_cache,
                "up" => &mut self.up_cache,
                "cnn1" => &mut self.flow_cnn1,
                _ => &mut self.flow_cnn2,
            };
            tensor
                .write_from_host(bytes)
                .map_err(|error| error.to_string())?;
        }
        self.initial = initial;
        Ok(())
    }
}

use crate::error::Error;
use crate::layer::{rms_norm_rows, LayerCache, LlamaLayer};
use crate::rope::Rope;
use crate::weights::GgufReader;
use crate::{HIDDEN, NUM_LAYERS, RMS_EPS};

pub(crate) struct LlamaWeights {
    layers: Vec<LlamaLayer>,
    output_norm: Vec<f32>,
}

pub(crate) struct LlamaCache {
    layers: Vec<LayerCache>,
    seq_len: usize,
}

impl LlamaCache {
    pub(crate) fn new() -> Self {
        Self {
            layers: (0..NUM_LAYERS).map(|_| LayerCache::new()).collect(),
            seq_len: 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.clear();
        }
        self.seq_len = 0;
    }

    pub(crate) fn seq_len(&self) -> usize {
        self.seq_len
    }
}

impl LlamaWeights {
    pub(crate) fn load(reader: &GgufReader) -> Result<Self, Error> {
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for index in 0..NUM_LAYERS {
            layers.push(LlamaLayer::load(reader, index)?);
        }
        let output_norm = reader.vec("output_norm.weight", HIDDEN)?;
        Ok(Self {
            layers,
            output_norm,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &[f32],
        seq_len: usize,
        start_pos: usize,
        cache: &mut LlamaCache,
        rope: &Rope,
    ) -> Result<Vec<f32>, Error> {
        if seq_len == 0 || x.len() != seq_len * HIDDEN {
            return Err(Error::Invalid(format!(
                "llama input has {} values for seq_len {seq_len}",
                x.len()
            )));
        }
        if cache.seq_len != start_pos {
            return Err(Error::Invalid(format!(
                "llama cache length {} does not match position {start_pos}",
                cache.seq_len
            )));
        }
        let mut hidden = x.to_vec();
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward(&mut hidden, seq_len, start_pos, layer_cache, rope);
        }
        cache.seq_len += seq_len;
        Ok(rms_norm_rows(
            &hidden,
            seq_len,
            HIDDEN,
            &self.output_norm,
            RMS_EPS,
        ))
    }
}

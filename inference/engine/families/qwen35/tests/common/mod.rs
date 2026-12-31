use magnitude_artifacts::gguf::{
    ByteOrder, Directory, Encoding, Metadata, Scalar, TensorDescriptor, Value,
};

pub struct AudioSpec {
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub ffn: u64,
    pub output_hidden: u64,
    pub n_mel: u64,
    pub mel_bins: u64,
    pub pool_step: u64,
}

impl Default for AudioSpec {
    fn default() -> Self {
        Self {
            hidden: 1024,
            layers: 24,
            heads: 16,
            ffn: 4096,
            output_hidden: 2048,
            n_mel: 80,
            mel_bins: 201,
            pool_step: 5,
        }
    }
}

pub fn audio_header(spec: &AudioSpec) -> Directory {
    let mut metadata = vec![
        Metadata {
            name: "general.architecture".into(),
            value: Value::Scalar(Scalar::String("whisper".into())),
        },
        Metadata {
            name: "filters".into(),
            value: Value::Array(vec![0.0f64; (spec.n_mel * spec.mel_bins) as usize].into()),
        },
    ];
    for (name, value) in [
        ("d_model", spec.hidden),
        ("encoder_layers", spec.layers),
        ("num_hidden_layers", spec.layers),
        ("encoder_attention_heads", spec.heads),
        ("encoder_ffn_dim", spec.ffn),
        ("audio_pool_step", spec.pool_step),
        ("n_mel", spec.n_mel),
        ("n_fft", spec.mel_bins),
        ("use_f16", 1),
    ] {
        metadata.push(Metadata {
            name: name.into(),
            value: Value::Scalar(Scalar::Unsigned(value)),
        });
    }
    let mut tensors = Vec::new();
    let mut add = |name: String, shape: &[u64], encoding: Encoding| {
        let bytes = shape.iter().product::<u64>()
            * match encoding {
                Encoding::F16 => 2,
                _ => 4,
            };
        tensors.push(TensorDescriptor {
            name,
            shape: shape.into(),
            encoding,
            offset: 0,
            nbytes: bytes,
        });
    };
    let hidden = spec.hidden;
    let n_mel = spec.n_mel;
    let ffn = spec.ffn;
    add(
        "encoder.conv1.weight".into(),
        &[hidden, n_mel, 3],
        Encoding::F16,
    );
    add("encoder.conv1.bias".into(), &[hidden, 1], Encoding::F32);
    add(
        "encoder.conv2.weight".into(),
        &[hidden, hidden, 3],
        Encoding::F16,
    );
    add("encoder.conv2.bias".into(), &[hidden, 1], Encoding::F32);
    add(
        "encoder.positional_embedding".into(),
        &[1500, hidden],
        Encoding::F32,
    );
    add("encoder.ln_post.weight".into(), &[hidden], Encoding::F32);
    add("encoder.ln_post.bias".into(), &[hidden], Encoding::F32);
    for layer in 0..spec.layers {
        let p = format!("encoder.blocks.{layer}");
        for (name, shape, encoding) in [
            ("attn_ln.weight", vec![hidden], Encoding::F32),
            ("attn_ln.bias", vec![hidden], Encoding::F32),
            ("mlp_ln.weight", vec![hidden], Encoding::F32),
            ("mlp_ln.bias", vec![hidden], Encoding::F32),
            ("attn.query.weight", vec![hidden, hidden], Encoding::F16),
            ("attn.query.bias", vec![hidden], Encoding::F32),
            ("attn.key.weight", vec![hidden, hidden], Encoding::F16),
            ("attn.value.weight", vec![hidden, hidden], Encoding::F16),
            ("attn.value.bias", vec![hidden], Encoding::F32),
            ("attn.out.weight", vec![hidden, hidden], Encoding::F16),
            ("attn.out.bias", vec![hidden], Encoding::F32),
            ("mlp.0.weight", vec![ffn, hidden], Encoding::F16),
            ("mlp.0.bias", vec![ffn], Encoding::F32),
            ("mlp.2.weight", vec![hidden, ffn], Encoding::F16),
            ("mlp.2.bias", vec![hidden], Encoding::F32),
        ] {
            add(format!("{p}.{name}"), &shape, encoding);
        }
    }
    let out = spec.output_hidden;
    add(
        "audio_projector.linear1.weight".into(),
        &[out, hidden],
        Encoding::F16,
    );
    add("audio_projector.linear1.bias".into(), &[out], Encoding::F32);
    add(
        "audio_projector.linear2.weight".into(),
        &[out, out],
        Encoding::F16,
    );
    add("audio_projector.linear2.bias".into(), &[out], Encoding::F32);
    Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        data_offset: 0,
        metadata,
        tensors,
    }
}

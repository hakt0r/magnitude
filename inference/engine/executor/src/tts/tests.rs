//! TTS component tests.
use super::*;
use crate::domain::fixtures::loaded::write_gguf_tensors_with;
use magnitude_artifacts::gguf::{Encoding, GgufArtifact, TensorDescriptor};
use magnitude_family_contracts::{ActivationDType, TtsLayer, TtsLinear, WeightDescriptor};
use seismic::BackendName;

fn weight(name: &str, shape: &[u64]) -> WeightDescriptor {
    WeightDescriptor::stored(name, shape.to_vec())
}

fn linear(name: &str, outputs: u64, inputs: u64, bias: bool) -> TtsLinear {
    TtsLinear {
        weight: weight(&format!("{name}.weight"), &[outputs, inputs]),
        bias: bias.then(|| weight(&format!("{name}.bias"), &[outputs])),
    }
}

const HIDDEN: u64 = 128;
const INTERMEDIATE: u64 = 64;
const HEAD_WIDTH: u64 = 64;

fn description() -> TtsDescription {
    let layer = TtsLayer {
        attention_norm: weight("blk.0.attn_norm.weight", &[HIDDEN]),
        feed_forward_norm: weight("blk.0.ffn_norm.weight", &[HIDDEN]),
        query: linear("blk.0.attn_q", HIDDEN, HIDDEN, false),
        key: linear("blk.0.attn_k", HIDDEN, HIDDEN, false),
        value: linear("blk.0.attn_v", HIDDEN, HIDDEN, false),
        output: linear("blk.0.attn_output", HIDDEN, HIDDEN, false),
        gate: linear("blk.0.ffn_gate", INTERMEDIATE, HIDDEN, false),
        up: linear("blk.0.ffn_up", INTERMEDIATE, HIDDEN, false),
        down: linear("blk.0.ffn_down", HIDDEN, INTERMEDIATE, false),
    };
    TtsDescription {
        activation_dtype: ActivationDType::BF16,
        hidden: HIDDEN,
        intermediate: INTERMEDIATE,
        layers: vec![layer],
        heads: HIDDEN / HEAD_WIDTH,
        head_width: HEAD_WIDTH,
        context_limit: 8,
        projector_input: 4,
        text_vocabulary: 8,
        audio_vocabulary: 6,
        rope_base: 10_000.0,
        rms_epsilon: 1e-5,
        condition_epsilon: 1e-12,
        text_eos: 6,
        audio_bos: 7,
        audio_eos: 5,
        max_new_tokens: 2,
        temperature: 1.0,
        repetition_penalty: 1.0,
        output_norm: weight("output_norm.weight", &[HIDDEN]),
        text_embedding: weight("emb_text.weight", &[8, HIDDEN]),
        audio_embedding: weight("emb_code.0.weight", &[6, HIDDEN]),
        audio_head: weight("head_code.0.weight", &[6, HIDDEN]),
        projector: vec![
            linear("projector_semantic.linear1", HIDDEN, 4, true),
            linear("projector_semantic.linear2", HIDDEN, HIDDEN, true),
        ],
        token2wav: None,
    }
}

fn tensors(description: &TtsDescription) -> Vec<TensorDescriptor> {
    let mut out = Vec::new();
    let mut add = |name: &str, shape: &[u64], encoding: Encoding| {
        let elements = shape.iter().product::<u64>();
        let bytes = elements * if encoding == Encoding::F16 { 2 } else { 4 };
        out.push(TensorDescriptor {
            name: name.to_owned(),
            shape: shape.to_vec(),
            encoding,
            offset: 0,
            nbytes: bytes,
        });
    };
    let layer = &description.layers[0];
    add(
        &layer.attention_norm.name,
        &layer.attention_norm.shape,
        Encoding::F32,
    );
    add(
        &layer.feed_forward_norm.name,
        &layer.feed_forward_norm.shape,
        Encoding::F32,
    );
    for linear in [
        &layer.query,
        &layer.key,
        &layer.value,
        &layer.output,
        &layer.gate,
        &layer.up,
        &layer.down,
    ] {
        add(&linear.weight.name, &linear.weight.shape, Encoding::F16);
    }
    add("output_norm.weight", &[HIDDEN], Encoding::F32);
    add(
        &description.text_embedding.name,
        &description.text_embedding.shape,
        Encoding::F16,
    );
    add(
        &description.audio_embedding.name,
        &description.audio_embedding.shape,
        Encoding::F16,
    );
    add(
        &description.audio_head.name,
        &description.audio_head.shape,
        Encoding::F16,
    );
    for stage in &description.projector {
        add(&stage.weight.name, &stage.weight.shape, Encoding::F16);
        if let Some(bias) = &stage.bias {
            add(&bias.name, &bias.shape, Encoding::F32);
        }
    }
    out
}

fn devices() -> Vec<seismic::Device> {
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let mut out =
        vec![crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("CPU opens")];
    if !matches!(
        seismic::testing::requested_backend(),
        Some(BackendName::Cpu)
    ) {
        if let Ok(device) = crate::test_support::open_backend(&catalog, BackendName::Vulkan) {
            out.push(device);
        }
    }
    out
}

#[test]
fn condition_and_generation_match_on_cpu_and_vulkan() {
    let description = description();
    description.validate().unwrap();
    let path = std::env::temp_dir().join(format!(
        "magnitude-tts-component-{}.gguf",
        std::process::id()
    ));
    write_gguf_tensors_with(&tensors(&description), &path, &|name, _| {
        Some(if name == "emb_text.weight" { 0.5 } else { 0.0 })
    });
    let artifact = GgufArtifact::open(&path).unwrap();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let mut engine = TtsEngine::open(&device, &charges, &artifact, &description).unwrap();
        let row = engine
            .condition
            .run(&engine.charges, &[0.0; 4], 2, false)
            .unwrap();
        assert!(
            row.iter().all(|value| (*value - 0.5).abs() < 1e-3),
            "{:?} condition row {row:?}",
            device.backend()
        );
        let spoken = engine
            .condition
            .run(&engine.charges, &[1.0, 2.0, 3.0, 4.0], 2, true)
            .unwrap();
        assert!(
            spoken.iter().all(|value| (*value - 0.5).abs() < 1e-3),
            "{:?} spoken row {spoken:?}",
            device.backend()
        );
        let tokens = [TtsConditionToken {
            token: 2,
            hidden: None,
        }];
        let chunk = engine
            .run_chunk(
                &TtsChunkInput {
                    tokens: &tokens,
                    end_of_turn: false,
                },
                Some(TtsSampling {
                    temperature: 0.0,
                    repetition_penalty: 1.0,
                    seed: 1,
                }),
            )
            .unwrap();
        assert_eq!(chunk.audio_tokens, vec![0], "{:?}", device.backend());
        assert_eq!(chunk.hidden.len(), HIDDEN as usize);
        assert_eq!(engine.position, 3);
        engine.reset();
        assert_eq!(engine.position, 0);
    }
    drop(artifact);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn real_tts_gguf_runs_when_configured() {
    let Some(path) = std::env::var_os("MAGNITUDE_TTS_GGUF") else {
        return;
    };
    let artifact = GgufArtifact::open(&path).expect("the TTS GGUF opens");
    let description = magnitude_family_qwen35::minicpm::tts::describe_tts(artifact.directory())
        .expect("the TTS GGUF describes");
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let mut devices = Vec::new();
    if !matches!(
        seismic::testing::requested_backend(),
        Some(BackendName::Cpu)
    ) {
        if let Ok(device) = crate::test_support::open_backend(&catalog, BackendName::Vulkan) {
            devices.push(device);
        }
    }
    devices.push(crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("CPU opens"));
    for device in devices {
        let charges = seismic::Charges::tally(&device);
        let mut engine = TtsEngine::open(&device, &charges, &artifact, &description).unwrap();
        let zeros = vec![0.0f32; description.projector_input as usize];
        let first = engine
            .condition
            .run(&engine.charges, &zeros, 10, false)
            .unwrap();
        let second = engine
            .condition
            .run(&engine.charges, &zeros, 11, false)
            .unwrap();
        assert_eq!(first.len(), description.hidden as usize);
        assert!(first.iter().all(|value| value.is_finite()));
        assert!(first.iter().zip(&second).any(|(a, b)| (a - b).abs() > 1e-6));
        let tokens = [TtsConditionToken {
            token: 10,
            hidden: None,
        }];
        let chunk = engine
            .run_chunk(
                &TtsChunkInput {
                    tokens: &tokens,
                    end_of_turn: true,
                },
                Some(TtsSampling {
                    temperature: 0.0,
                    repetition_penalty: 1.0,
                    seed: 1,
                }),
            )
            .unwrap();
        assert!(
            chunk.audio_tokens.len() <= description.max_new_tokens as usize,
            "{:?} tokens {:?}",
            device.backend(),
            chunk.audio_tokens
        );
        assert!(chunk
            .audio_tokens
            .iter()
            .all(|token| u64::from(*token) < description.audio_eos));
        assert_eq!(chunk.hidden.len(), description.hidden as usize);
    }
}

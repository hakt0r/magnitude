//! Token2wav component checks: the real-GGUF golden fixture and the
//! streaming session policy lengths.

use std::path::PathBuf;

use magnitude_artifacts::gguf::GgufArtifact;

use super::{Token2WavArtifacts, Token2WavConfig, Token2WavEngine};
use crate::tts::{TtsChunkInput, TtsConditionToken, TtsEngine, TtsSampling};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("token2wav")
}

fn load_npy_f32(path: &PathBuf) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).expect("read npy");
    assert!(bytes.len() > 10, "npy too short");
    assert!(&bytes[..6] == b"\x93NUMPY", "bad npy magic");
    let major = bytes[6];
    let (header_len, header_start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        )
    };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .expect("npy header utf8");
    assert!(
        header.contains("'<f4'") || header.contains("\"<f4\""),
        "unexpected dtype: {header}"
    );
    let shape_start = header.find('(').expect("shape open");
    let shape_end = header.find(')').expect("shape close");
    let shape: Vec<usize> = header[shape_start + 1..shape_end]
        .split(',')
        .filter_map(|part| part.trim().parse::<usize>().ok())
        .collect();
    let data_start = header_start + header_len;
    let data = &bytes[data_start..];
    assert_eq!(data.len() % 4, 0, "bad npy payload");
    let values: Vec<f32> = data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let expected: usize = shape.iter().product();
    assert_eq!(values.len(), expected, "npy length mismatch");
    (shape, values)
}

fn stats(label: &str, ours: &[f32], golden: &[f32]) -> f32 {
    assert_eq!(ours.len(), golden.len(), "{label} length mismatch");
    let mut max_abs = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (&a, &b) in ours.iter().zip(golden) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_sq += (d as f64) * (d as f64);
    }
    let diff_rms = (sum_sq / ours.len() as f64).sqrt();
    println!(
        "{label}: len {} max_abs {max_abs:.6e} diff_rms {diff_rms:.6e}",
        ours.len()
    );
    max_abs
}

fn devices() -> Vec<(String, seismic::Device)> {
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    if let Some(requested) = seismic::testing::requested_backend() {
        let device = crate::test_support::open_backend(&catalog, requested)
            .expect("the requested backend opens");
        return vec![(format!("{requested:?}").to_lowercase(), device)];
    }
    let mut out = Vec::new();
    if let Ok(device) = crate::test_support::open_backend(&catalog, seismic::BackendName::Vulkan) {
        out.push(("vulkan".to_owned(), device));
    }
    out.push((
        "cpu".to_owned(),
        crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).expect("CPU opens"),
    ));
    out
}

#[test]
fn golden_default_voice() {
    let Ok(model_dir) = std::env::var("MAGNITUDE_TOKEN2WAV_DIR") else {
        println!("skipping golden test: MAGNITUDE_TOKEN2WAV_DIR not set");
        return;
    };
    let dir = PathBuf::from(model_dir);
    let encoder = GgufArtifact::open(&dir.join("encoder.gguf")).expect("encoder.gguf");
    let flow = GgufArtifact::open(&dir.join("flow_matching.gguf")).expect("flow_matching.gguf");
    let extra = GgufArtifact::open(&dir.join("flow_extra.gguf")).expect("flow_extra.gguf");
    let hift = GgufArtifact::open(&dir.join("causal_hift.gguf")).expect("causal_hift.gguf");
    let prompt = GgufArtifact::open(&dir.join("prompt_cache.gguf")).expect("prompt_cache.gguf");
    let artifacts = Token2WavArtifacts {
        encoder: &encoder,
        flow: &flow,
        extra: &extra,
        hift: &hift,
        prompt: &prompt,
    };
    let fixtures = fixtures_dir();
    let meta_text = std::fs::read_to_string(fixtures.join("token2wav_default_voice.json"))
        .expect("read golden json");
    let meta: serde_json::Value = serde_json::from_str(&meta_text).expect("parse golden json");
    let tokens: Vec<u32> = meta["tokens"]
        .as_array()
        .expect("tokens array")
        .iter()
        .map(|v| v.as_u64().expect("token int") as u32)
        .collect();
    let hift_seed = meta["hift_seed"].as_u64().expect("hift_seed");
    let n_timesteps = meta["n_timesteps"].as_u64().expect("n_timesteps") as usize;
    assert_eq!(n_timesteps, 5, "the prompt cache pins 5 Euler steps");
    let (golden_shape, golden_mel) =
        load_npy_f32(&fixtures.join("token2wav_default_voice_mel.npy"));
    assert_eq!(golden_shape, vec![1, 80, 26]);
    let (_, golden_wav) = load_npy_f32(&fixtures.join("token2wav_default_voice.npy"));
    assert_eq!(golden_wav.len(), 12_480);
    let mel_frames = 26usize;
    let mut golden_time_major = Vec::with_capacity(golden_mel.len());
    for frame in 0..mel_frames {
        for channel in 0..80usize {
            golden_time_major.push(golden_mel[channel * mel_frames + frame]);
        }
    }
    let config = Token2WavConfig {
        hift_seed,
        flow_noise_seed: 0,
        duplex_flush: false,
    };
    for (name, device) in devices() {
        let charges = seismic::Charges::tally(&device);
        let mut engine =
            Token2WavEngine::open(&device, &charges, &artifacts, config).expect("engine opens");
        let (mel, frames) = engine.synthesize_mel(&tokens).expect("mel");
        assert_eq!(frames, mel_frames, "{name} mel frames");
        let mel_max = stats(&format!("{name} mel"), &mel, &golden_time_major);
        let wav = engine.synthesize(&tokens).expect("synthesize");
        assert_eq!(wav.len(), 12_480, "{name} wav length");
        let wav_max = stats(&format!("{name} wav"), &wav, &golden_wav);
        assert!(mel_max <= 1e-4, "{name} mel max_abs {mel_max} exceeds 1e-4");
        assert!(wav_max <= 5e-3, "{name} wav max_abs {wav_max} exceeds 5e-3");
    }
}

#[test]
fn streaming_session_smoke() {
    let Ok(model_dir) = std::env::var("MAGNITUDE_TOKEN2WAV_DIR") else {
        println!("skipping streaming test: MAGNITUDE_TOKEN2WAV_DIR not set");
        return;
    };
    let dir = PathBuf::from(model_dir);
    let encoder = GgufArtifact::open(&dir.join("encoder.gguf")).expect("encoder.gguf");
    let flow = GgufArtifact::open(&dir.join("flow_matching.gguf")).expect("flow_matching.gguf");
    let extra = GgufArtifact::open(&dir.join("flow_extra.gguf")).expect("flow_extra.gguf");
    let hift = GgufArtifact::open(&dir.join("causal_hift.gguf")).expect("causal_hift.gguf");
    let prompt = GgufArtifact::open(&dir.join("prompt_cache.gguf")).expect("prompt_cache.gguf");
    let artifacts = Token2WavArtifacts {
        encoder: &encoder,
        flow: &flow,
        extra: &extra,
        hift: &hift,
        prompt: &prompt,
    };
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let device =
        crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).expect("CPU opens");
    let config = Token2WavConfig {
        hift_seed: 123,
        flow_noise_seed: 0,
        duplex_flush: false,
    };
    let charges = seismic::Charges::tally(&device);
    let mut engine =
        Token2WavEngine::open(&device, &charges, &artifacts, config).expect("engine opens");
    let chunk: Vec<u32> = (0..30u32).map(|i| 100 + i * 3).collect();
    let first = engine.push_tokens(&chunk, false).expect("first chunk");
    let tail = engine.finish().expect("finish");
    println!(
        "streaming chunks: first {} samples, tail {} samples",
        first.len(),
        tail.len()
    );
    assert!(!first.is_empty(), "first streaming chunk produced no audio");
    assert!(!tail.is_empty(), "final streaming flush produced no audio");
    assert!(first.iter().all(|v| v.is_finite()));
    assert!(tail.iter().all(|v| v.is_finite()));
    assert_eq!(
        first.len(),
        24_000,
        "one 25-token chunk plus first-chunk pad"
    );
    assert_eq!(tail.len(), 11_520, "8-token final chunk with decoder delay");
    let mut engine2 =
        Token2WavEngine::open(&device, &charges, &artifacts, config).expect("engine opens");
    engine2.reset_turn().expect("reset");
    let empty = engine2.finish().expect("empty final flush");
    println!("empty final flush: {} samples", empty.len());
    assert!(empty.iter().all(|v| v.is_finite()));
    assert_eq!(empty.len(), 7_680, "8 silence tokens at 2 mel frames each");
    let repeated = engine2.finish().expect("repeated final flush");
    assert!(repeated.is_empty(), "final flush must be idempotent");
}

#[test]
fn duplex_tts_to_token2wav_chain() {
    let Ok(model_dir) = std::env::var("MAGNITUDE_TOKEN2WAV_DIR") else {
        println!("skipping duplex chain test: MAGNITUDE_TOKEN2WAV_DIR not set");
        return;
    };
    let Ok(tts_path) = std::env::var("MAGNITUDE_TTS_GGUF") else {
        println!("skipping duplex chain test: MAGNITUDE_TTS_GGUF not set");
        return;
    };
    let dir = PathBuf::from(model_dir);
    let encoder = GgufArtifact::open(&dir.join("encoder.gguf")).expect("encoder.gguf");
    let flow = GgufArtifact::open(&dir.join("flow_matching.gguf")).expect("flow_matching.gguf");
    let extra = GgufArtifact::open(&dir.join("flow_extra.gguf")).expect("flow_extra.gguf");
    let hift = GgufArtifact::open(&dir.join("causal_hift.gguf")).expect("causal_hift.gguf");
    let prompt = GgufArtifact::open(&dir.join("prompt_cache.gguf")).expect("prompt_cache.gguf");
    let artifacts = Token2WavArtifacts {
        encoder: &encoder,
        flow: &flow,
        extra: &extra,
        hift: &hift,
        prompt: &prompt,
    };
    let tts_artifact = GgufArtifact::open(&tts_path).expect("the TTS GGUF opens");
    let description = magnitude_family_qwen35::minicpm::tts::describe_tts(tts_artifact.directory())
        .expect("the TTS GGUF describes");
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let backend = seismic::testing::requested_backend().unwrap_or(seismic::BackendName::Cpu);
    let device =
        crate::test_support::open_backend(&catalog, backend).expect("the test backend opens");
    let config = Token2WavConfig {
        duplex_flush: true,
        ..Token2WavConfig::default()
    };
    let charges = seismic::Charges::tally(&device);
    let mut t2w =
        Token2WavEngine::open(&device, &charges, &artifacts, config).expect("token2wav opens");
    let mut tts =
        TtsEngine::open(&device, &charges, &tts_artifact, &description).expect("TTS opens");
    let zeros = vec![0.0f32; description.projector_input as usize];
    let rows = [TtsConditionToken {
        token: 10,
        hidden: Some(&zeros),
    }];
    let sampling = Some(TtsSampling {
        temperature: 0.8,
        repetition_penalty: 1.05,
        seed: 7,
    });
    let first = tts
        .run_chunk(
            &TtsChunkInput {
                tokens: &rows,
                end_of_turn: false,
            },
            sampling,
        )
        .expect("first TTS chunk");
    assert!(
        first.audio_tokens.len() <= 25,
        "{}",
        first.audio_tokens.len()
    );
    let one = t2w
        .push_tokens_with(&first.audio_tokens, false, false, &[])
        .expect("first token2wav chunk");
    let second = tts
        .run_chunk(
            &TtsChunkInput {
                tokens: &rows,
                end_of_turn: false,
            },
            sampling,
        )
        .expect("second TTS chunk");
    assert_eq!(
        second.audio_tokens.len(),
        25,
        "a continuing turn fills the chunk"
    );
    let two = t2w
        .push_tokens_with(&second.audio_tokens, false, false, &[])
        .expect("second token2wav chunk");
    assert_eq!(
        two.len(),
        24_000,
        "one flowing unit is one second of 24 kHz"
    );
    let third = tts
        .run_chunk(
            &TtsChunkInput {
                tokens: &rows,
                end_of_turn: true,
            },
            sampling,
        )
        .expect("final TTS chunk");
    assert!(third.audio_tokens.len() <= 25);
    let three = t2w
        .push_tokens_with(&third.audio_tokens, true, false, &[])
        .expect("final token2wav chunk");
    let all: Vec<f32> = one.into_iter().chain(two).chain(three).collect();
    assert!(!all.is_empty());
    assert!(all.iter().all(|value| value.is_finite()));
    t2w.reset_turn().expect("turn reset");
    let reset = t2w.finish().expect("post-reset flush");
    assert!(!reset.is_empty());
    assert!(reset.iter().all(|value| value.is_finite()));
}

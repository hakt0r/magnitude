use std::path::{Path, PathBuf};

use magnitude_token2wav::{Token2Wav, Token2WavConfig};
use magnitude_tts::{SamplingParams, TtsModel};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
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

fn stats(label: &str, ours: &[f32], golden: &[f32]) -> (f32, f32, f32) {
    assert_eq!(ours.len(), golden.len(), "{label} length mismatch");
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut golden_sq = 0.0f64;
    for (&a, &b) in ours.iter().zip(golden) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d as f64;
        sum_sq += (d as f64) * (d as f64);
        golden_sq += (b as f64) * (b as f64);
    }
    let mean_abs = (sum_abs / ours.len() as f64) as f32;
    let diff_rms = (sum_sq / ours.len() as f64).sqrt() as f32;
    let golden_rms = (golden_sq / ours.len() as f64).sqrt() as f32;
    println!(
        "{label}: len {} max_abs {max_abs:.6e} mean_abs {mean_abs:.6e} diff_rms {diff_rms:.6e} golden_rms {golden_rms:.6}",
        ours.len()
    );
    (max_abs, mean_abs, diff_rms)
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn tts_paths() -> Option<(PathBuf, Option<PathBuf>)> {
    if let Some(dir) = env_path("MINICPM_O_TTS_DIR") {
        let tts = dir.join("MiniCPM-o-5_5-tts-F16.gguf");
        assert!(tts.exists(), "missing TTS GGUF at {}", tts.display());
        let projector = dir.join("MiniCPM-o-5_5-projector-F16.gguf");
        let projector = projector.exists().then_some(projector);
        return Some((tts, projector));
    }
    let tts = env_path("MINICPM_O_TTS_GGUF")?;
    let projector = env_path("MINICPM_O_TTS_PROJECTOR_GGUF");
    Some((tts, projector))
}

#[test]
fn golden_tts_chain_tokens_and_waveform() {
    let Some((tts_path, projector)) = tts_paths() else {
        println!("skipping golden test: MINICPM_O_TTS_DIR / MINICPM_O_TTS_GGUF not set");
        return;
    };
    let fixtures = fixtures_dir();
    let meta_text =
        std::fs::read_to_string(fixtures.join("tts_chain.json")).expect("read golden json");
    let meta: serde_json::Value = serde_json::from_str(&meta_text).expect("parse golden json");
    let text_ids: Vec<u32> = meta["text_ids"]
        .as_array()
        .expect("text_ids array")
        .iter()
        .map(|v| v.as_u64().expect("text id") as u32)
        .collect();
    let expected: Vec<u16> = meta["audio_tokens"]
        .as_array()
        .expect("audio_tokens array")
        .iter()
        .map(|v| v.as_u64().expect("audio token") as u16)
        .collect();
    let (hidden_shape, hidden) = load_npy_f32(&fixtures.join("tts_chain_hidden.npy"));
    assert_eq!(hidden_shape, vec![4, 2048]);

    let mut model = TtsModel::open(&tts_path, projector.as_deref()).expect("load tts model");
    let params = SamplingParams {
        greedy: true,
        max_new_token: expected.len(),
        ..SamplingParams::default()
    };
    let tokens = model
        .generate_chunk_with_inputs(&text_ids, &hidden, true, true, &params)
        .expect("generate tts tokens");
    println!("tts tokens {tokens:?}");
    assert_eq!(tokens, expected, "greedy audio tokens must match golden");

    model.reset_turn();
    let chunk_params = SamplingParams {
        greedy: true,
        max_new_token: 5,
        ..SamplingParams::default()
    };
    let chunk1 = model
        .generate_chunk_with_inputs(&[10, 20], &hidden[..2 * 2048], false, true, &chunk_params)
        .expect("chunk 1");
    assert_eq!(chunk1, vec![1499, 6486, 6486, 4299, 4299]);
    let chunk2 = model
        .generate_chunk_with_inputs(&[30, 40], &hidden[2 * 2048..], true, true, &chunk_params)
        .expect("chunk 2");
    assert_eq!(chunk2, vec![4299, 4299, 4299, 2112, 81]);
    drop(model);

    let Some(t2w_dir) = env_path("MINICPM_O_TOKEN2WAV_DIR") else {
        println!("skipping token2wav waveform check: MINICPM_O_TOKEN2WAV_DIR not set");
        return;
    };
    let config = Token2WavConfig {
        hift_seed: meta["hift_seed"].as_u64().expect("hift_seed"),
        flow_noise_seed: meta["flow_noise_seed"].as_u64().expect("flow_noise_seed"),
        n_timesteps: meta["n_timesteps"].as_u64().expect("n_timesteps") as usize,
    };
    let token2wav = Token2Wav::open_with_config(&t2w_dir, config).expect("load token2wav");
    let tokens_u32: Vec<u32> = tokens.iter().map(|&token| token as u32).collect();
    let (mel, frames) = token2wav
        .synthesize_mel(&tokens_u32)
        .expect("synthesize mel");
    let (mel_shape, golden_mel) = load_npy_f32(&fixtures.join("tts_chain_mel.npy"));
    assert_eq!(mel_shape, vec![1, 80, 20]);
    assert_eq!(frames, 20);
    let (mel_max, _, _) = stats("tts_chain mel", &mel, &golden_mel);
    assert!(mel_max <= 1e-4, "mel max_abs {mel_max} exceeds 1e-4");
    let wav = token2wav.vocode_mel(&mel, frames).expect("vocode");
    let (wav_shape, golden_wav) = load_npy_f32(&fixtures.join("tts_chain.npy"));
    assert_eq!(wav_shape, vec![9600]);
    assert_eq!(wav.len(), 9600, "tts_chain waveform length");
    let (wav_max, _, _) = stats("tts_chain wav", &wav, &golden_wav);
    assert!(wav_max <= 1e-4, "wav max_abs {wav_max} exceeds 1e-4");
}

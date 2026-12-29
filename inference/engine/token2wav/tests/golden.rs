use std::path::PathBuf;

use magnitude_token2wav::{Token2Wav, Token2WavConfig};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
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

#[test]
fn golden_default_voice() {
    let Ok(model_dir) = std::env::var("MINICPM_O_TOKEN2WAV_DIR") else {
        println!("skipping golden test: MINICPM_O_TOKEN2WAV_DIR not set");
        return;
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
    let expected_samples = meta["samples"].as_u64().expect("samples") as usize;
    let (golden_shape, golden_mel) =
        load_npy_f32(&fixtures.join("token2wav_default_voice_mel.npy"));
    let (_, golden_wav) = load_npy_f32(&fixtures.join("token2wav_default_voice.npy"));
    assert_eq!(golden_shape, vec![1, 80, 26]);
    assert_eq!(golden_wav.len(), 12480);
    assert_eq!(expected_samples, 12480);

    let config = Token2WavConfig {
        hift_seed,
        flow_noise_seed: 0,
        n_timesteps,
    };
    let model = Token2Wav::open_with_config(&model_dir, config).expect("load model");
    let (mel, mel_frames) = model.synthesize_mel(&tokens).expect("mel");
    println!("mel frames {mel_frames}");
    assert_eq!(mel.len(), golden_mel.len(), "mel element count");
    let (mel_max, _, _) = stats("mel", &mel, &golden_mel);
    let wav = model.vocode_mel(&mel, mel_frames).expect("vocode");
    assert_eq!(wav.len(), 12480, "output length must be 12480 samples");
    let (wav_max, _, _) = stats("wav", &wav, &golden_wav);
    assert!(mel_max <= 1e-4, "mel max_abs {mel_max} exceeds 1e-4");
    assert!(wav_max <= 5e-3, "wav max_abs {wav_max} exceeds 5e-3");
}

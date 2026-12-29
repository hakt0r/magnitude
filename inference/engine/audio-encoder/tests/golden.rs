use std::path::PathBuf;
use std::sync::OnceLock;

use magnitude_audio_encoder::{AudioEncoder, EncoderCache, StreamingAudioEncoder};

static ENCODER: OnceLock<Result<AudioEncoder, String>> = OnceLock::new();

fn encoder() -> Option<&'static AudioEncoder> {
    let path = std::env::var_os("MINICPM_O_AUDIO_GGUF")?;
    let path = PathBuf::from(path);
    let result =
        ENCODER.get_or_init(|| AudioEncoder::open(&path).map_err(|error| error.to_string()));
    match result {
        Ok(encoder) => Some(encoder),
        Err(error) => panic!("failed to open MINICPM_O_AUDIO_GGUF: {error}"),
    }
}

fn fixture(name: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/golden")
        .join(name);
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

fn metrics(actual: &[f32], expected: &[f32]) -> (f32, f32) {
    assert_eq!(actual.len(), expected.len(), "array lengths differ");
    let mut max_abs = 0.0f32;
    let mut squared_error = 0.0f64;
    let mut squared_reference = 0.0f64;
    for (a, e) in actual.iter().zip(expected) {
        let difference = (a - e).abs();
        if difference > max_abs {
            max_abs = difference;
        }
        squared_error += f64::from(*a - *e).powi(2);
        squared_reference += f64::from(*e).powi(2);
    }
    let rel_l2 = if squared_reference == 0.0 {
        if squared_error == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (squared_error / squared_reference).sqrt()
    };
    (max_abs, rel_l2 as f32)
}

fn assert_stage(
    name: &str,
    actual: &[f32],
    expected: &[f32],
    atol: f32,
    rtol: f32,
    rel_limit: Option<f32>,
) {
    let (max_abs, rel_l2) = metrics(actual, expected);
    let peak = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let allowed = atol + rtol * peak;
    eprintln!("{name}: max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} allowed={allowed:.3e}");
    assert!(
        max_abs <= allowed,
        "{name}: max_abs {max_abs:.3e} exceeds {allowed:.3e} (atol {atol:.3e}, rtol {rtol:.3e}, peak {peak:.3e})"
    );
    if let Some(rel_limit) = rel_limit {
        assert!(
            rel_l2 <= rel_limit,
            "{name}: rel_l2 {rel_l2:.3e} exceeds {rel_limit:.3e}"
        );
    }
}

fn assert_embedding_stage(name: &str, actual: &[f32], expected: &[f32]) {
    assert_stage(name, actual, expected, 1e-3, 1e-3, Some(5e-4));
}

#[test]
fn golden_offline_one_second() {
    let Some(encoder) = encoder() else {
        eprintln!("skip golden_offline_one_second: MINICPM_O_AUDIO_GGUF not set");
        return;
    };
    assert!(encoder.compute_mel(&[]).is_err());
    assert!(encoder.encode_offline(&[]).is_err());
    let dims = encoder.dims();
    assert_eq!(
        (
            dims.n_mel,
            dims.hidden,
            dims.output_hidden,
            dims.heads,
            dims.head_dim,
            dims.ffn,
            dims.layers,
            dims.position_rows,
            dims.pool_kernel,
            dims.pool_stride,
        ),
        (80, 1024, 2048, 16, 64, 4096, 24, 1500, 5, 5)
    );
    let pcm = fixture("pcm_1s.f32");
    let mel = encoder.compute_mel(&pcm).unwrap();
    assert_eq!((mel.n_mel(), mel.frames()), (80, 100));
    assert_stage(
        "offline mel_1s",
        mel.data(),
        &fixture("mel_1s.f32"),
        1e-3,
        0.0,
        None,
    );
    let stages = encoder.encode_mel_detailed(&mel).unwrap();
    assert_eq!(stages.frames, 50);
    assert_eq!(stages.tokens, 10);
    assert_eq!(stages.conv.len(), 50 * 1024);
    assert_eq!(stages.hidden.len(), 50 * 1024);
    assert_eq!(stages.projected.len(), 50 * 2048);
    assert_eq!(stages.embeddings.len(), 10 * 2048);
    assert_stage(
        "offline conv_1s",
        &stages.conv,
        &fixture("conv_1s.f32"),
        1e-3,
        1e-3,
        Some(5e-4),
    );
    assert_stage(
        "offline hidden_1s",
        &stages.hidden,
        &fixture("hidden_1s.f32"),
        1e-3,
        1e-3,
        Some(5e-4),
    );
    assert_stage(
        "offline projected_1s",
        &stages.projected,
        &fixture("projected_1s.f32"),
        1e-3,
        1e-3,
        Some(5e-4),
    );
    assert_embedding_stage(
        "offline embeddings_1s",
        &stages.embeddings,
        &fixture("embeddings_1s.f32"),
    );
    let embeddings = encoder.encode_offline(&pcm).unwrap();
    assert_embedding_stage(
        "offline encode_offline",
        &embeddings,
        &fixture("embeddings_1s.f32"),
    );
}

#[test]
fn golden_zero_pcm() {
    let Some(encoder) = encoder() else {
        eprintln!("skip golden_zero_pcm: MINICPM_O_AUDIO_GGUF not set");
        return;
    };
    let pcm = fixture("pcm_zero.f32");
    let mel = encoder.compute_mel(&pcm).unwrap();
    assert_stage(
        "zero mel_zero",
        mel.data(),
        &fixture("mel_zero.f32"),
        1e-3,
        0.0,
        None,
    );
    let embeddings = encoder.encode_offline(&pcm).unwrap();
    assert_eq!(embeddings.len(), 10 * 2048);
    assert_embedding_stage(
        "zero embeddings_zero",
        &embeddings,
        &fixture("embeddings_zero.f32"),
    );
}

#[test]
fn golden_streaming_three_units() {
    let Some(encoder) = encoder() else {
        eprintln!("skip golden_streaming_three_units: MINICPM_O_AUDIO_GGUF not set");
        return;
    };
    let pcm = fixture("pcm_stream.f32");
    assert_eq!(pcm.len(), 48_480);
    let first_mel = fixture("unit0_mel.f32");
    let second_mel = fixture("unit1_mel.f32");
    let third_mel = fixture("unit2_mel.f32");

    let mut processor = encoder.audio_processor().streaming().unwrap();
    let output0 = processor.push(&pcm[..16_480]).unwrap();
    assert_eq!(output0.mel.frames(), 102);
    assert_stage(
        "stream unit0 mel",
        output0.mel.data(),
        &first_mel,
        1e-3,
        0.0,
        None,
    );
    let output1 = processor.push(&pcm[16_480..32_480]).unwrap();
    assert_eq!(output1.mel.frames(), 104);
    assert_stage(
        "stream unit1 mel",
        output1.mel.data(),
        &second_mel,
        1e-3,
        0.0,
        None,
    );
    let output2 = processor.push_last(&pcm[32_480..]).unwrap();
    assert_eq!(output2.mel.frames(), 104);
    assert_stage(
        "stream unit2 mel",
        output2.mel.data(),
        &third_mel,
        1e-3,
        0.0,
        None,
    );

    let mut cache = EncoderCache::new(encoder.dims().layers);
    let unit_mels = [output0.mel, output1.mel, output2.mel];
    let mut all_embeddings = Vec::new();
    for (index, mel) in unit_mels.iter().enumerate() {
        let prefix = if index == 0 { 0 } else { 2 };
        let stages = encoder
            .encode_mel_streaming(mel, prefix, 2, &mut cache)
            .unwrap();
        assert_eq!(stages.position_offset, index * 50);
        assert_eq!(stages.frames, 50);
        assert_eq!(stages.tokens, 10);
        assert_eq!(stages.conv.len(), 50 * 1024);
        assert_eq!(stages.hidden.len(), 50 * 1024);
        assert_eq!(stages.projected.len(), 50 * 2048);
        assert_eq!(stages.embeddings.len(), 10 * 2048);
        assert_stage(
            &format!("stream unit{index} conv"),
            &stages.conv,
            &fixture(&format!("unit{index}_conv.f32")),
            1e-3,
            1e-3,
            Some(5e-4),
        );
        assert_stage(
            &format!("stream unit{index} hidden"),
            &stages.hidden,
            &fixture(&format!("unit{index}_hidden.f32")),
            1e-3,
            1e-3,
            Some(5e-4),
        );
        assert_stage(
            &format!("stream unit{index} projected"),
            &stages.projected,
            &fixture(&format!("unit{index}_projected.f32")),
            1e-3,
            1e-3,
            Some(5e-4),
        );
        assert_embedding_stage(
            &format!("stream unit{index} embeddings"),
            &stages.embeddings,
            &fixture(&format!("unit{index}_embeddings.f32")),
        );
        all_embeddings.extend_from_slice(&stages.embeddings);
    }
    assert_eq!(all_embeddings.len(), 30 * 2048);
    assert_embedding_stage(
        "stream concatenated embeddings",
        &all_embeddings,
        &fixture("stream_embeddings.f32"),
    );

    let mut stream = StreamingAudioEncoder::new(encoder).unwrap();
    assert_eq!(stream.chunk_size(), 16_480);
    let units = stream.push_chunk(&pcm).unwrap();
    assert_eq!(units.len(), 3);
    for (index, unit) in units.iter().enumerate() {
        assert_eq!(unit.index, index);
        assert_eq!(unit.tokens, 10);
        assert_eq!(unit.conv_frames, 50);
        assert_eq!(unit.mel_frames, if index == 0 { 102 } else { 104 });
        assert_eq!(unit.embeddings.len(), 10 * 2048);
        assert_embedding_stage(
            &format!("stream adapter unit{index} embeddings"),
            &unit.embeddings,
            &fixture(&format!("unit{index}_embeddings.f32")),
        );
    }
    let mut concatenated = Vec::new();
    for unit in &units {
        concatenated.extend_from_slice(&unit.embeddings);
    }
    assert_embedding_stage(
        "stream adapter concatenated embeddings",
        &concatenated,
        &fixture("stream_embeddings.f32"),
    );
    assert!(stream.finish().unwrap().is_empty());
    assert!(stream.finish().unwrap().is_empty());
    assert!(stream.push_chunk(&[]).is_err());
    assert_eq!(stream.position_offset(), 150);

    stream.reset();
    assert_eq!(stream.position_offset(), 0);
    assert_eq!(stream.chunk_size(), 16_480);
    assert!(stream.push_unit(&vec![0.0; 16_481]).is_err());
    assert_eq!(stream.position_offset(), 0);
    let mut split_units = Vec::new();
    split_units.extend(stream.push_chunk(&pcm[..10_000]).unwrap());
    assert!(split_units.is_empty());
    split_units.extend(stream.push_chunk(&pcm[10_000..]).unwrap());
    assert_eq!(split_units.len(), 3);
    let split_concat: Vec<f32> = split_units
        .iter()
        .flat_map(|unit| unit.embeddings.iter().copied())
        .collect();
    assert_embedding_stage(
        "stream split-feed embeddings",
        &split_concat,
        &fixture("stream_embeddings.f32"),
    );
}

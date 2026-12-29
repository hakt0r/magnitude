use magnitude_token2wav::{Token2Wav, Token2WavConfig};

#[test]
fn streaming_session_smoke() {
    let Ok(model_dir) = std::env::var("MINICPM_O_TOKEN2WAV_DIR") else {
        println!("skipping streaming test: MINICPM_O_TOKEN2WAV_DIR not set");
        return;
    };
    let config = Token2WavConfig {
        hift_seed: 123,
        flow_noise_seed: 0,
        n_timesteps: 5,
    };
    let model = Token2Wav::open_with_config(&model_dir, config).expect("load model");
    let mut session = model.new_session().expect("session");
    let chunk: Vec<u32> = (0..30u32).map(|i| 100 + i * 3).collect();
    let first = session.push_tokens(&chunk, false).expect("first chunk");
    let tail = session.finish().expect("finish");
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
    let mut session2 = model.new_session().expect("second session");
    session2.reset_turn();
    let empty = session2.finish().expect("empty final flush");
    println!("empty final flush: {} samples", empty.len());
    assert!(empty.iter().all(|v| v.is_finite()));
    assert_eq!(empty.len(), 7_680, "8 silence tokens at 2 mel frames each");
    let repeated = session2.finish().expect("repeated final flush");
    assert!(repeated.is_empty(), "final flush must be idempotent");
}

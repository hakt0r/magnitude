use magnitude_duplex_serve::audio::{
    decode_audio_base64, decode_raw_f32, decode_wav, encode_f32_base64, PcmFramer,
    FIRST_UNIT_SAMPLES, UNIT_SAMPLES,
};

fn wav_bytes(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let fmt_size = 16u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_size.to_le_bytes());
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits / 8)).to_le_bytes());
    out.extend_from_slice(&(channels * (bits / 8)).to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn raw_f32_base64_roundtrip() {
    let samples = vec![0.0f32, 0.5, -0.25, 1.0];
    let encoded = encode_f32_base64(&samples);
    let decoded = decode_audio_base64(&encoded).unwrap();
    assert_eq!(decoded, samples);
    assert!(decode_raw_f32(&[0, 1, 2]).is_err());
}

#[test]
fn wav_pcm16_and_float32_decode() {
    let pcm16: Vec<u8> = [0i16, 16384, -16384, 32767]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let wav = wav_bytes(1, 1, 16_000, 16, &pcm16);
    let samples = decode_wav(&wav).unwrap();
    assert!((samples[1] - 0.5).abs() < 1e-4);
    assert!((samples[2] + 0.5).abs() < 1e-4);

    let float = encode_f32_base64(&[0.25, -0.5]);
    let bytes = base64_decode(&float);
    let wav = wav_bytes(3, 1, 16_000, 32, &bytes);
    assert_eq!(decode_wav(&wav).unwrap(), vec![0.25, -0.5]);
}

fn base64_decode(value: &str) -> Vec<u8> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(value)
        .unwrap()
}

#[test]
fn wav_rejects_wrong_shape_and_encoding() {
    let data = vec![0u8; 4];
    assert!(decode_wav(&wav_bytes(1, 2, 16_000, 16, &data)).is_err());
    assert!(decode_wav(&wav_bytes(1, 1, 24_000, 16, &data)).is_err());
    assert!(decode_wav(&wav_bytes(1, 1, 16_000, 8, &data)).is_err());
    assert!(decode_wav(b"not a wave").is_err());
}

#[test]
fn framer_splits_first_unit_then_constant_units() {
    let mut framer = PcmFramer::new();
    assert!(framer.push(&vec![0.0; 1000]).is_empty());
    assert_eq!(framer.pending_samples(), 1000);
    let units = framer.push(&vec![0.0; FIRST_UNIT_SAMPLES - 1000]);
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].len(), FIRST_UNIT_SAMPLES);
    assert_eq!(framer.pending_samples(), 0);

    let units = framer.push(&vec![0.1; UNIT_SAMPLES * 2 + 123]);
    assert_eq!(units.len(), 2);
    assert_eq!(units[0].len(), UNIT_SAMPLES);
    assert_eq!(units[1].len(), UNIT_SAMPLES);
    assert_eq!(framer.pending_samples(), 123);

    let units = framer.push(&vec![0.0; UNIT_SAMPLES]);
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].len(), UNIT_SAMPLES);
    assert_eq!(framer.pending_samples(), 123);
}

#[test]
fn framer_handles_silence_and_empty_pushes() {
    let mut framer = PcmFramer::new();
    assert!(framer.push(&[]).is_empty());
    let units = framer.push(&vec![0.0; FIRST_UNIT_SAMPLES + UNIT_SAMPLES]);
    assert_eq!(units.len(), 2);
    assert_eq!(framer.pending_samples(), 0);
}

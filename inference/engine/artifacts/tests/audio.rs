use magnitude_artifacts::{
    media::{DType, PreparedMedia},
    AudioProcessor, AudioProcessorConfig, AudioStreamingConfig, AudioWindow,
};

const FILTERS: &[u8] = include_bytes!("fixtures/audio/filters.f32");
const PCM_1S: &[u8] = include_bytes!("fixtures/audio/pcm_1s.f32");
const PCM_ZERO: &[u8] = include_bytes!("fixtures/audio/pcm_zero.f32");
const PCM_STREAM: &[u8] = include_bytes!("fixtures/audio/pcm_stream.f32");
const MEL_1S: &[u8] = include_bytes!("fixtures/audio/mel_1s.f32");
const MEL_ZERO: &[u8] = include_bytes!("fixtures/audio/mel_zero.f32");
const UNIT0_MEL: &[u8] = include_bytes!("fixtures/audio/unit0_mel.f32");
const UNIT1_MEL: &[u8] = include_bytes!("fixtures/audio/unit1_mel.f32");
const UNIT2_MEL: &[u8] = include_bytes!("fixtures/audio/unit2_mel.f32");

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn config() -> AudioProcessorConfig {
    AudioProcessorConfig {
        sample_rate: 16_000,
        n_mel: 80,
        n_fft: 400,
        hop_length: 160,
        window: AudioWindow::HannPeriodic,
        log_minimum: 1e-10,
        log_floor_db: -10.0,
        dynamic_range_db: 8.0,
        normalization_offset: 4.0,
        normalization_scale: 4.0,
        filterbank: floats(FILTERS),
        streaming: AudioStreamingConfig {
            chunk_millis: 1000,
            first_chunk_millis: 1035,
            cnn_redundancy_millis: 20,
            dynamic_buffer_seconds: 5,
            sliding_window: true,
            slide_trigger_seconds: 30,
            slide_stride_seconds: 10,
            guard_seconds: 1,
        },
    }
}

fn max_abs(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max)
}

fn assert_mel(mel: &magnitude_artifacts::Mel, expected: &[f32], n_mel: usize, frames: usize) {
    assert_eq!((mel.n_mel(), mel.frames()), (n_mel, frames));
    assert!(max_abs(mel.data(), expected) <= 1e-3);
}

#[test]
fn offline_mel_matches_oracle_for_sine_and_silence() {
    let processor = AudioProcessor::new(config()).unwrap();
    let sine = processor.compute_mel(&floats(PCM_1S)).unwrap();
    assert_mel(&sine, &floats(MEL_1S), 80, 100);
    let zero = processor.compute_mel(&floats(PCM_ZERO)).unwrap();
    assert_mel(&zero, &floats(MEL_ZERO), 80, 100);
    assert!(zero.data().iter().all(|value| *value == -1.5));
}

#[test]
fn prepare_offline_produces_mel_and_valid_frames_tensors() {
    let processor = AudioProcessor::new(config()).unwrap();
    let prepared: PreparedMedia = processor.prepare_offline(&floats(PCM_1S)).unwrap();
    assert_eq!(prepared.processor(), processor.identity());
    let mel = prepared
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == "mel")
        .unwrap();
    assert_eq!(mel.dtype(), DType::F32);
    assert_eq!(mel.shape(), [80, 100]);
    assert!(max_abs(&floats(mel.data()), &floats(MEL_1S),) <= 1e-3);
    let valid = prepared
        .tensors()
        .iter()
        .find(|tensor| tensor.name() == "valid_frames")
        .unwrap();
    assert_eq!(valid.dtype(), DType::I64);
    assert_eq!(valid.shape(), [1]);
    assert_eq!(i64::from_le_bytes(valid.data().try_into().unwrap()), 100);
}

#[test]
fn streaming_mel_matches_oracle_three_unit_stream() {
    let processor = AudioProcessor::new(config()).unwrap();
    let pcm = floats(PCM_STREAM);
    let mut stream = processor.streaming().unwrap();
    assert_eq!(stream.chunk_size(), 16_480);
    assert!(stream.is_first());
    let first = stream.push(&pcm[..16_480]).unwrap();
    assert_eq!(stream.chunk_size(), 16_000);
    assert_eq!(
        (
            first.prefix_frames,
            first.suffix_frames,
            first.position_offset
        ),
        (0, 2, 0)
    );
    assert_mel(&first.mel, &floats(UNIT0_MEL), 80, 102);
    let second = stream.push(&pcm[16_480..32_480]).unwrap();
    assert_eq!(
        (
            second.prefix_frames,
            second.suffix_frames,
            second.position_offset
        ),
        (2, 2, 50)
    );
    assert_mel(&second.mel, &floats(UNIT1_MEL), 80, 104);
    let third = stream.push_last(&pcm[32_480..]).unwrap();
    assert_eq!(
        (
            third.prefix_frames,
            third.suffix_frames,
            third.position_offset
        ),
        (2, 2, 100)
    );
    assert_mel(&third.mel, &floats(UNIT2_MEL), 80, 104);
    let tail = stream.finish().unwrap();
    assert_eq!(tail.emitted_frames(), 3);
    assert_eq!(tail.position_offset, 150);
}

#[test]
fn streaming_slides_after_thirty_seconds() {
    let processor = AudioProcessor::new(config()).unwrap();
    let mut stream = processor.streaming().unwrap();
    let first_size = stream.chunk_size();
    assert_eq!(first_size, 16_480);
    let mut last = stream.push(&vec![0.0; first_size]).unwrap();
    assert_eq!(last.prefix_frames, 0);
    for _ in 1..30 {
        let next = stream.chunk_size();
        assert_eq!(next, 16_000);
        last = stream.push(&vec![0.0; next]).unwrap();
    }
    assert_eq!(last.base_frames, 1000);
    assert_eq!(last.buffer_samples, 320_480);
    assert_eq!(last.emitted_frames(), 104);
    assert_eq!(last.position_offset, 1450);
}

#[test]
fn processor_identity_covers_config_and_filterbank() {
    let one = AudioProcessor::new(config()).unwrap();
    let mut other = config();
    other.filterbank[0] += 1.0;
    let two = AudioProcessor::new(other).unwrap();
    assert_eq!(one.identity().len(), 64);
    assert_ne!(one.identity(), two.identity());
}

mod common;

use common::{audio_header, AudioSpec};
use magnitude_artifacts::gguf::{Encoding, Metadata, Scalar, TensorDescriptor, Value};
use magnitude_family_contracts::{
    ActivationDType, AudioActivation, AudioAttentionScale, WeightKind, WeightScope,
};
use magnitude_family_qwen35::minicpm::describe_audio;

fn set_unsigned(directory: &mut magnitude_artifacts::gguf::Directory, name: &str, value: u64) {
    directory
        .metadata
        .iter_mut()
        .find(|entry| entry.name == name)
        .unwrap()
        .value = Value::Scalar(Scalar::Unsigned(value));
}

#[test]
fn describe_audio_binds_all_371_tensors_and_geometry() {
    let directory = audio_header(&AudioSpec::default());
    let audio = describe_audio(&directory).unwrap();
    audio.validate().unwrap();
    assert_eq!(audio.activation_dtype, ActivationDType::BF16);
    assert_eq!(audio.hidden, 1024);
    assert_eq!(audio.output_hidden, 2048);
    assert_eq!(audio.blocks.len(), 24);
    assert_eq!(audio.preprocessing.n_mel, 80);
    assert_eq!(audio.preprocessing.n_fft, 400);
    assert_eq!(audio.preprocessing.hop_length, 160);
    assert_eq!(audio.preprocessing.filterbank.len(), 80 * 201);
    assert_eq!(audio.stem.conv1.stride, 1);
    assert_eq!(audio.stem.conv1.padding, 1);
    assert_eq!(audio.stem.conv1.activation, AudioActivation::GeluErf);
    assert_eq!(audio.stem.conv2.stride, 2);
    assert_eq!(audio.stem.conv2.padding, 1);
    assert_eq!(audio.stem.positions.rows(), 1500);
    assert_eq!(audio.blocks[0].attention.heads, 16);
    assert_eq!(audio.blocks[0].attention.width, 64);
    assert_eq!(audio.blocks[0].attention.key.bias, None);
    assert_eq!(
        audio.blocks[0].attention.scale,
        AudioAttentionScale::InverseSqrtWidth
    );
    assert!(audio
        .blocks
        .iter()
        .all(|block| block.attention.bidirectional));
    assert_eq!(audio.tail.projector.len(), 2);
    assert_eq!(audio.tail.pool.kernel_size, 5);
    assert_eq!(audio.tail.pool.stride, 5);
    assert_eq!(audio.encoder_frames(100).unwrap(), 50);
    assert_eq!(audio.output_rows(100).unwrap(), 10);
    let config = audio.audio_processor_config().unwrap();
    assert_eq!(config.n_mel, 80);
    assert_eq!(config.n_fft, 400);
    assert_eq!(config.streaming.first_chunk_millis, 1035);

    let weights = audio.weights();
    assert_eq!(weights.len(), 371);
    assert!(weights.iter().all(|(role, _)| {
        matches!(
            role.scope,
            WeightScope::Audio
                | WeightScope::AudioStem
                | WeightScope::AudioBlock(_)
                | WeightScope::AudioProjector
        ) && matches!(role.kind, WeightKind::Audio(_))
    }));
}

#[test]
fn describe_audio_rejects_wrong_metadata_and_tensors() {
    let base = audio_header(&AudioSpec::default());

    let mut wrong_arch = base.clone();
    wrong_arch.metadata[0].value = Value::Scalar(Scalar::String("qwen35".into()));
    assert!(describe_audio(&wrong_arch).is_err());

    let mut unknown_metadata = base.clone();
    unknown_metadata.metadata.push(Metadata {
        name: "mystery_parameter".into(),
        value: Value::Scalar(Scalar::Unsigned(1)),
    });
    assert!(describe_audio(&unknown_metadata).is_err());

    let mut wrong_layers = base.clone();
    set_unsigned(&mut wrong_layers, "num_hidden_layers", 23);
    assert!(describe_audio(&wrong_layers).is_err());

    let mut wrong_bins = base.clone();
    set_unsigned(&mut wrong_bins, "n_fft", 200);
    assert!(describe_audio(&wrong_bins).is_err());

    let mut wrong_hidden = base.clone();
    set_unsigned(&mut wrong_hidden, "d_model", 512);
    assert!(describe_audio(&wrong_hidden).is_err());

    let mut missing_bias = base.clone();
    missing_bias
        .tensors
        .retain(|tensor| tensor.name != "encoder.conv1.bias");
    assert!(describe_audio(&missing_bias).is_err());

    let mut unknown_tensor = base.clone();
    unknown_tensor.tensors.push(TensorDescriptor {
        name: "encoder.unexpected.weight".into(),
        shape: vec![1024, 1024],
        encoding: Encoding::F32,
        offset: 0,
        nbytes: 1024 * 1024 * 4,
    });
    assert!(describe_audio(&unknown_tensor).is_err());

    let mut bad_filterbank = base;
    let Value::Array(array) = &mut bad_filterbank
        .metadata
        .iter_mut()
        .find(|entry| entry.name == "filters")
        .unwrap()
        .value
    else {
        unreachable!()
    };
    *array = vec![0.0f64; 80 * 201 - 1].into();
    assert!(describe_audio(&bad_filterbank).is_err());
}

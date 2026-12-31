mod common;

use common::synthetic_vocab;
use magnitude_duplex::{
    decide_first_step, Abstract, DecisionError, ListenSpeakConfig, LsDecision, LsDecisionMode,
    ProtocolVocab, SpecialTokenKey, Symbol, TtsPadProtocol,
};

fn logits(vocab: &ProtocolVocab, listen: f32, speak: f32, tts_pad: f32) -> Vec<f32> {
    let mut logits = vec![-10.0f32; 200];
    logits[vocab.token_id(SpecialTokenKey::Listen).unwrap() as usize] = listen;
    logits[vocab.token_id(SpecialTokenKey::Speak).unwrap() as usize] = speak;
    logits[vocab.token_id(SpecialTokenKey::TtsPad).unwrap() as usize] = tts_pad;
    logits
}

fn unusable_sampler(_: &[f32]) -> Result<u32, String> {
    Err("sampler must not be called".to_owned())
}

#[test]
fn binary_mode_selects_by_threshold() {
    let vocab = synthetic_vocab();
    let config = ListenSpeakConfig {
        mode: LsDecisionMode::Binary,
        speak_threshold: 0.5,
        ..ListenSpeakConfig::default()
    };
    let listen_id = vocab.token_id(SpecialTokenKey::Listen).unwrap();
    let speak_id = vocab.token_id(SpecialTokenKey::Speak).unwrap();
    let high_speak = logits(&vocab, 0.0, 2.0, 0.0);
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &high_speak,
        None,
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, speak_id);
    assert_eq!(outcome.decision, LsDecision::BinarySpeak);
    assert!((outcome.p_speak.unwrap() - 0.880_797).abs() < 1e-4);
    let low_speak = logits(&vocab, 2.0, 0.0, 0.0);
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &low_speak,
        None,
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, listen_id);
    assert_eq!(outcome.decision, LsDecision::BinaryListen);
    let even = logits(&vocab, 0.0, 0.0, 0.0);
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &even,
        None,
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.decision, LsDecision::BinaryListen);
}

#[test]
fn force_listen_and_locked_turn_rules() {
    let vocab = synthetic_vocab();
    let listen_id = vocab.token_id(SpecialTokenKey::Listen).unwrap();
    let speak_id = vocab.token_id(SpecialTokenKey::Speak).unwrap();
    let tts_pad_id = vocab.token_id(SpecialTokenKey::TtsPad).unwrap();
    let config = ListenSpeakConfig {
        force_listen_count: 2,
        ..ListenSpeakConfig::default()
    };
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &logits(&vocab, -10.0, 10.0, -10.0),
        None,
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, listen_id);
    assert_eq!(outcome.decision, LsDecision::ForcedListen);
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        true,
        TtsPadProtocol::Revised,
        &logits(&vocab, 0.0, 0.0, 0.0),
        None,
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, speak_id);
    assert_eq!(outcome.decision, LsDecision::BinaryLockedSpeak);
    let legacy_config = ListenSpeakConfig {
        mode: LsDecisionMode::Binary,
        ..ListenSpeakConfig::default()
    };
    let outcome = decide_first_step(
        &legacy_config,
        &vocab,
        0,
        true,
        TtsPadProtocol::Legacy,
        &logits(&vocab, 0.0, 0.0, 3.0),
        None,
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, tts_pad_id);
    assert_eq!(outcome.decision, LsDecision::BinaryTtsPad);
}

#[test]
fn legacy_sampling_honors_forced_tokens_and_top_k() {
    let vocab = synthetic_vocab();
    let listen_id = vocab.token_id(SpecialTokenKey::Listen).unwrap();
    let speak_id = vocab.token_id(SpecialTokenKey::Speak).unwrap();
    let config = ListenSpeakConfig {
        mode: LsDecisionMode::Legacy,
        ..ListenSpeakConfig::default()
    };
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &logits(&vocab, 0.0, 0.0, 0.0),
        Some(Symbol::Special(SpecialTokenKey::Speak)),
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, speak_id);
    assert_eq!(outcome.decision, LsDecision::ForcedSpeak);
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &logits(&vocab, 0.0, 0.0, 0.0),
        Some(Symbol::Special(SpecialTokenKey::Listen)),
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, listen_id);
    assert_eq!(outcome.decision, LsDecision::ForcedOther);
    assert_eq!(
        decide_first_step(
            &config,
            &vocab,
            0,
            false,
            TtsPadProtocol::Revised,
            &logits(&vocab, 0.0, 0.0, 0.0),
            Some(Symbol::Abstract(Abstract::Ordinary)),
            &mut unusable_sampler,
        )
        .unwrap_err(),
        DecisionError::InvalidForced(Symbol::Abstract(Abstract::Ordinary))
    );
    let top_k = ListenSpeakConfig {
        listen_top_k: Some(2),
        ..config
    };
    let mut sampled = logits(&vocab, 0.0, 0.0, 0.0);
    sampled[7] = 5.0;
    let outcome = decide_first_step(
        &top_k,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &sampled,
        None,
        &mut unusable_sampler,
    )
    .unwrap();
    assert_eq!(outcome.token_id, listen_id);
    assert_eq!(outcome.decision, LsDecision::SampledListen);
    let config = ListenSpeakConfig {
        mode: LsDecisionMode::Legacy,
        listen_prob_scale: 2.0,
        ..ListenSpeakConfig::default()
    };
    let mut sampler_called = false;
    let mut sampler = |_: &[f32]| {
        sampler_called = true;
        Ok(speak_id)
    };
    let outcome = decide_first_step(
        &config,
        &vocab,
        0,
        false,
        TtsPadProtocol::Revised,
        &logits(&vocab, 0.0, 0.0, 0.0),
        None,
        &mut sampler,
    )
    .unwrap();
    assert!(sampler_called);
    assert_eq!(outcome.decision, LsDecision::SampledSpeak);
}

#[test]
fn invalid_configs_are_rejected() {
    let vocab = synthetic_vocab();
    let base = ListenSpeakConfig::default();
    for config in [
        ListenSpeakConfig {
            speak_threshold: 0.0,
            ..base
        },
        ListenSpeakConfig {
            speak_threshold: 1.0,
            ..base
        },
        ListenSpeakConfig {
            listen_prob_scale: 0.0,
            ..base
        },
        ListenSpeakConfig {
            listen_top_k: Some(0),
            ..base
        },
    ] {
        let err = decide_first_step(
            &config,
            &vocab,
            0,
            false,
            TtsPadProtocol::Revised,
            &logits(&vocab, 0.0, 0.0, 0.0),
            None,
            &mut unusable_sampler,
        )
        .unwrap_err();
        assert!(matches!(err, DecisionError::InvalidConfig(_)));
    }
}

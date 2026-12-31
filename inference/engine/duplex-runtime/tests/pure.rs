use std::collections::BTreeSet;

use magnitude_chat::{Normalization, PieceEncoding, PieceKind, Split, SplitBehavior};
use magnitude_duplex::{FsmConfig, InputEvent, SpecialTokenKey, ToolSerializer};
use magnitude_duplex_runtime::{decode_row, DuplexProtocol, DuplexRuntimeConfig, Vocab};
use magnitude_engine::inputs::{BpeConfig, ByteBpeTokenizer};
use magnitude_family_contracts::ActivationDType;

fn synthetic_tokenizer() -> ByteBpeTokenizer {
    let mut bytes: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codes: Vec<u32> = bytes.iter().map(|&b| u32::from(b)).collect();
    let mut next = 256u32;
    for byte in 0..=255u8 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            codes.push(next);
            next += 1;
        }
    }
    let mut pieces = vec![String::new(); 256];
    for (byte, code) in bytes.into_iter().zip(codes) {
        pieces[byte as usize] = char::from_u32(code).unwrap().to_string();
    }
    let mut kinds = vec![PieceKind::Normal; 256];
    for key in SpecialTokenKey::ALL {
        pieces.push(format!("<|{}|>", key.as_str()));
        kinds.push(PieceKind::UserDefined);
    }
    let config = BpeConfig {
        artifact_identity: "synthetic".into(),
        pieces,
        kinds,
        merges: Vec::new(),
        normalization: Normalization::Nfc,
        splits: vec![Split {
            pattern: r".+|\s".into(),
            behavior: SplitBehavior::Isolated,
        }],
        encoding: PieceEncoding::ByteLevel,
        ignore_merges: false,
        implicit_bos: None,
        stop_tokens: BTreeSet::new(),
        suppressed_tokens: BTreeSet::new(),
    };
    ByteBpeTokenizer::new(config).unwrap()
}

#[test]
fn bf16_and_f16_feature_rows_decode() {
    let bf16 = [0x80u8, 0x3f, 0x80, 0xbf];
    assert_eq!(
        decode_row(&bf16, 2, ActivationDType::BF16).unwrap(),
        vec![1.0, -1.0]
    );

    let f16 = [0x00u8, 0x3c, 0x00, 0xbc];
    assert_eq!(
        decode_row(&f16, 2, ActivationDType::F16).unwrap(),
        vec![1.0, -1.0]
    );

    let f32_row = [0u8, 0, 0x80, 0x3f, 0, 0, 0x80, 0xbf];
    assert_eq!(
        decode_row(&f32_row, 2, ActivationDType::BF16).unwrap(),
        vec![1.0, -1.0]
    );
}

#[test]
fn synthetic_vocab_resolves_all_protocol_tokens() {
    let tokenizer = synthetic_tokenizer();
    let vocab = Vocab::new(std::sync::Arc::new(tokenizer)).unwrap();
    for key in SpecialTokenKey::ALL {
        let id = vocab.protocol().token_id(key).unwrap();
        assert!(id >= 256);
        assert!(!vocab.protocol().is_ordinary(id));
    }
    let encoded = vocab.encode_ordinary("abc").unwrap();
    assert!(encoded.iter().all(|id| vocab.protocol().is_ordinary(*id)));
    assert!(vocab.encode_ordinary("<|unit_start|>").is_err());
}

#[test]
fn unit_layout_places_audio_rows_and_events() {
    let tokenizer = synthetic_tokenizer();
    let vocab = Vocab::new(std::sync::Arc::new(tokenizer)).unwrap();
    let vocabulary = vocab.tokenizer().vocabulary();
    let mut protocol = DuplexProtocol::new(
        vocab.protocol().clone(),
        vocabulary,
        FsmConfig::default(),
        Vec::new(),
        ToolSerializer::MiniCpm4Xml,
    );
    let layout = protocol
        .begin_unit(
            &vocab,
            true,
            &[InputEvent::ToolResponse {
                call_id: "call-1".into(),
                content: "{\"ok\":true}".into(),
            }],
        )
        .unwrap();
    let placeholder = vocab
        .protocol()
        .token_id(SpecialTokenKey::AudioPlaceholder)
        .unwrap();
    let start = layout.audio_start.unwrap();
    assert_eq!(start, 2);
    for offset in 0..10 {
        assert_eq!(layout.tokens[start + offset], placeholder);
    }
    assert_eq!(
        layout.tokens[0],
        vocab
            .protocol()
            .token_id(SpecialTokenKey::UnitStart)
            .unwrap()
    );
    assert_eq!(
        *layout.tokens.last().unwrap(),
        vocab
            .protocol()
            .token_id(SpecialTokenKey::AiSpokenSlotStart)
            .unwrap()
    );
    let mask = protocol.allowed_mask().unwrap();
    let listen = vocab.protocol().token_id(SpecialTokenKey::Listen).unwrap();
    let speak = vocab.protocol().token_id(SpecialTokenKey::Speak).unwrap();
    assert_ne!(mask[listen as usize / 32] & (1u32 << (listen % 32)), 0);
    assert_ne!(mask[speak as usize / 32] & (1u32 << (speak % 32)), 0);
    assert_eq!(mask[0] & 1, 0, "the first spoken step is never ordinary");
}

#[test]
fn runtime_config_rejects_invalid_budgets_and_thresholds() {
    let mut config = DuplexRuntimeConfig::new("unused.gguf");
    assert!(config.validate().is_ok());
    config.context_tokens = 0;
    assert!(config.validate().is_err());
    config.context_tokens = 8192;
    config.max_spoken_tokens = 0;
    assert!(config.validate().is_err());
    config.max_spoken_tokens = 24;
    config.listen_speak.speak_threshold = 1.0;
    assert!(config.validate().is_err());
}

#[test]
fn runtime_config_requires_audio_components_when_generating() {
    let mut config = DuplexRuntimeConfig::new("unused.gguf").with_generate_audio(true);
    assert!(config.validate().is_err());
    let directory = std::env::temp_dir().join(format!(
        "magnitude-duplex-audio-config-{}",
        std::process::id()
    ));
    let token2wav = directory.join("token2wav");
    std::fs::create_dir_all(&token2wav).unwrap();
    let tts = directory.join("tts.gguf");
    std::fs::write(&tts, b"tts").unwrap();
    for name in [
        "encoder.gguf",
        "flow_matching.gguf",
        "flow_extra.gguf",
        "causal_hift.gguf",
        "prompt_cache.gguf",
    ] {
        std::fs::write(token2wav.join(name), b"t2w").unwrap();
    }
    config.tts = Some(tts);
    config.token2wav_dir = Some(token2wav);
    assert!(config.validate().is_ok());
    config.tts = Some(directory.join("missing.gguf"));
    assert!(config.validate().is_err());
    let _ = std::fs::remove_dir_all(&directory);
}

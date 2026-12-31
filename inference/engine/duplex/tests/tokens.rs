mod common;

use common::{fixture, real_vocab, synthetic_vocab};
use magnitude_duplex::{
    control_display_by_id, Abstract, ProtocolTokenIds, ProtocolVocab, ResolvedSpecialToken,
    SpecialTokenKey, SpecialTokenRegistry, Symbol, TokenError,
};
use std::collections::BTreeMap;

fn synthetic_key_id(key: SpecialTokenKey, index: usize) -> u32 {
    match key {
        SpecialTokenKey::ImagePlaceholder => 248_077,
        SpecialTokenKey::AudioPlaceholder => 248_096,
        SpecialTokenKey::SpokenSlotEos => 248_114,
        SpecialTokenKey::SpokenTurnEos => 248_143,
        _ => 100 + index as u32,
    }
}

fn key_display(key: SpecialTokenKey) -> String {
    match key {
        SpecialTokenKey::ImagePlaceholder => "<|image_placeholder|>".to_owned(),
        SpecialTokenKey::AudioPlaceholder => "<|audio_placeholder|>".to_owned(),
        SpecialTokenKey::SpokenSlotEos => "<|spoken_slot_eos|>".to_owned(),
        SpecialTokenKey::SpokenTurnEos => "<|spoken_turn_eos|>".to_owned(),
        _ => format!("<|{}|>", key.as_str()),
    }
}

#[test]
fn synthetic_added_vocab_resolves_all_keys() {
    let vocab = synthetic_vocab();
    let mut ids = std::collections::BTreeSet::new();
    for (index, key) in SpecialTokenKey::ALL.into_iter().enumerate() {
        let expected = synthetic_key_id(key, index);
        assert_eq!(vocab.token_id(key).unwrap(), expected);
        assert!(ids.insert(expected));
        assert_eq!(vocab.key_of_id(expected), Some(key));
        assert_eq!(
            vocab.registry().get(key).unwrap().display_name,
            key_display(key)
        );
    }
    assert_eq!(ids.len(), 47);
    assert_eq!(SpecialTokenKey::ALL.len(), 47);
}

#[test]
fn registry_rejects_missing_and_duplicate_tokens() {
    let mut added = BTreeMap::new();
    for (index, key) in SpecialTokenKey::ALL.into_iter().enumerate() {
        added.insert(format!("<|{}|>", key.as_str()), 10 + index as u32);
    }
    added.remove("<|unit_start|>");
    let error = SpecialTokenRegistry::from_added_vocab(&added).unwrap_err();
    assert_eq!(error, TokenError::MissingSpecialTokens(vec!["unit_start"]));
    let tokens = SpecialTokenKey::ALL
        .into_iter()
        .map(|key| ResolvedSpecialToken {
            key,
            token_id: 5,
            display_name: format!("<|{}|>", key.as_str()),
        })
        .collect::<Vec<_>>();
    assert!(matches!(
        SpecialTokenRegistry::from_resolved(tokens),
        Err(TokenError::DuplicateTokenId(5))
    ));
}

#[test]
fn display_renames_resolve_protocol_keys() {
    let mut added = BTreeMap::new();
    for (index, key) in SpecialTokenKey::ALL.into_iter().enumerate() {
        if !matches!(
            key,
            SpecialTokenKey::ImagePlaceholder
                | SpecialTokenKey::AudioPlaceholder
                | SpecialTokenKey::SpokenSlotEos
                | SpecialTokenKey::SpokenTurnEos
        ) {
            added.insert(format!("<|{}|>", key.as_str()), 100 + index as u32);
        }
    }
    added.insert("<unk>".to_owned(), 248077);
    added.insert("<|audio|>".to_owned(), 248096);
    added.insert("<|chunk_eos|>".to_owned(), 248114);
    added.insert("<|turn_eos|>".to_owned(), 248143);
    let display = control_display_by_id(&added);
    assert_eq!(
        display.get(&248077).map(String::as_str),
        Some("<|image_placeholder|>")
    );
    assert_eq!(
        display.get(&248096).map(String::as_str),
        Some("<|audio_placeholder|>")
    );
    let registry = SpecialTokenRegistry::from_added_vocab(&added).unwrap();
    assert_eq!(
        registry
            .token_id(SpecialTokenKey::ImagePlaceholder)
            .unwrap(),
        248077
    );
    assert_eq!(
        registry
            .token_id(SpecialTokenKey::AudioPlaceholder)
            .unwrap(),
        248096
    );
    assert_eq!(
        registry.token_id(SpecialTokenKey::SpokenSlotEos).unwrap(),
        248114
    );
    assert_eq!(
        registry.token_id(SpecialTokenKey::SpokenTurnEos).unwrap(),
        248143
    );
    assert_eq!(
        registry
            .get(SpecialTokenKey::ImagePlaceholder)
            .unwrap()
            .display_name,
        "<|image_placeholder|>"
    );
}

#[test]
fn real_protocol_token_fixture_matches_registry() {
    let value = fixture();
    assert_eq!(value["missing"].as_array().unwrap().len(), 0);
    let resolved = value["resolved"].as_object().unwrap();
    assert_eq!(resolved.len(), 47);
    let mut added = BTreeMap::new();
    let mut expected_ids = BTreeMap::new();
    for (key, entry) in resolved {
        let id = entry["token_id"].as_u64().unwrap() as u32;
        let raw = entry["raw_token"].as_str().unwrap().to_owned();
        let display = entry["display_name"].as_str().unwrap().to_owned();
        added.insert(raw, id);
        expected_ids.insert(key.clone(), (id, display));
    }
    let registry = SpecialTokenRegistry::from_added_vocab(&added).unwrap();
    for key in SpecialTokenKey::ALL {
        let (id, display) = expected_ids.get(key.as_str()).unwrap();
        let token = registry.get(key).unwrap();
        assert_eq!(token.token_id, *id);
        assert_eq!(token.display_name, *display);
    }
    assert_eq!(
        registry.token_id(SpecialTokenKey::UnitStart).unwrap(),
        248094
    );
    assert_eq!(registry.token_id(SpecialTokenKey::UnitEnd).unwrap(), 248095);
    assert_eq!(
        registry
            .token_id(SpecialTokenKey::AudioPlaceholder)
            .unwrap(),
        248096
    );
    assert_eq!(registry.token_id(SpecialTokenKey::Listen).unwrap(), 248102);
    assert_eq!(registry.token_id(SpecialTokenKey::Speak).unwrap(), 248103);
    assert_eq!(
        registry.token_id(SpecialTokenKey::SpokenSlotEos).unwrap(),
        248114
    );
    assert_eq!(
        registry.token_id(SpecialTokenKey::SpokenTurnEos).unwrap(),
        248143
    );
    assert_eq!(
        registry.token_id(SpecialTokenKey::NonSpokenAbort).unwrap(),
        248167
    );
}

#[test]
fn token_strings_resolver_matches_real_fixture() {
    let value = fixture();
    let resolved = value["resolved"].as_object().unwrap();
    let mut tokens = vec![""; 248_168];
    let mut owned = Vec::new();
    for entry in resolved.values() {
        let raw = entry["raw_token"].as_str().unwrap().to_owned();
        owned.push(raw);
    }
    let mut next = 0;
    for entry in resolved.values() {
        let id = entry["token_id"].as_u64().unwrap() as usize;
        tokens[id] = &owned[next];
        next += 1;
    }
    let ids = ProtocolTokenIds::from_token_strings(tokens).unwrap();
    for (key, entry) in resolved {
        let token = ids
            .registry()
            .get(
                SpecialTokenKey::ALL
                    .iter()
                    .copied()
                    .find(|k| k.as_str() == key)
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(token.token_id as u64, entry["token_id"].as_u64().unwrap());
        assert_eq!(token.display_name, entry["display_name"].as_str().unwrap());
    }
}

#[test]
fn vocab_symbols_and_ordinary_predicate() {
    let vocab = real_vocab();
    let listen = vocab.token_id(SpecialTokenKey::Listen).unwrap();
    assert_eq!(
        vocab.symbol_of(listen),
        Symbol::Special(SpecialTokenKey::Listen)
    );
    assert_eq!(vocab.symbol_of(1234), Symbol::Abstract(Abstract::Ordinary));
    assert!(vocab.is_ordinary(1234));
    assert!(!vocab.is_ordinary(listen));
    assert!(!vocab.is_ordinary(248044));
    assert_eq!(vocab.symbol_of(248044), Symbol::Unknown(248044));
    let masked = ProtocolVocab::new(vocab.registry().clone(), |_| true);
    assert!(!masked.is_ordinary(listen));
    assert!(masked.is_ordinary(12));
    let bitset = vocab.ordinary_bitset(248_100);
    assert_eq!(bitset.len(), 248_100usize.div_ceil(32));
    let word = bitset[1234 / 32];
    assert_ne!(word & (1 << (1234 % 32)), 0);
    let special_word = bitset[listen as usize / 32];
    assert_eq!(special_word & (1 << (listen % 32)), 0);
}

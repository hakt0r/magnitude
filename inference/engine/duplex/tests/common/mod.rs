#![allow(dead_code)]
use magnitude_duplex::{
    Abstract, OpenAIToolDefinition, Phase, ProtocolFsm, ProtocolVocab, SpecialTokenKey,
    SpecialTokenRegistry, Symbol,
};
use serde_json::Value;
use std::collections::BTreeMap;

pub fn fixture() -> Value {
    serde_json::from_str(include_str!("../fixtures/protocol_tokens.json")).unwrap()
}

pub fn real_vocab() -> ProtocolVocab {
    let fixture = fixture();
    let mut added = BTreeMap::new();
    for entry in fixture["resolved"].as_object().unwrap().values() {
        let raw = entry["raw_token"].as_str().unwrap().to_owned();
        let id = entry["token_id"].as_u64().unwrap() as u32;
        added.insert(raw, id);
    }
    let registry = SpecialTokenRegistry::from_added_vocab(&added).unwrap();
    ProtocolVocab::new(registry, |id| id < 248044)
}

pub fn synthetic_vocab() -> ProtocolVocab {
    let mut added = BTreeMap::new();
    for (index, key) in SpecialTokenKey::ALL.into_iter().enumerate() {
        let (id, display) = match key {
            SpecialTokenKey::ImagePlaceholder => (248_077, "<unk>".to_owned()),
            SpecialTokenKey::AudioPlaceholder => (248_096, "<|audio|>".to_owned()),
            SpecialTokenKey::SpokenSlotEos => (248_114, "<|chunk_eos|>".to_owned()),
            SpecialTokenKey::SpokenTurnEos => (248_143, "<|turn_eos|>".to_owned()),
            _ => (100 + index as u32, format!("<|{}|>", key.as_str())),
        };
        added.insert(display, id);
    }
    let registry = SpecialTokenRegistry::from_added_vocab(&added).unwrap();
    ProtocolVocab::new(registry, |id| id < 50)
}

pub fn sid(vocab: &ProtocolVocab, key: SpecialTokenKey) -> u32 {
    vocab.token_id(key).unwrap()
}

pub fn key(token: SpecialTokenKey) -> Symbol {
    Symbol::Special(token)
}

pub fn ordinary() -> Symbol {
    Symbol::Abstract(Abstract::Ordinary)
}

pub fn open_unit_to_spoken(fsm: &mut ProtocolFsm) {
    if fsm.phase() == Phase::BeforeSystem {
        fsm.advance(Symbol::Abstract(Abstract::SystemPrefill), None)
            .unwrap();
    }
    fsm.advance(key(SpecialTokenKey::UnitStart), None).unwrap();
    fsm.advance(Symbol::Abstract(Abstract::UnitPrefill), None)
        .unwrap();
    fsm.advance(key(SpecialTokenKey::AiSpokenSlotStart), None)
        .unwrap();
}

pub fn close_spoken_and_open_non_spoken(fsm: &mut ProtocolFsm) {
    fsm.advance(key(SpecialTokenKey::AiSpokenSlotEnd), None)
        .unwrap();
    fsm.advance(key(SpecialTokenKey::AiNonSpokenSlotStart), None)
        .unwrap();
}

pub fn close_non_spoken_and_unit(fsm: &mut ProtocolFsm) {
    fsm.advance(key(SpecialTokenKey::AiNonSpokenSlotEnd), None)
        .unwrap();
    fsm.advance(key(SpecialTokenKey::UnitEnd), None).unwrap();
}

pub fn weather_tool() -> OpenAIToolDefinition {
    let value: Value = serde_json::from_str(
        r#"{"type":"function","function":{"name":"get_weather","description":"Get weather",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}},
        "required":["city"]}}}"#,
    )
    .unwrap();
    OpenAIToolDefinition::from_json(&value).unwrap()
}

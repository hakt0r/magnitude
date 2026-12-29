mod common;

use common::{synthetic_vocab, weather_tool};
use magnitude_duplex::{
    build_system_prefill_plan, unit_prefill_ids, InputEvent, LayoutError, PrefillPart,
    ProtocolVocab, SpecialTokenKey, SystemSegment, ToolSerializer, UnitInput,
    AUDIO_PLACEHOLDERS_PER_UNIT, AUDIO_SAMPLE_RATE, UNIT_CHUNK_MS,
};

fn encode(text: &str) -> Result<Vec<u32>, String> {
    Ok(text.bytes().map(|byte| 7000 + u32::from(byte)).collect())
}

fn sid(vocab: &ProtocolVocab, key: SpecialTokenKey) -> u32 {
    vocab.token_id(key).unwrap()
}

fn encoded(text: &str) -> Vec<u32> {
    text.bytes().map(|byte| 7000 + u32::from(byte)).collect()
}

#[test]
fn system_prefill_text_and_audio_plan_preserves_order() {
    let vocab = synthetic_vocab();
    let mut encode_fn = encode;
    let segments = [
        SystemSegment::Text("A".to_owned()),
        SystemSegment::Audio,
        SystemSegment::Text("B".to_owned()),
    ];
    let plan = build_system_prefill_plan(
        &vocab,
        &segments,
        &[],
        ToolSerializer::MiniCpm4Xml,
        true,
        &mut encode_fn,
    )
    .unwrap();
    assert_eq!(plan.audio_segment_count, 1);
    let im_start = sid(&vocab, SpecialTokenKey::ImStart);
    let im_end = sid(&vocab, SpecialTokenKey::ImEnd);
    let audio_start = sid(&vocab, SpecialTokenKey::AudioStart);
    let audio_end = sid(&vocab, SpecialTokenKey::AudioEnd);
    let mut first = vec![im_start];
    first.extend(encoded("system\n"));
    first.extend(encoded("A"));
    first.push(audio_start);
    let mut last = vec![audio_end];
    last.extend(encoded("B"));
    last.push(im_end);
    assert_eq!(
        plan.parts,
        vec![
            PrefillPart::TokenIds(first.clone()),
            PrefillPart::Audio { segment_index: 1 },
            PrefillPart::TokenIds(last.clone()),
        ]
    );
    let mut audit = first;
    audit.push(audio_start);
    audit.extend(vec![audio_end]);
    audit.extend(encoded("B"));
    audit.push(im_end);
    let mut expected_audit = vec![im_start];
    expected_audit.extend(encoded("system\n"));
    expected_audit.extend(encoded("A"));
    expected_audit.push(audio_start);
    expected_audit.extend(vec![audio_end]);
    expected_audit.extend(encoded("B"));
    expected_audit.push(im_end);
    assert_eq!(plan.audit_token_ids, expected_audit);
    let _ = audit;
}

#[test]
fn system_prefill_merges_adjacent_text_and_appends_tools() {
    let vocab = synthetic_vocab();
    let tool = weather_tool();
    let block = ToolSerializer::MiniCpm4Xml
        .render_tool_system_block(std::slice::from_ref(&tool), true)
        .unwrap();
    let mut encode_fn = encode;
    let segments = [SystemSegment::Text("hello".to_owned())];
    let plan = build_system_prefill_plan(
        &vocab,
        &segments,
        &[tool],
        ToolSerializer::MiniCpm4Xml,
        true,
        &mut encode_fn,
    )
    .unwrap();
    assert_eq!(plan.parts.len(), 1);
    let mut expected = vec![sid(&vocab, SpecialTokenKey::ImStart)];
    expected.extend(encoded("system\n"));
    expected.extend(encoded("hello"));
    expected.extend(encoded(&block.preamble));
    expected.extend(encoded(&block.definitions));
    expected.extend(encoded(&block.guidelines));
    expected.push(sid(&vocab, SpecialTokenKey::ImEnd));
    assert_eq!(plan.audit_token_ids, expected);
    assert_eq!(plan.audio_segment_count, 0);
}

#[test]
fn unit_frame_audio_placeholders_and_events() {
    let vocab = synthetic_vocab();
    let mut encode_fn = encode;
    let ids = unit_prefill_ids(
        &vocab,
        &UnitInput {
            audio_placeholders: Some(AUDIO_PLACEHOLDERS_PER_UNIT),
            events: Vec::new(),
        },
        &mut encode_fn,
    )
    .unwrap();
    let mut expected = vec![
        sid(&vocab, SpecialTokenKey::UnitStart),
        sid(&vocab, SpecialTokenKey::UserAudioSlotStart),
    ];
    expected.extend(std::iter::repeat_n(
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        10,
    ));
    expected.push(sid(&vocab, SpecialTokenKey::UserAudioSlotEnd));
    expected.push(sid(&vocab, SpecialTokenKey::AiSpokenSlotStart));
    assert_eq!(ids, expected);
    assert_eq!(AUDIO_SAMPLE_RATE, 16_000);
    assert_eq!(UNIT_CHUNK_MS, 1000);

    let events = vec![
        InputEvent::standalone("note"),
        InputEvent::tool_started("call-1"),
        InputEvent::tool_response("call-1", Some(&serde_json::json!({"ok": true}))).unwrap(),
    ];
    let ids = unit_prefill_ids(
        &vocab,
        &UnitInput {
            audio_placeholders: None,
            events,
        },
        &mut encode_fn,
    )
    .unwrap();
    let mut expected = vec![
        sid(&vocab, SpecialTokenKey::UnitStart),
        sid(&vocab, SpecialTokenKey::InputEventSlotStart),
        sid(&vocab, SpecialTokenKey::StandaloneEventStart),
    ];
    expected.extend(encoded("note"));
    expected.push(sid(&vocab, SpecialTokenKey::StandaloneEventEnd));
    expected.push(sid(&vocab, SpecialTokenKey::ToolResponseEventStart));
    expected.push(sid(&vocab, SpecialTokenKey::ToolCallIdStart));
    expected.extend(encoded("call-1"));
    expected.push(sid(&vocab, SpecialTokenKey::ToolCallIdEnd));
    expected.push(sid(&vocab, SpecialTokenKey::ToolStarted));
    expected.push(sid(&vocab, SpecialTokenKey::ToolResponseEventEnd));
    expected.push(sid(&vocab, SpecialTokenKey::ToolResponseEventStart));
    expected.push(sid(&vocab, SpecialTokenKey::ToolCallIdStart));
    expected.extend(encoded("call-1"));
    expected.push(sid(&vocab, SpecialTokenKey::ToolCallIdEnd));
    expected.push(sid(&vocab, SpecialTokenKey::ToolResponseStart));
    expected.extend(encoded("{\"ok\": true}"));
    expected.push(sid(&vocab, SpecialTokenKey::ToolResponseEnd));
    expected.push(sid(&vocab, SpecialTokenKey::ToolResponseEventEnd));
    expected.push(sid(&vocab, SpecialTokenKey::InputEventSlotEnd));
    expected.push(sid(&vocab, SpecialTokenKey::AiSpokenSlotStart));
    assert_eq!(ids, expected);
}

#[test]
fn layout_surfaces_errors_as_values() {
    let vocab = synthetic_vocab();
    let mut failing = |_: &str| Err("encode failed".to_owned());
    let error = build_system_prefill_plan(
        &vocab,
        &[SystemSegment::Text("x".to_owned())],
        &[],
        ToolSerializer::MiniCpm4Xml,
        true,
        &mut failing,
    )
    .unwrap_err();
    assert!(matches!(error, LayoutError::Encode(_)));
    let mut ok = encode;
    let error = build_system_prefill_plan(
        &vocab,
        &[],
        &[serde_json::from_value(serde_json::json!({
            "type": "function",
            "function": {"name": "bad", "parameters": {"type": "object", "properties": {"x": {}}}}
        }))
        .map(|value| magnitude_duplex::OpenAIToolDefinition::from_json(&value).unwrap())
        .unwrap()],
        ToolSerializer::MiniCpm4Xml,
        true,
        &mut ok,
    )
    .unwrap_err();
    assert!(matches!(error, LayoutError::Tools(_)));
}

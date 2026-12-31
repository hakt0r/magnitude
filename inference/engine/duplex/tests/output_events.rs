mod common;

use common::{real_vocab, sid, weather_tool};
use magnitude_duplex::{
    decode_output_ids, normalize_tool_response_content, render_token_stream, resolve_span,
    ClosedSpan, IncrementalSymbolizer, InputEvent, ProtocolFsm, ProtocolVocab, SpanTokens,
    SpecialTokenKey, ToolSerializer,
};

fn decode(ids: &[u32]) -> Result<String, String> {
    let mut out = String::new();
    for id in ids {
        match *id {
            1 => out.push_str("Hello "),
            2 => out.push_str("world"),
            3 => out.push_str("thinking"),
            4 => out.push_str(
                "<function name=\"get_weather\"><param name=\"city\">Paris</param></function>",
            ),
            5 => out.push_str("tail"),
            other => return Err(format!("unknown ordinary token {other}")),
        }
    }
    Ok(out)
}

fn unit_frame(vocab: &ProtocolVocab, spoken: &[u32], non_spoken: &[u32]) -> Vec<u32> {
    let mut ids = vec![
        sid(vocab, SpecialTokenKey::UnitStart),
        sid(vocab, SpecialTokenKey::UserAudioSlotStart),
        sid(vocab, SpecialTokenKey::AudioPlaceholder),
        sid(vocab, SpecialTokenKey::UserAudioSlotEnd),
        sid(vocab, SpecialTokenKey::AiSpokenSlotStart),
    ];
    ids.extend_from_slice(spoken);
    ids.push(sid(vocab, SpecialTokenKey::AiSpokenSlotEnd));
    ids.push(sid(vocab, SpecialTokenKey::AiNonSpokenSlotStart));
    ids.extend_from_slice(non_spoken);
    ids.push(sid(vocab, SpecialTokenKey::AiNonSpokenSlotEnd));
    ids.push(sid(vocab, SpecialTokenKey::UnitEnd));
    ids
}

#[test]
fn decode_output_ids_resolves_slots_think_and_tool_call() {
    let vocab = real_vocab();
    let tool = weather_tool();
    let spoken = vec![
        sid(&vocab, SpecialTokenKey::Speak),
        1,
        2,
        sid(&vocab, SpecialTokenKey::SpokenTurnEos),
        sid(&vocab, SpecialTokenKey::SpokenSlotEos),
    ];
    let non_spoken = vec![
        sid(&vocab, SpecialTokenKey::ThinkStart),
        3,
        sid(&vocab, SpecialTokenKey::ThinkEnd),
        sid(&vocab, SpecialTokenKey::ToolCallStart),
        4,
        sid(&vocab, SpecialTokenKey::ToolCallEnd),
        sid(&vocab, SpecialTokenKey::NonSpokenEos),
    ];
    let ids = unit_frame(&vocab, &spoken, &non_spoken);
    let mut decode_fn = decode;
    let decoded = decode_output_ids(
        &vocab,
        &ids,
        std::slice::from_ref(&tool),
        ToolSerializer::MiniCpm4Xml,
        &mut decode_fn,
    );
    assert_eq!(decoded.units.len(), 1);
    let unit = &decoded.units[0];
    assert_eq!(unit.is_listen, Some(false));
    assert_eq!(unit.spoken_text, "Hello world");
    assert_eq!(unit.non_spoken_terminator.as_deref(), Some("eos"));
    assert!(unit.raw_non_spoken.contains("<think>thinking</think>"));
    assert!(unit.raw_non_spoken.contains("<tool_call>"));
    assert!(unit.raw_non_spoken.ends_with("<|non_spoken_eos|>"));
    assert_eq!(decoded.spoken_text, "Hello world");
    assert_eq!(decoded.think_text, "thinking");
    assert_eq!(decoded.tool_calls.len(), 1);
    assert_eq!(decoded.tool_calls[0].name.as_deref(), Some("get_weather"));
    assert_eq!(
        decoded.tool_calls[0].arguments.as_ref().unwrap()["city"],
        "Paris"
    );
    assert_eq!(decoded.tool_calls[0].error, None);
    assert_eq!(decoded.output_ids, ids);
    assert!(decoded.output_render.contains("<ai_spoken_slot>"));
    assert!(decoded.output_render.contains("Hello world"));
}

#[test]
fn listen_unit_and_no_action_decode() {
    let vocab = real_vocab();
    let spoken = vec![sid(&vocab, SpecialTokenKey::Listen)];
    let non_spoken = vec![sid(&vocab, SpecialTokenKey::NoAction)];
    let ids = unit_frame(&vocab, &spoken, &non_spoken);
    let mut decode_fn = decode;
    let decoded = decode_output_ids(
        &vocab,
        &ids,
        &[],
        ToolSerializer::MiniCpm4Xml,
        &mut decode_fn,
    );
    assert_eq!(decoded.units.len(), 1);
    assert_eq!(decoded.units[0].is_listen, Some(true));
    assert_eq!(decoded.units[0].spoken_text, "");
    assert_eq!(
        decoded.units[0].non_spoken_terminator.as_deref(),
        Some("no_action")
    );
    assert_eq!(decoded.units[0].raw_non_spoken, "<|no_action|>");
    assert_eq!(decoded.think_text, "");
    assert!(decoded.tool_calls.is_empty());
}

#[test]
fn spoken_slot_drops_protocol_special_tokens() {
    let vocab = real_vocab();
    let spoken = vec![
        sid(&vocab, SpecialTokenKey::Speak),
        1,
        sid(&vocab, SpecialTokenKey::ThinkStart),
        2,
        sid(&vocab, SpecialTokenKey::SpokenSlotEos),
    ];
    let ids = unit_frame(&vocab, &spoken, &[sid(&vocab, SpecialTokenKey::NoAction)]);
    let mut decode_fn = decode;
    let decoded = decode_output_ids(
        &vocab,
        &ids,
        &[],
        ToolSerializer::MiniCpm4Xml,
        &mut decode_fn,
    );
    assert_eq!(decoded.units[0].spoken_text, "Hello world");
}

#[test]
fn unclosed_spans_flush_at_end_of_stream() {
    let vocab = real_vocab();
    let tool = weather_tool();
    let spoken = vec![sid(&vocab, SpecialTokenKey::Listen)];
    let non_spoken = vec![
        sid(&vocab, SpecialTokenKey::ToolCallStart),
        4,
        sid(&vocab, SpecialTokenKey::NonSpokenBudgetReached),
    ];
    let ids = unit_frame(&vocab, &spoken, &non_spoken);
    let mut decode_fn = decode;
    let decoded = decode_output_ids(
        &vocab,
        &ids,
        std::slice::from_ref(&tool),
        ToolSerializer::MiniCpm4Xml,
        &mut decode_fn,
    );
    assert_eq!(
        decoded.units[0].non_spoken_terminator.as_deref(),
        Some("budget_reached")
    );
    assert_eq!(decoded.tool_calls.len(), 1);
    assert_eq!(decoded.tool_calls[0].name.as_deref(), Some("get_weather"));
}

#[test]
fn incremental_symbolizer_tracks_closed_and_open_spans() {
    let vocab = real_vocab();
    let mut symbolizer =
        IncrementalSymbolizer::new(vocab.clone(), ProtocolFsm::new(Default::default())).unwrap();
    let ids = [
        sid(&vocab, SpecialTokenKey::UnitStart),
        sid(&vocab, SpecialTokenKey::UserAudioSlotStart),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::UserAudioSlotEnd),
        sid(&vocab, SpecialTokenKey::AiSpokenSlotStart),
        sid(&vocab, SpecialTokenKey::Listen),
        sid(&vocab, SpecialTokenKey::AiSpokenSlotEnd),
        sid(&vocab, SpecialTokenKey::AiNonSpokenSlotStart),
        sid(&vocab, SpecialTokenKey::ThinkStart),
        3,
        sid(&vocab, SpecialTokenKey::ThinkEnd),
        sid(&vocab, SpecialTokenKey::ToolCallStart),
        4,
        sid(&vocab, SpecialTokenKey::ToolCallEnd),
        sid(&vocab, SpecialTokenKey::NonSpokenBudgetReached),
    ];
    symbolizer.sync(&ids).unwrap();
    assert_eq!(
        symbolizer.closed_spans(),
        &[
            SpanTokens::Think { tokens: vec![3] },
            SpanTokens::ToolCall { tokens: vec![4] }
        ]
    );
    let tool = weather_tool();
    let mut decode_fn = decode;
    let resolved = symbolizer.resolve_spans(
        std::slice::from_ref(&tool),
        ToolSerializer::MiniCpm4Xml,
        &mut decode_fn,
    );
    assert_eq!(
        resolved[0],
        ClosedSpan::Think {
            text: "thinking".to_owned()
        }
    );
    match &resolved[1] {
        ClosedSpan::ToolCall { wire, tool_call } => {
            assert_eq!(wire.as_str(), decode(&[4]).unwrap());
            assert_eq!(tool_call.name.as_deref(), Some("get_weather"));
        }
        other => panic!("unexpected span {other:?}"),
    }
    let tail = [
        sid(&vocab, SpecialTokenKey::AiNonSpokenSlotEnd),
        sid(&vocab, SpecialTokenKey::UnitEnd),
        sid(&vocab, SpecialTokenKey::UnitStart),
        sid(&vocab, SpecialTokenKey::AiSpokenSlotStart),
        sid(&vocab, SpecialTokenKey::Listen),
        sid(&vocab, SpecialTokenKey::AiSpokenSlotEnd),
        sid(&vocab, SpecialTokenKey::AiNonSpokenSlotStart),
        sid(&vocab, SpecialTokenKey::ToolCallStart),
        5,
    ];
    let mut all = ids.to_vec();
    all.extend_from_slice(&tail);
    symbolizer.sync(&all).unwrap();
    assert_eq!(symbolizer.open_span().unwrap().0.as_str(), "tool_call");
    assert_eq!(symbolizer.open_span().unwrap().1, &[5]);
    assert_eq!(
        symbolizer.flush_open_span(),
        Some(SpanTokens::ToolCall { tokens: vec![5] })
    );
    let taken = symbolizer.take_closed_spans();
    assert_eq!(taken.len(), 2);
    assert!(symbolizer.closed_spans().is_empty());
}

#[test]
fn render_stream_and_event_helpers() {
    let vocab = real_vocab();
    let ids = [
        sid(&vocab, SpecialTokenKey::ImStart),
        1,
        2,
        sid(&vocab, SpecialTokenKey::ImEnd),
    ];
    let mut decode_fn = decode;
    let rendered = render_token_stream(vocab.registry(), &ids, &mut decode_fn);
    assert_eq!(rendered, "<|im_start|>Hello world<|im_end|>");
    assert_eq!(normalize_tool_response_content(None).unwrap(), "null");
    assert_eq!(
        normalize_tool_response_content(Some(&serde_json::json!("x"))).unwrap(),
        "x"
    );
    assert_eq!(
        normalize_tool_response_content(Some(&serde_json::json!([1, 2]))).unwrap(),
        "[1, 2]"
    );
    assert!(normalize_tool_response_content(Some(&serde_json::json!(3))).is_err());
    let response = InputEvent::tool_response("c1", Some(&serde_json::json!({"a": 1}))).unwrap();
    assert_eq!(
        response,
        InputEvent::ToolResponse {
            call_id: "c1".to_owned(),
            content: "{\"a\": 1}".to_owned()
        }
    );
    let wire = InputEvent::from_wire(&serde_json::json!({
        "type": "tool_response",
        "tool_call_id": "c2",
        "response": [1, 2]
    }))
    .unwrap();
    assert_eq!(
        wire,
        InputEvent::ToolResponse {
            call_id: "c2".to_owned(),
            content: "[1, 2]".to_owned()
        }
    );
    assert_eq!(
        InputEvent::from_wire(&serde_json::json!({"type": "started", "id": 7})).unwrap(),
        InputEvent::tool_started("7")
    );
    assert_eq!(
        InputEvent::from_wire(&serde_json::json!({"type": "standalone_event", "content": "hi"}))
            .unwrap(),
        InputEvent::standalone("hi")
    );
    assert!(
        InputEvent::from_wire(&serde_json::json!({"tool_call_id": "c1", "content": true}))
            .unwrap_err()
            .to_string()
            .contains("supports only")
    );
    let tool = weather_tool();
    let span = SpanTokens::ToolCall { tokens: vec![4] };
    let mut decode_fn = decode;
    let resolved = resolve_span(
        &span,
        std::slice::from_ref(&tool),
        ToolSerializer::MiniCpm4Xml,
        &mut decode_fn,
    );
    assert!(matches!(resolved, ClosedSpan::ToolCall { .. }));
}

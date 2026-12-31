use magnitude_duplex::SafeToolCall;
use magnitude_duplex_runtime::{InputEvent, UnitResult, UnitTimings};
use magnitude_duplex_serve::events::{
    session_closed, session_created, think_events, tool_call_events, unit_committed,
    unit_finished_events, unit_started,
};
use magnitude_duplex_serve::protocol::{parse_client_message, ClientMessage, SessionSummary};
use serde_json::{json, Map, Value};

fn weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
            },
        },
    })
}

#[test]
fn parses_session_init_nested_and_flat() {
    let nested = json!({
        "type": "session.init",
        "payload": {
            "generate_audio": true,
            "system_prompt": "You are helpful.",
            "tools": [weather_tool()],
            "max_spoken_tokens": 12,
            "non_spoken_budget_listen": 9,
            "non_spoken_budget_speak": 11,
            "force_listen_count": 2,
            "speak_threshold": 0.42,
            "language": "en",
        },
    });
    let ClientMessage::SessionInit(init) = parse_client_message(nested).unwrap() else {
        panic!("expected session.init");
    };
    assert_eq!(init.system.as_deref(), Some("You are helpful."));
    assert_eq!(init.tools.as_ref().unwrap().len(), 1);
    assert_eq!(init.tools.as_ref().unwrap()[0].function.name, "get_weather");
    assert_eq!(init.generate_audio, Some(true));
    assert_eq!(init.max_spoken_tokens, Some(12));
    assert_eq!(init.non_spoken_budget_listen, Some(9));
    assert_eq!(init.non_spoken_budget_speak, Some(11));
    assert_eq!(init.force_listen_count, Some(2));
    assert_eq!(init.speak_threshold, Some(0.42));
    assert_eq!(init.language.as_deref(), Some("en"));

    let flat = json!({
        "type": "session.init",
        "system": { "segments": [{ "kind": "text", "text": "A" }, { "kind": "text", "text": "B" }] },
        "generate_audio": false,
    });
    let ClientMessage::SessionInit(init) = parse_client_message(flat).unwrap() else {
        panic!("expected session.init");
    };
    assert_eq!(init.system.as_deref(), Some("AB"));
    assert!(!init.generate_audio.unwrap());

    let bad = json!({ "type": "session.init", "tools": [{ "type": "function" }] });
    assert!(parse_client_message(bad).is_err());
    let bad_threshold = json!({ "type": "session.init", "speak_threshold": "high" });
    assert!(parse_client_message(bad_threshold).is_err());
    let bad_payload = json!({ "type": "session.init", "payload": "not-an-object" });
    assert!(parse_client_message(bad_payload).is_err());
    let bad_input = json!({ "type": "input.append", "input": [1, 2] });
    assert!(parse_client_message(bad_input).is_err());
    let null_system = json!({
        "type": "session.init",
        "system": null,
        "system_prompt": "fallback",
    });
    let ClientMessage::SessionInit(init) = parse_client_message(null_system).unwrap() else {
        panic!("expected session.init");
    };
    assert_eq!(init.system.as_deref(), Some("fallback"));
}

#[test]
fn parses_input_append_with_events_and_tool_result() {
    let append = json!({
        "type": "input.append",
        "input": {
            "input_id": "u1",
            "audio_base64": "AAAA",
            "tool_results": [{ "tool_call_id": "call_0_0", "content": { "weather": "sunny" } }],
            "event": { "type": "standalone_event", "content": "note" },
        },
    });
    let ClientMessage::InputAppend(append) = parse_client_message(append).unwrap() else {
        panic!("expected input.append");
    };
    assert_eq!(append.input_id.as_deref(), Some("u1"));
    assert_eq!(append.audio_base64.as_deref(), Some("AAAA"));
    assert_eq!(append.events.len(), 2);
    assert_eq!(
        append.events[0],
        InputEvent::ToolResponse {
            call_id: "call_0_0".into(),
            content: "{\"weather\": \"sunny\"}".into(),
        }
    );

    let flat = json!({
        "type": "input.append",
        "input_id": 7,
        "audio_base64": "AAAA",
    });
    let ClientMessage::InputAppend(append) = parse_client_message(flat).unwrap() else {
        panic!("expected input.append");
    };
    assert_eq!(append.input_id.as_deref(), Some("7"));
    assert!(append.events.is_empty());

    let result = json!({
        "type": "input.tool_result",
        "tool_call_id": "call_1_0",
        "content": "Sunny, 24C",
    });
    let ClientMessage::ToolResult(event) = parse_client_message(result).unwrap() else {
        panic!("expected tool result");
    };
    assert_eq!(
        event,
        InputEvent::ToolResponse {
            call_id: "call_1_0".into(),
            content: "Sunny, 24C".into(),
        }
    );

    let bad = json!({ "type": "input.tool_result", "content": "x" });
    assert!(parse_client_message(bad).is_err());
    let unknown = json!({ "type": "nope" });
    assert!(parse_client_message(unknown).is_err());
    let not_object = json!([1, 2, 3]);
    assert!(parse_client_message(not_object).is_err());
}

#[test]
fn parses_session_close_and_standalone() {
    assert!(matches!(
        parse_client_message(json!({ "type": "session.close" })).unwrap(),
        ClientMessage::SessionClose
    ));
    let ClientMessage::Standalone(event) =
        parse_client_message(json!({ "type": "input.standalone_event", "content": "hi" })).unwrap()
    else {
        panic!("expected standalone");
    };
    assert_eq!(
        event,
        InputEvent::Standalone {
            content: "hi".into()
        }
    );
    let ClientMessage::Standalone(object) = parse_client_message(json!({
        "type": "input.standalone_event",
        "content": { "note": 1 },
    }))
    .unwrap() else {
        panic!("expected standalone");
    };
    assert_eq!(
        object,
        InputEvent::from_wire(&json!({ "type": "standalone_event", "content": { "note": 1 } }))
            .unwrap()
    );
}

#[test]
fn serializes_lifecycle_and_unit_events() {
    let tools = vec![magnitude_duplex::OpenAIToolDefinition::from_json(&weather_tool()).unwrap()];
    let summary = SessionSummary {
        system_prompt: Some("prompt"),
        tools: &tools,
        generate_audio: true,
        max_spoken_tokens: 24,
        non_spoken_budget_listen: 45,
        non_spoken_budget_speak: 25,
        force_listen_count: 0,
        speak_threshold: 0.3,
        language: Some("en"),
    };
    let created = session_created("sess-1", "minicpm-o5-5-realtime", &summary);
    assert_eq!(created["type"], "session.created");
    assert_eq!(created["session_id"], "sess-1");
    assert_eq!(
        created["config"]["tools"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(created["config"]["generate_audio"], true);
    assert_eq!(session_closed("client_closed")["reason"], "client_closed");

    let started = unit_started(
        0,
        true,
        &[InputEvent::ToolResponse {
            call_id: "call_0_0".into(),
            content: "ok".into(),
        }],
    );
    assert_eq!(started["has_audio"], true);
    assert_eq!(started["tool_events"][0]["tool_call_id"], "call_0_0");

    assert!(think_events(0, "").is_empty());
    assert_eq!(think_events(0, "hmm").len(), 3);

    let mut arguments = Map::new();
    arguments.insert("city".into(), Value::String("Berlin".into()));
    let call = SafeToolCall {
        wire: "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\"}}".into(),
        name: Some("get_weather".into()),
        arguments: Some(arguments),
        error: None,
    };
    let calls = tool_call_events(0, &[call]);
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[2]["type"], "response.tool_call.done");
    assert_eq!(calls[2]["tool_call_id"], "call_0_0");
    assert_eq!(calls[2]["arguments"]["city"], "Berlin");
}

fn sample_result() -> UnitResult {
    UnitResult {
        unit_index: 3,
        is_listen: false,
        is_speaking: true,
        p_speak: Some(0.75),
        ls_decision: Some("binary_speak".into()),
        spoken_text: "hello".into(),
        spoken_terminator: Some("spoken_turn_eos".into()),
        spoken_token_ids: vec![1, 2],
        non_spoken_token_ids: vec![3],
        non_spoken_terminator: Some("no_action".into()),
        think_text: "plan".into(),
        tool_calls: Vec::new(),
        spans: Vec::new(),
        spoken_entries: Vec::new(),
        audio: vec![0.25, -0.25],
        audio_tokens: 1,
        position_after: 123,
        timings: UnitTimings {
            audio_ms: 1.0,
            llm_ms: 2.0,
            tts_ms: 3.0,
            token2wav_ms: 4.0,
            t2w_encoder_ms: 5.0,
            t2w_flow_ms: 6.0,
            t2w_hift_ms: 7.0,
            total_ms: 10.0,
        },
    }
}

#[test]
fn serializes_unit_committed_with_timings() {
    let result = sample_result();
    let committed = unit_committed(3, &result);
    assert_eq!(committed["unit"], 3);
    assert_eq!(committed["decision"], "binary_speak");
    assert_eq!(committed["text"], "hello");
    assert_eq!(committed["spoken_terminator"], "spoken_turn_eos");
    assert_eq!(committed["timings"]["audio_ms"], 1.0);
    assert_eq!(committed["timings"]["llm_ms"], 2.0);
    assert_eq!(committed["timings"]["tts_ms"], 3.0);
    assert_eq!(committed["timings"]["token2wav_ms"], 4.0);
    assert_eq!(committed["audio_samples"], 2);
    assert_eq!(committed["audio_tokens"], 1);
    assert_eq!(committed["position_after"], 123);
}

#[test]
fn emits_output_audio_delta_before_the_unit_commit() {
    let events = unit_finished_events(3, &sample_result());
    let audio = events
        .iter()
        .find(|event| event["type"] == "response.output.delta")
        .expect("an audio delta event");
    assert_eq!(audio["kind"], "audio");
    assert_eq!(audio["sample_rate"], 24_000);
    assert_eq!(audio["format"], "f32le");
    assert!(
        audio["audio"]
            .as_str()
            .is_some_and(|audio| !audio.is_empty()),
        "audio base64 is present"
    );
    let committed = events
        .iter()
        .position(|event| event["type"] == "response.unit.committed")
        .expect("a committed event");
    let delta = events
        .iter()
        .position(|event| event["type"] == "response.output.delta")
        .expect("a delta event");
    assert!(delta < committed);
}

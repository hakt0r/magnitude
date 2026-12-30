//! Server event serialization for the MiniCPM-o duplex realtime subset.
use magnitude_duplex::{OpenAIToolDefinition, SafeToolCall};
use magnitude_duplex_runtime::{InputEvent, UnitResult};
use serde_json::{json, Value};

use crate::audio::{encode_f32_base64, OUTPUT_AUDIO_CHUNK_SAMPLES, OUTPUT_SAMPLE_RATE};
use crate::protocol::SessionSummary;

pub fn queue_done() -> Value {
    json!({ "type": "session.queue_done" })
}

pub fn session_created(session_id: &str, model: &str, summary: &SessionSummary<'_>) -> Value {
    let tools: Vec<Value> = summary
        .tools
        .iter()
        .map(OpenAIToolDefinition::to_json)
        .collect();
    json!({
        "type": "session.created",
        "session_id": session_id,
        "model": model,
        "config": {
            "system_prompt": summary.system_prompt,
            "tools": tools,
            "generate_audio": summary.generate_audio,
            "max_spoken_tokens": summary.max_spoken_tokens,
            "non_spoken_budget_listen": summary.non_spoken_budget_listen,
            "non_spoken_budget_speak": summary.non_spoken_budget_speak,
            "force_listen_count": summary.force_listen_count,
            "speak_threshold": summary.speak_threshold,
            "language": summary.language,
        },
    })
}

pub fn session_closed(reason: &str) -> Value {
    json!({ "type": "session.closed", "reason": reason })
}

pub fn error_event(code: &str, message: &str) -> Value {
    json!({
        "type": "error",
        "error": { "type": code, "code": code, "message": message },
    })
}

pub fn unit_started(unit: usize, has_audio: bool, events: &[InputEvent]) -> Value {
    let mut tool_events = Vec::new();
    let mut standalone_events = Vec::new();
    for event in events {
        match event {
            InputEvent::Standalone { content } => {
                standalone_events.push(json!({ "type": "standalone_event", "content": content }));
            }
            InputEvent::ToolStarted { call_id } => {
                tool_events.push(json!({ "type": "tool_started", "tool_call_id": call_id }));
            }
            InputEvent::ToolResponse { call_id, content } => {
                tool_events.push(json!({
                    "type": "tool_response",
                    "tool_call_id": call_id,
                    "content": content,
                }));
            }
        }
    }
    json!({
        "type": "response.unit.started",
        "unit": unit,
        "has_audio": has_audio,
        "tool_events": tool_events,
        "standalone_events": standalone_events,
    })
}

pub fn think_events(unit: usize, text: &str) -> Vec<Value> {
    if text.is_empty() {
        return Vec::new();
    }
    vec![
        json!({ "type": "response.think.begin", "unit": unit }),
        json!({ "type": "response.think.delta", "unit": unit, "text": text }),
        json!({ "type": "response.think.end", "unit": unit, "text": text }),
    ]
}

pub fn tool_call_id(unit: usize, index: usize) -> String {
    format!("call_{unit}_{index}")
}

pub fn tool_call_events(unit: usize, calls: &[SafeToolCall]) -> Vec<Value> {
    let mut events = Vec::new();
    for (index, call) in calls.iter().enumerate() {
        let id = tool_call_id(unit, index);
        let name = call.name.clone();
        events.push(json!({
            "type": "response.tool_call.begin",
            "unit": unit,
            "index": index,
            "tool_call_id": id,
            "name": name,
        }));
        events.push(json!({
            "type": "response.tool_call.delta",
            "unit": unit,
            "index": index,
            "tool_call_id": id,
            "text": call.wire,
        }));
        events.push(json!({
            "type": "response.tool_call.done",
            "unit": unit,
            "index": index,
            "tool_call_id": id,
            "name": name,
            "arguments": call.arguments,
            "wire": call.wire,
            "error": call.error,
        }));
    }
    events
}

pub fn spoken_events(unit: usize, result: &UnitResult) -> Vec<Value> {
    let mut events = Vec::new();
    if !result.spoken_text.is_empty() {
        events.push(json!({
            "type": "response.spoken.delta",
            "unit": unit,
            "text": result.spoken_text,
            "is_listen": result.is_listen,
            "decision": result.ls_decision,
            "p_speak": result.p_speak,
        }));
    }
    events.push(json!({
        "type": "response.spoken.end",
        "unit": unit,
        "text": result.spoken_text,
        "full_text": result.spoken_text,
        "is_listen": result.is_listen,
        "speaking": result.is_speaking,
        "decision": result.ls_decision,
        "p_speak": result.p_speak,
        "reason": result.spoken_terminator,
    }));
    events
}

pub fn audio_delta_events(unit: usize, samples: &[f32]) -> Vec<Value> {
    samples
        .chunks(OUTPUT_AUDIO_CHUNK_SAMPLES)
        .map(|chunk| {
            json!({
                "type": "response.output.delta",
                "kind": "audio",
                "unit": unit,
                "sample_rate": OUTPUT_SAMPLE_RATE,
                "format": "f32le",
                "samples": chunk.len(),
                "audio": encode_f32_base64(chunk),
            })
        })
        .collect()
}

pub fn non_spoken_end(unit: usize, result: &UnitResult) -> Value {
    json!({
        "type": "response.non_spoken.end",
        "unit": unit,
        "terminator": result.non_spoken_terminator,
    })
}

pub fn unit_committed(unit: usize, result: &UnitResult) -> Value {
    let tool_calls: Vec<Value> = result
        .tool_calls
        .iter()
        .enumerate()
        .map(|(index, call)| {
            json!({
                "tool_call_id": tool_call_id(unit, index),
                "name": call.name,
                "arguments": call.arguments,
                "wire": call.wire,
                "error": call.error,
            })
        })
        .collect();
    let timings = result.timings;
    json!({
        "type": "response.unit.committed",
        "unit": unit,
        "is_listen": result.is_listen,
        "speaking": result.is_speaking,
        "decision": result.ls_decision,
        "p_speak": result.p_speak,
        "text": result.spoken_text,
        "spoken_terminator": result.spoken_terminator,
        "terminator": result.non_spoken_terminator,
        "tool_calls": tool_calls,
        "audio_samples": result.audio.len(),
        "audio_tokens": result.audio_tokens,
        "position_after": result.position_after,
        "timings": {
            "audio_encode_ms": timings.audio_encode_ms,
            "llm_ms": timings.llm_ms,
            "tts_ms": timings.tts_ms,
            "token2wav_ms": timings.token2wav_ms,
            "total_ms": timings.total_ms,
        },
    })
}

pub fn unit_finished_events(unit: usize, result: &UnitResult) -> Vec<Value> {
    let mut events = think_events(unit, &result.think_text);
    events.extend(tool_call_events(unit, &result.tool_calls));
    events.extend(spoken_events(unit, result));
    events.extend(audio_delta_events(unit, &result.audio));
    events.push(non_spoken_end(unit, result));
    events.push(unit_committed(unit, result));
    events
}

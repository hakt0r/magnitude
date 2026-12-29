//! Input event slot token builders and ordinary/special token stream rendering.
use crate::json_fmt::py_json_dumps;
use crate::tokens::{ProtocolVocab, SpecialTokenKey, SpecialTokenRegistry, TokenError};
use serde_json::Value;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EventError {
    Normalize(String),
    Encode(String),
    Token(TokenError),
}

impl fmt::Display for EventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Normalize(message) => write!(f, "{message}"),
            Self::Encode(message) => write!(f, "event payload encoding failed: {message}"),
            Self::Token(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for EventError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputEvent {
    Standalone { content: String },
    ToolStarted { call_id: String },
    ToolResponse { call_id: String, content: String },
}

impl InputEvent {
    pub fn from_wire(value: &Value) -> Result<Self, EventError> {
        let map = value.as_object().ok_or_else(|| {
            EventError::Normalize("event must be a JSON object or a call_id wire pair".to_owned())
        })?;
        let event_type = map
            .get("type")
            .or_else(|| map.get("event"))
            .and_then(Value::as_str)
            .unwrap_or("tool_response");
        if event_type == "standalone_event" {
            let content = map.get("content").ok_or_else(|| {
                EventError::Normalize("standalone_event needs content".to_owned())
            })?;
            let text = match content {
                Value::String(text) => text.clone(),
                other => py_json_dumps(other),
            };
            return Ok(Self::standalone(text));
        }
        let call_id = map
            .get("call_id")
            .or_else(|| map.get("id"))
            .or_else(|| map.get("tool_call_id"))
            .and_then(value_text)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                EventError::Normalize("tool event missing call_id/tool_call_id".to_owned())
            })?;
        if event_type == "tool_started" || event_type == "started" {
            return Ok(Self::tool_started(call_id));
        }
        let raw = map.get("content").or_else(|| map.get("response"));
        Ok(Self::ToolResponse {
            call_id,
            content: normalize_tool_response_content(raw)?,
        })
    }

    pub fn standalone(content: impl Into<String>) -> Self {
        Self::Standalone {
            content: content.into(),
        }
    }

    pub fn tool_started(call_id: impl Into<String>) -> Self {
        Self::ToolStarted {
            call_id: call_id.into(),
        }
    }

    pub fn tool_response(
        call_id: impl Into<String>,
        content: Option<&Value>,
    ) -> Result<Self, EventError> {
        Ok(Self::ToolResponse {
            call_id: call_id.into(),
            content: normalize_tool_response_content(content)?,
        })
    }
}

fn value_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

pub fn normalize_tool_response_content(raw: Option<&Value>) -> Result<String, EventError> {
    match raw {
        None => Ok("null".to_owned()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(value @ (Value::Object(_) | Value::Array(_))) => Ok(py_json_dumps(value)),
        Some(other) => Err(EventError::Normalize(format!(
            "tool response content supports only str/dict/list/None, got {other:?}"
        ))),
    }
}

pub fn event_ids(
    vocab: &ProtocolVocab,
    events: &[InputEvent],
    encode: &mut dyn FnMut(&str) -> Result<Vec<u32>, String>,
) -> Result<Vec<u32>, EventError> {
    if events.is_empty() {
        return Ok(Vec::new());
    }
    let mut ids = vec![sid(vocab, SpecialTokenKey::InputEventSlotStart)?];
    for event in events {
        match event {
            InputEvent::Standalone { content } => {
                ids.push(sid(vocab, SpecialTokenKey::StandaloneEventStart)?);
                ids.extend(encode(content).map_err(EventError::Encode)?);
                ids.push(sid(vocab, SpecialTokenKey::StandaloneEventEnd)?);
            }
            InputEvent::ToolStarted { call_id } => {
                ids.push(sid(vocab, SpecialTokenKey::ToolResponseEventStart)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolCallIdStart)?);
                ids.extend(encode(call_id).map_err(EventError::Encode)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolCallIdEnd)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolStarted)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolResponseEventEnd)?);
            }
            InputEvent::ToolResponse { call_id, content } => {
                ids.push(sid(vocab, SpecialTokenKey::ToolResponseEventStart)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolCallIdStart)?);
                ids.extend(encode(call_id).map_err(EventError::Encode)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolCallIdEnd)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolResponseStart)?);
                ids.extend(encode(content).map_err(EventError::Encode)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolResponseEnd)?);
                ids.push(sid(vocab, SpecialTokenKey::ToolResponseEventEnd)?);
            }
        }
    }
    ids.push(sid(vocab, SpecialTokenKey::InputEventSlotEnd)?);
    Ok(ids)
}

pub fn render_token_stream(
    registry: &SpecialTokenRegistry,
    ids: &[u32],
    decode: &mut dyn FnMut(&[u32]) -> Result<String, String>,
) -> String {
    let mut out = String::new();
    let mut ordinary: Vec<u32> = Vec::new();
    for token_id in ids {
        if let Some(display) = registry.display_name(*token_id) {
            if !ordinary.is_empty() {
                out.push_str(&flush(&ordinary, decode));
                ordinary.clear();
            }
            out.push_str(display);
        } else {
            ordinary.push(*token_id);
        }
    }
    if !ordinary.is_empty() {
        out.push_str(&flush(&ordinary, decode));
    }
    out
}

fn flush(ordinary: &[u32], decode: &mut dyn FnMut(&[u32]) -> Result<String, String>) -> String {
    if let Ok(text) = decode(ordinary) {
        return text;
    }
    ordinary
        .iter()
        .map(|token_id| decode(&[*token_id]).unwrap_or_else(|_| format!("<id:{token_id}>")))
        .collect()
}

fn sid(vocab: &ProtocolVocab, key: SpecialTokenKey) -> Result<u32, EventError> {
    vocab.token_id(key).map_err(EventError::Token)
}

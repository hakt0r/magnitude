//! Wire protocol: client message parsing for the MiniCPM-o duplex realtime subset.
use magnitude_duplex::OpenAIToolDefinition;
use magnitude_duplex_runtime::InputEvent;
use serde_json::{Map, Value};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("{0}")]
    Invalid(String),
}

#[derive(Clone, Debug, Default)]
pub struct SessionInit {
    pub system: Option<String>,
    pub tools: Option<Vec<OpenAIToolDefinition>>,
    pub generate_audio: Option<bool>,
    pub max_spoken_tokens: Option<usize>,
    pub non_spoken_budget_listen: Option<usize>,
    pub non_spoken_budget_speak: Option<usize>,
    pub force_listen_count: Option<u32>,
    pub speak_threshold: Option<f32>,
    pub language: Option<String>,
    pub fc_duplex: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct InputAppend {
    pub input_id: Option<String>,
    pub audio_base64: Option<String>,
    pub events: Vec<InputEvent>,
}

#[derive(Clone, Debug)]
pub enum ClientMessage {
    SessionInit(SessionInit),
    InputAppend(InputAppend),
    ToolResult(InputEvent),
    Standalone(InputEvent),
    SessionClose,
}

pub struct SessionSummary<'a> {
    pub system_prompt: Option<&'a str>,
    pub tools: &'a [OpenAIToolDefinition],
    pub generate_audio: bool,
    pub max_spoken_tokens: usize,
    pub non_spoken_budget_listen: usize,
    pub non_spoken_budget_speak: usize,
    pub force_listen_count: u32,
    pub speak_threshold: f32,
    pub language: Option<&'a str>,
}

pub fn parse_client_message(value: Value) -> Result<ClientMessage, ProtocolError> {
    let object = value
        .as_object()
        .ok_or_else(|| ProtocolError::Invalid("message must be a JSON object".into()))?;
    let kind = object
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ProtocolError::Invalid("message is missing a string type".into()))?;
    match kind {
        "session.init" => {
            let payload = payload_object(object, "payload")?;
            parse_session_init(payload).map(ClientMessage::SessionInit)
        }
        "input.append" => {
            let payload = payload_object(object, "input")?;
            parse_input_append(payload).map(ClientMessage::InputAppend)
        }
        "input.tool_result" => parse_tool_result(object).map(ClientMessage::ToolResult),
        "input.standalone_event" => parse_standalone(object).map(ClientMessage::Standalone),
        "session.close" => Ok(ClientMessage::SessionClose),
        other => Err(ProtocolError::Invalid(format!(
            "unknown message type '{other}'"
        ))),
    }
}

fn payload_object<'a>(
    object: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a Map<String, Value>, ProtocolError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(object),
        Some(Value::Object(map)) => Ok(map),
        Some(_) => Err(ProtocolError::Invalid(format!(
            "{key} must be a JSON object"
        ))),
    }
}

fn parse_session_init(map: &Map<String, Value>) -> Result<SessionInit, ProtocolError> {
    let system = parse_system(map)?;
    let tools = parse_tools(map.get("tools"))?;
    Ok(SessionInit {
        system,
        tools,
        generate_audio: optional_bool(map, "generate_audio")?,
        max_spoken_tokens: optional_usize(map, "max_spoken_tokens")?,
        non_spoken_budget_listen: optional_usize(map, "non_spoken_budget_listen")?,
        non_spoken_budget_speak: optional_usize(map, "non_spoken_budget_speak")?,
        force_listen_count: optional_u32(map, "force_listen_count")?,
        speak_threshold: optional_f32(map, "speak_threshold")?,
        language: optional_string(map, "language")?,
        fc_duplex: optional_bool(map, "fc_duplex")?,
    })
}

fn parse_system(map: &Map<String, Value>) -> Result<Option<String>, ProtocolError> {
    if let Some(value) = map.get("system") {
        match value {
            Value::Null => {}
            Value::String(text) => return Ok(Some(text.clone())),
            Value::Object(object) => return parse_system_object(object).map(Some),
            other => {
                return Err(ProtocolError::Invalid(format!(
                    "system must be a string or object, got {other}"
                )))
            }
        }
    }
    for key in ["system_prompt", "instructions"] {
        if let Some(value) = map.get(key) {
            if let Value::String(text) = value {
                return Ok(Some(text.clone()));
            }
            if !value.is_null() {
                return Err(ProtocolError::Invalid(format!("{key} must be a string")));
            }
        }
    }
    Ok(None)
}

fn parse_system_object(object: &Map<String, Value>) -> Result<String, ProtocolError> {
    let Some(segments) = object.get("segments") else {
        return Err(ProtocolError::Invalid(
            "system object must carry segments".into(),
        ));
    };
    let segments = segments
        .as_array()
        .ok_or_else(|| ProtocolError::Invalid("system.segments must be an array".into()))?;
    let mut text = String::new();
    for segment in segments {
        let kind = segment
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("text");
        if kind != "text" {
            return Err(ProtocolError::Invalid(format!(
                "system segment kind '{kind}' is not supported"
            )));
        }
        let part = segment
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| ProtocolError::Invalid("text segment needs text".into()))?;
        text.push_str(part);
    }
    Ok(text)
}

fn parse_tools(value: Option<&Value>) -> Result<Option<Vec<OpenAIToolDefinition>>, ProtocolError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let list = value
        .as_array()
        .ok_or_else(|| ProtocolError::Invalid("tools must be an array".into()))?;
    let mut tools = Vec::with_capacity(list.len());
    for item in list {
        let tool = OpenAIToolDefinition::from_json(item)
            .map_err(|error| ProtocolError::Invalid(error.to_string()))?;
        tools.push(tool);
    }
    Ok(Some(tools))
}

fn parse_input_append(map: &Map<String, Value>) -> Result<InputAppend, ProtocolError> {
    let input_id = match map.get("input_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(Value::Number(number)) => Some(number.to_string()),
        Some(_) => {
            return Err(ProtocolError::Invalid(
                "input_id must be a string or number".into(),
            ));
        }
    };
    let audio_base64 = match map.get("audio_base64") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => {
            return Err(ProtocolError::Invalid(
                "audio_base64 must be a string".into(),
            ));
        }
    };
    let mut events = Vec::new();
    for key in ["tool_results", "events"] {
        if let Some(value) = map.get(key) {
            if value.is_null() {
                continue;
            }
            let list = value
                .as_array()
                .ok_or_else(|| ProtocolError::Invalid(format!("{key} must be an array")))?;
            for item in list {
                events.push(
                    InputEvent::from_wire(item)
                        .map_err(|error| ProtocolError::Invalid(error.to_string()))?,
                );
            }
        }
    }
    for key in ["event", "tool_result"] {
        if let Some(value) = map.get(key) {
            if value.is_null() {
                continue;
            }
            events.push(
                InputEvent::from_wire(value)
                    .map_err(|error| ProtocolError::Invalid(error.to_string()))?,
            );
        }
    }
    Ok(InputAppend {
        input_id,
        audio_base64,
        events,
    })
}

fn parse_tool_result(map: &Map<String, Value>) -> Result<InputEvent, ProtocolError> {
    let payload = payload_object(map, "payload")?;
    let call_id = ["tool_call_id", "call_id", "id"]
        .iter()
        .filter_map(|key| payload.get(*key))
        .find_map(|value| match value {
            Value::String(text) if !text.is_empty() => Some(text.clone()),
            Value::Number(number) => Some(number.to_string()),
            _ => None,
        })
        .ok_or_else(|| ProtocolError::Invalid("input.tool_result needs tool_call_id".into()))?;
    let content = payload.get("content");
    InputEvent::tool_response(call_id, content)
        .map_err(|error| ProtocolError::Invalid(error.to_string()))
}

fn parse_standalone(map: &Map<String, Value>) -> Result<InputEvent, ProtocolError> {
    let payload = payload_object(map, "payload")?;
    let content = payload
        .get("content")
        .ok_or_else(|| ProtocolError::Invalid("standalone event needs content".into()))?;
    let wire = Map::from_iter([
        (
            "type".to_owned(),
            Value::String("standalone_event".to_owned()),
        ),
        ("content".to_owned(), content.clone()),
    ]);
    InputEvent::from_wire(&Value::Object(wire))
        .map_err(|error| ProtocolError::Invalid(error.to_string()))
}

fn optional_bool(map: &Map<String, Value>, key: &str) -> Result<Option<bool>, ProtocolError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(ProtocolError::Invalid(format!("{key} must be a boolean"))),
    }
}

fn optional_string(map: &Map<String, Value>, key: &str) -> Result<Option<String>, ProtocolError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(ProtocolError::Invalid(format!("{key} must be a string"))),
    }
}

fn optional_usize(map: &Map<String, Value>, key: &str) -> Result<Option<usize>, ProtocolError> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let number = value
        .as_u64()
        .ok_or_else(|| ProtocolError::Invalid(format!("{key} must be a non-negative integer")))?;
    usize::try_from(number)
        .map(Some)
        .map_err(|_| ProtocolError::Invalid(format!("{key} exceeds the host range")))
}

fn optional_u32(map: &Map<String, Value>, key: &str) -> Result<Option<u32>, ProtocolError> {
    let Some(value) = optional_usize(map, key)? else {
        return Ok(None);
    };
    u32::try_from(value)
        .map(Some)
        .map_err(|_| ProtocolError::Invalid(format!("{key} exceeds u32")))
}

fn optional_f32(map: &Map<String, Value>, key: &str) -> Result<Option<f32>, ProtocolError> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let number = value
        .as_f64()
        .ok_or_else(|| ProtocolError::Invalid(format!("{key} must be a number")))?;
    Ok(Some(number as f32))
}

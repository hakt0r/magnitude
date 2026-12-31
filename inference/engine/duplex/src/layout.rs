//! Token layouts for the system prefill and per-unit input frame.
use crate::events::{event_ids, EventError, InputEvent};
use crate::tokens::{ProtocolVocab, SpecialTokenKey, TokenError};
use crate::tools::{OpenAIToolDefinition, ToolError, ToolSerializer};
use std::fmt;

pub const AUDIO_SAMPLE_RATE: u32 = 16_000;
pub const AUDIO_PLACEHOLDERS_PER_UNIT: usize = 10;
pub const UNIT_CHUNK_MS: u32 = 1000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    Token(TokenError),
    Encode(String),
    Tools(ToolError),
    Event(EventError),
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Token(error) => write!(f, "{error}"),
            Self::Encode(message) => write!(f, "ordinary encoding failed: {message}"),
            Self::Tools(error) => write!(f, "{error}"),
            Self::Event(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for LayoutError {}

impl From<TokenError> for LayoutError {
    fn from(error: TokenError) -> Self {
        Self::Token(error)
    }
}

impl From<ToolError> for LayoutError {
    fn from(error: ToolError) -> Self {
        Self::Tools(error)
    }
}

impl From<EventError> for LayoutError {
    fn from(error: EventError) -> Self {
        match error {
            EventError::Token(error) => Self::Token(error),
            EventError::Normalize(message) => Self::Event(EventError::Normalize(message)),
            EventError::Encode(message) => Self::Encode(message),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SystemSegment {
    Text(String),
    Audio,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefillPart {
    TokenIds(Vec<u32>),
    Audio { segment_index: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemPrefillPlan {
    pub parts: Vec<PrefillPart>,
    pub audit_token_ids: Vec<u32>,
    pub audio_segment_count: usize,
}

pub fn build_system_prefill_plan(
    vocab: &ProtocolVocab,
    segments: &[SystemSegment],
    tools: &[OpenAIToolDefinition],
    serializer: ToolSerializer,
    validate_tools: bool,
    encode_ordinary: &mut dyn FnMut(&str) -> Result<Vec<u32>, String>,
) -> Result<SystemPrefillPlan, LayoutError> {
    let mut parts = Vec::new();
    let mut audit_token_ids = Vec::new();
    let mut audio_segment_count = 0;
    append_token_ids(
        &mut parts,
        &mut audit_token_ids,
        [
            vec![vocab.token_id(SpecialTokenKey::ImStart)?],
            encode_text(encode_ordinary, "system\n")?,
        ]
        .concat(),
    );
    for (index, segment) in segments.iter().enumerate() {
        match segment {
            SystemSegment::Text(text) => {
                let ids = encode_text(encode_ordinary, text)?;
                append_token_ids(&mut parts, &mut audit_token_ids, ids);
            }
            SystemSegment::Audio => {
                append_token_ids(
                    &mut parts,
                    &mut audit_token_ids,
                    vec![vocab.token_id(SpecialTokenKey::AudioStart)?],
                );
                parts.push(PrefillPart::Audio {
                    segment_index: index,
                });
                append_token_ids(
                    &mut parts,
                    &mut audit_token_ids,
                    vec![vocab.token_id(SpecialTokenKey::AudioEnd)?],
                );
                audio_segment_count += 1;
            }
        }
    }
    if !tools.is_empty() {
        let block = serializer.render_tool_system_block(tools, validate_tools)?;
        for text in [&block.preamble, &block.definitions, &block.guidelines] {
            let ids = encode_text(encode_ordinary, text)?;
            append_token_ids(&mut parts, &mut audit_token_ids, ids);
        }
    }
    append_token_ids(
        &mut parts,
        &mut audit_token_ids,
        vec![vocab.token_id(SpecialTokenKey::ImEnd)?],
    );
    Ok(SystemPrefillPlan {
        parts,
        audit_token_ids,
        audio_segment_count,
    })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitInput {
    pub audio_placeholders: Option<usize>,
    pub events: Vec<InputEvent>,
}

pub fn unit_prefill_ids(
    vocab: &ProtocolVocab,
    input: &UnitInput,
    encode_ordinary: &mut dyn FnMut(&str) -> Result<Vec<u32>, String>,
) -> Result<Vec<u32>, LayoutError> {
    let mut ids = vec![vocab.token_id(SpecialTokenKey::UnitStart)?];
    if let Some(count) = input.audio_placeholders {
        ids.push(vocab.token_id(SpecialTokenKey::UserAudioSlotStart)?);
        let placeholder = vocab.token_id(SpecialTokenKey::AudioPlaceholder)?;
        ids.extend(std::iter::repeat_n(placeholder, count));
        ids.push(vocab.token_id(SpecialTokenKey::UserAudioSlotEnd)?);
    }
    ids.extend(event_ids(vocab, &input.events, encode_ordinary)?);
    ids.push(vocab.token_id(SpecialTokenKey::AiSpokenSlotStart)?);
    Ok(ids)
}

fn append_token_ids(
    parts: &mut Vec<PrefillPart>,
    audit_token_ids: &mut Vec<u32>,
    token_ids: Vec<u32>,
) {
    if token_ids.is_empty() {
        return;
    }
    audit_token_ids.extend(token_ids.iter().copied());
    if let Some(PrefillPart::TokenIds(previous)) = parts.last_mut() {
        previous.extend(token_ids);
        return;
    }
    parts.push(PrefillPart::TokenIds(token_ids));
}

fn encode_text(
    encode_ordinary: &mut dyn FnMut(&str) -> Result<Vec<u32>, String>,
    text: &str,
) -> Result<Vec<u32>, LayoutError> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    encode_ordinary(text).map_err(LayoutError::Encode)
}

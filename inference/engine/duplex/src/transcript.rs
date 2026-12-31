//! Decode a protocol token stream into per-unit output and closed spans.
use crate::events::render_token_stream;
use crate::tokens::{ProtocolVocab, SpecialTokenKey};
use crate::tools::{
    safe_deserialize_tool_call, OpenAIToolDefinition, SafeToolCall, ToolSerializer,
};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitOutput {
    pub is_listen: Option<bool>,
    pub spoken_text: String,
    pub non_spoken_terminator: Option<String>,
    pub raw_non_spoken: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedOutput {
    pub units: Vec<UnitOutput>,
    pub spoken_text: String,
    pub think_text: String,
    pub tool_calls: Vec<SafeToolCall>,
    pub output_ids: Vec<u32>,
    pub output_render: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpanTokens {
    Think { tokens: Vec<u32> },
    ToolCall { tokens: Vec<u32> },
}

impl SpanTokens {
    pub fn tokens(&self) -> &[u32] {
        match self {
            Self::Think { tokens } | Self::ToolCall { tokens } => tokens,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ClosedSpan {
    Think {
        text: String,
    },
    ToolCall {
        wire: String,
        tool_call: SafeToolCall,
    },
}

pub fn resolve_span(
    span: &SpanTokens,
    definitions: &[OpenAIToolDefinition],
    serializer: ToolSerializer,
    decode: &mut dyn FnMut(&[u32]) -> Result<String, String>,
) -> ClosedSpan {
    match span {
        SpanTokens::Think { tokens } => ClosedSpan::Think {
            text: flush(tokens, decode),
        },
        SpanTokens::ToolCall { tokens } => {
            let wire = flush(tokens, decode);
            let tool_call = safe_deserialize_tool_call(&wire, definitions, serializer);
            ClosedSpan::ToolCall { wire, tool_call }
        }
    }
}

pub fn decode_output_ids(
    vocab: &ProtocolVocab,
    ids: &[u32],
    definitions: &[OpenAIToolDefinition],
    serializer: ToolSerializer,
    decode: &mut dyn FnMut(&[u32]) -> Result<String, String>,
) -> DecodedOutput {
    let mut decoder = Decoder::new(vocab, definitions, serializer);
    for &tid in ids {
        decoder.feed(tid, decode);
    }
    decoder.finish(ids, decode)
}

struct TokenIds {
    unit_start: u32,
    unit_end: u32,
    spoken_start: u32,
    spoken_end: u32,
    non_spoken_start: u32,
    non_spoken_end: u32,
    listen: u32,
    speak: u32,
    think_start: u32,
    think_end: u32,
    tool_call_start: u32,
    tool_call_end: u32,
    no_action: u32,
    spoken_non_text: Vec<u32>,
    non_spoken_terminators: HashMap<u32, &'static str>,
}

impl TokenIds {
    fn from_vocab(vocab: &ProtocolVocab) -> Self {
        let id = |key| vocab.token_id(key).unwrap_or(u32::MAX);
        Self {
            unit_start: id(SpecialTokenKey::UnitStart),
            unit_end: id(SpecialTokenKey::UnitEnd),
            spoken_start: id(SpecialTokenKey::AiSpokenSlotStart),
            spoken_end: id(SpecialTokenKey::AiSpokenSlotEnd),
            non_spoken_start: id(SpecialTokenKey::AiNonSpokenSlotStart),
            non_spoken_end: id(SpecialTokenKey::AiNonSpokenSlotEnd),
            listen: id(SpecialTokenKey::Listen),
            speak: id(SpecialTokenKey::Speak),
            think_start: id(SpecialTokenKey::ThinkStart),
            think_end: id(SpecialTokenKey::ThinkEnd),
            tool_call_start: id(SpecialTokenKey::ToolCallStart),
            tool_call_end: id(SpecialTokenKey::ToolCallEnd),
            no_action: id(SpecialTokenKey::NoAction),
            spoken_non_text: vec![
                id(SpecialTokenKey::SpokenSlotEos),
                id(SpecialTokenKey::SpokenTurnEos),
                id(SpecialTokenKey::TtsPad),
            ],
            non_spoken_terminators: HashMap::from([
                (id(SpecialTokenKey::NonSpokenEos), "eos"),
                (
                    id(SpecialTokenKey::NonSpokenBudgetReached),
                    "budget_reached",
                ),
                (id(SpecialTokenKey::NonSpokenHold), "hold"),
                (id(SpecialTokenKey::NonSpokenAbort), "abort"),
            ]),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Spoken,
    NonSpoken,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpanMode {
    Think,
    ToolCall,
}

struct Decoder<'a> {
    vocab: &'a ProtocolVocab,
    ids: TokenIds,
    definitions: &'a [OpenAIToolDefinition],
    serializer: ToolSerializer,
    units: Vec<UnitOutput>,
    current: Option<UnitOutput>,
    slot: Option<Slot>,
    spoken_buffer: Vec<u32>,
    non_spoken_mode: Option<SpanMode>,
    think_buffer: Vec<u32>,
    tool_call_buffer: Vec<u32>,
    completed_thoughts: Vec<String>,
    tool_calls: Vec<SafeToolCall>,
}

impl<'a> Decoder<'a> {
    fn new(
        vocab: &'a ProtocolVocab,
        definitions: &'a [OpenAIToolDefinition],
        serializer: ToolSerializer,
    ) -> Self {
        Self {
            vocab,
            ids: TokenIds::from_vocab(vocab),
            definitions,
            serializer,
            units: Vec::new(),
            current: None,
            slot: None,
            spoken_buffer: Vec::new(),
            non_spoken_mode: None,
            think_buffer: Vec::new(),
            tool_call_buffer: Vec::new(),
            completed_thoughts: Vec::new(),
            tool_calls: Vec::new(),
        }
    }

    fn feed(&mut self, tid: u32, decode: &mut dyn FnMut(&[u32]) -> Result<String, String>) {
        if tid == self.ids.unit_start {
            self.current = Some(UnitOutput {
                is_listen: None,
                spoken_text: String::new(),
                non_spoken_terminator: None,
                raw_non_spoken: String::new(),
            });
            self.slot = None;
            return;
        }
        if tid == self.ids.unit_end {
            self.flush_spoken(decode);
            if let Some(unit) = self.current.take() {
                self.units.push(unit);
            }
            self.slot = None;
            self.spoken_buffer.clear();
            return;
        }
        if self.current.is_none() {
            return;
        }
        if tid == self.ids.spoken_start {
            self.slot = Some(Slot::Spoken);
            self.spoken_buffer.clear();
            if let Some(unit) = self.current.as_mut() {
                unit.is_listen.get_or_insert(false);
            }
            return;
        }
        if tid == self.ids.spoken_end {
            self.flush_spoken(decode);
            self.slot = None;
            return;
        }
        if tid == self.ids.non_spoken_start {
            self.slot = Some(Slot::NonSpoken);
            return;
        }
        if tid == self.ids.non_spoken_end {
            self.slot = None;
            return;
        }
        match self.slot {
            Some(Slot::Spoken) => self.feed_spoken(tid),
            Some(Slot::NonSpoken) => self.feed_non_spoken(tid, decode),
            None => {}
        }
    }

    fn finish(
        mut self,
        ids: &[u32],
        decode: &mut dyn FnMut(&[u32]) -> Result<String, String>,
    ) -> DecodedOutput {
        if self.non_spoken_mode == Some(SpanMode::Think) && !self.think_buffer.is_empty() {
            self.completed_thoughts
                .push(flush(&self.think_buffer, decode));
        } else if self.non_spoken_mode == Some(SpanMode::ToolCall)
            && !self.tool_call_buffer.is_empty()
        {
            let wire = flush(&self.tool_call_buffer, decode);
            self.tool_calls.push(safe_deserialize_tool_call(
                &wire,
                self.definitions,
                self.serializer,
            ));
        }
        let spoken_text = self
            .units
            .iter()
            .map(|unit| unit.spoken_text.as_str())
            .collect::<String>();
        DecodedOutput {
            units: self.units,
            spoken_text,
            think_text: self.completed_thoughts.concat(),
            tool_calls: self.tool_calls,
            output_ids: ids.to_vec(),
            output_render: render_token_stream(self.vocab.registry(), ids, decode),
        }
    }

    fn flush_spoken(&mut self, decode: &mut dyn FnMut(&[u32]) -> Result<String, String>) {
        if self.spoken_buffer.is_empty() {
            return;
        }
        let text = flush(&self.spoken_buffer, decode);
        if let Some(unit) = self.current.as_mut() {
            unit.spoken_text.push_str(&text);
        }
        self.spoken_buffer.clear();
    }

    fn feed_spoken(&mut self, tid: u32) {
        let Some(unit) = self.current.as_mut() else {
            return;
        };
        if tid == self.ids.listen {
            unit.is_listen = Some(true);
        } else if tid == self.ids.speak {
            unit.is_listen = Some(false);
        } else if self.is_ordinary(tid) {
            self.spoken_buffer.push(tid);
        }
    }

    fn feed_non_spoken(
        &mut self,
        tid: u32,
        decode: &mut dyn FnMut(&[u32]) -> Result<String, String>,
    ) {
        let rendered = match self.vocab.registry().display_name(tid) {
            Some(display) => display.to_owned(),
            None => flush(&[tid], decode),
        };
        if let Some(unit) = self.current.as_mut() {
            unit.raw_non_spoken.push_str(&rendered);
        }
        match self.non_spoken_mode {
            None => self.open_or_terminate(tid),
            Some(SpanMode::Think) => self.feed_think(tid, decode),
            Some(SpanMode::ToolCall) => self.feed_tool_call(tid, decode),
        }
    }

    fn open_or_terminate(&mut self, tid: u32) {
        if tid == self.ids.think_start {
            self.non_spoken_mode = Some(SpanMode::Think);
            self.think_buffer.clear();
        } else if tid == self.ids.tool_call_start {
            self.non_spoken_mode = Some(SpanMode::ToolCall);
            self.tool_call_buffer.clear();
        } else if tid == self.ids.no_action {
            self.set_terminator("no_action");
        } else if let Some(reason) = self.ids.non_spoken_terminators.get(&tid) {
            self.set_terminator(reason);
        }
    }

    fn feed_think(&mut self, tid: u32, decode: &mut dyn FnMut(&[u32]) -> Result<String, String>) {
        if tid == self.ids.think_end {
            self.completed_thoughts
                .push(flush(&self.think_buffer, decode));
            self.non_spoken_mode = None;
        } else if let Some(reason) = self.ids.non_spoken_terminators.get(&tid) {
            self.set_terminator(reason);
        } else if self.is_ordinary(tid) {
            self.think_buffer.push(tid);
        }
    }

    fn feed_tool_call(
        &mut self,
        tid: u32,
        decode: &mut dyn FnMut(&[u32]) -> Result<String, String>,
    ) {
        if tid == self.ids.tool_call_end {
            let wire = flush(&self.tool_call_buffer, decode);
            let call = safe_deserialize_tool_call(&wire, self.definitions, self.serializer);
            self.tool_calls.push(call);
            self.non_spoken_mode = None;
        } else if let Some(reason) = self.ids.non_spoken_terminators.get(&tid) {
            self.set_terminator(reason);
        } else if self.is_ordinary(tid) {
            self.tool_call_buffer.push(tid);
        }
    }

    fn set_terminator(&mut self, reason: &str) {
        if let Some(unit) = self.current.as_mut() {
            unit.non_spoken_terminator = Some(reason.to_owned());
        }
    }

    fn is_ordinary(&self, tid: u32) -> bool {
        self.vocab.registry().key_of_id(tid).is_none()
    }
}

fn flush(tokens: &[u32], decode: &mut dyn FnMut(&[u32]) -> Result<String, String>) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    if let Ok(text) = decode(tokens) {
        return text;
    }
    tokens
        .iter()
        .map(|token_id| decode(&[*token_id]).unwrap_or_else(|_| format!("<id:{token_id}>")))
        .collect()
}

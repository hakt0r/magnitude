use std::sync::Arc;

use magnitude_duplex::{
    build_system_prefill_plan, resolve_span, unit_prefill_ids, Abstract, Actor, ClosedSpan,
    FsmConfig, InputEvent, LayoutError, OpenAIToolDefinition, PrefillPart, ProtocolConstraint,
    ProtocolViolation, ProtocolVocab, SpanTokens, SpecialTokenKey, Symbol, SystemSegment,
    ToolSerializer, WrapperKind, AUDIO_PLACEHOLDERS_PER_UNIT,
};

use crate::error::{Error, Result};
use crate::vocab::Vocab;

pub struct UnitLayout {
    pub tokens: Vec<u32>,
    pub audio_start: Option<usize>,
}

pub struct SpanTracker {
    mode: Option<WrapperKind>,
    tokens: Vec<u32>,
    closed: Vec<SpanTokens>,
}

impl Default for SpanTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl SpanTracker {
    pub fn new() -> Self {
        Self {
            mode: None,
            tokens: Vec::new(),
            closed: Vec::new(),
        }
    }

    pub fn observe(&mut self, token: u32, vocab: &ProtocolVocab) {
        match vocab.key_of_id(token) {
            Some(SpecialTokenKey::ThinkStart) if self.mode.is_none() => {
                self.mode = Some(WrapperKind::Think);
                self.tokens.clear();
            }
            Some(SpecialTokenKey::ToolCallStart) if self.mode.is_none() => {
                self.mode = Some(WrapperKind::ToolCall);
                self.tokens.clear();
            }
            Some(SpecialTokenKey::ThinkEnd) if self.mode == Some(WrapperKind::Think) => {
                self.close(WrapperKind::Think);
            }
            Some(SpecialTokenKey::ToolCallEnd) if self.mode == Some(WrapperKind::ToolCall) => {
                self.close(WrapperKind::ToolCall);
            }
            _ if self.mode.is_some() && vocab.is_ordinary(token) => self.tokens.push(token),
            _ => {}
        }
    }

    pub fn resolve(
        &mut self,
        definitions: &[OpenAIToolDefinition],
        serializer: ToolSerializer,
        decode: &mut dyn FnMut(&[u32]) -> std::result::Result<String, String>,
    ) -> Vec<ClosedSpan> {
        let spans = std::mem::take(&mut self.closed);
        spans
            .iter()
            .map(|span| resolve_span(span, definitions, serializer, decode))
            .collect()
    }

    fn close(&mut self, kind: WrapperKind) {
        let tokens = std::mem::take(&mut self.tokens);
        self.mode = None;
        self.closed.push(match kind {
            WrapperKind::Think => SpanTokens::Think { tokens },
            WrapperKind::ToolCall => SpanTokens::ToolCall { tokens },
        });
    }
}

pub struct DuplexProtocol {
    constraint: ProtocolConstraint,
    tools: Vec<OpenAIToolDefinition>,
    serializer: ToolSerializer,
    spoken_calls: u32,
}

impl DuplexProtocol {
    pub fn new(
        vocab: ProtocolVocab,
        vocabulary: usize,
        config: FsmConfig,
        tools: Vec<OpenAIToolDefinition>,
        serializer: ToolSerializer,
    ) -> Self {
        Self {
            constraint: ProtocolConstraint::new(vocab, config, vocabulary),
            tools,
            serializer,
            spoken_calls: 0,
        }
    }

    pub fn vocab(&self) -> &ProtocolVocab {
        self.constraint.vocab()
    }

    pub fn tools(&self) -> &[OpenAIToolDefinition] {
        &self.tools
    }

    pub fn serializer(&self) -> ToolSerializer {
        self.serializer
    }

    pub fn next_spoken_call(&mut self) -> u32 {
        let index = self.spoken_calls;
        self.spoken_calls += 1;
        index
    }

    pub fn system_prefill_ids(
        &self,
        vocab: &Vocab,
        text: &str,
        tools: &[OpenAIToolDefinition],
    ) -> Result<Vec<u32>> {
        let segments = if text.is_empty() {
            Vec::new()
        } else {
            vec![SystemSegment::Text(text.to_owned())]
        };
        let plan = build_system_prefill_plan(
            vocab.protocol(),
            &segments,
            tools,
            self.serializer,
            true,
            &mut |text| vocab.encode_ordinary(text),
        )?;
        if plan.audio_segment_count != 0
            || plan
                .parts
                .iter()
                .any(|part| matches!(part, PrefillPart::Audio { .. }))
        {
            return Err(Error::config(
                "system audio segments are not supported in this pass",
            ));
        }
        Ok(plan.audit_token_ids)
    }

    pub fn begin_unit(
        &mut self,
        vocab: &Vocab,
        has_audio: bool,
        events: &[InputEvent],
    ) -> Result<UnitLayout> {
        let fsm = self.constraint.fsm_mut();
        if fsm.phase() == magnitude_duplex::Phase::BeforeSystem {
            fsm.advance(Symbol::Abstract(Abstract::SystemPrefill), None)
                .map_err(Error::from)?;
        }
        fsm.advance(Symbol::Special(SpecialTokenKey::UnitStart), None)
            .map_err(Error::from)?;
        fsm.advance(Symbol::Abstract(Abstract::UnitPrefill), None)
            .map_err(Error::from)?;
        fsm.advance(Symbol::Special(SpecialTokenKey::AiSpokenSlotStart), None)
            .map_err(Error::from)?;
        let input = magnitude_duplex::UnitInput {
            audio_placeholders: has_audio.then_some(AUDIO_PLACEHOLDERS_PER_UNIT),
            events: events.to_vec(),
        };
        let tokens = unit_prefill_ids(vocab.protocol(), &input, &mut |text| {
            vocab.encode_ordinary(text)
        })?;
        let audio_start = if has_audio {
            let placeholder = vocab
                .protocol()
                .token_id(SpecialTokenKey::AudioPlaceholder)?;
            let start = tokens
                .iter()
                .position(|token| *token == placeholder)
                .ok_or_else(|| {
                    Error::from(LayoutError::Encode("audio placeholder missing".into()))
                })?;
            for offset in 0..AUDIO_PLACEHOLDERS_PER_UNIT {
                if tokens.get(start + offset) != Some(&placeholder) {
                    return Err(LayoutError::Encode(
                        "audio placeholders are not contiguous".into(),
                    )
                    .into());
                }
            }
            Some(start)
        } else {
            None
        };
        Ok(UnitLayout {
            tokens,
            audio_start,
        })
    }

    fn advance_symbol(&mut self, symbol: Symbol) -> Result<()> {
        self.constraint
            .fsm_mut()
            .advance(symbol, None)
            .map_err(Error::from)
    }

    pub fn advance_token(&mut self, token: u32) -> Result<()> {
        let symbol = self.vocab().symbol_of(token);
        self.advance_symbol(symbol)
    }

    pub fn advance_framework(&mut self, key: SpecialTokenKey) -> Result<()> {
        self.advance_symbol(Symbol::Special(key))
    }

    pub fn advance_framework_actor(&mut self, key: SpecialTokenKey, actor: Actor) -> Result<()> {
        self.constraint
            .fsm_mut()
            .advance(Symbol::Special(key), Some(actor))
            .map_err(Error::from)
    }

    pub fn allowed_mask(&self) -> Result<Arc<[u32]>> {
        self.constraint.allowed_mask().map_err(Error::protocol)
    }

    pub fn forced_symbol(&self) -> Option<Symbol> {
        let (symbol, _) = self.constraint.forced_symbol()?;
        Some(symbol)
    }

    pub fn step_label(&self) -> String {
        self.constraint.fsm().state_label()
    }

    pub fn turn_open(&self) -> bool {
        self.constraint.fsm().snapshot().turn_open
    }
}

impl From<ProtocolViolation> for Error {
    fn from(violation: ProtocolViolation) -> Self {
        Error::protocol(violation.to_string())
    }
}

//! Incremental token-id -> FSM symbol translation, state-machine sync and spans.
use crate::fsm::{Abstract, ProtocolFsm, ProtocolViolation, Symbol, WrapperKind};
use crate::tokens::{ProtocolVocab, SpecialTokenKey, TokenError};
use crate::tools::{OpenAIToolDefinition, ToolSerializer};
use crate::transcript::{resolve_span, ClosedSpan, SpanTokens};

pub struct IncrementalSymbolizer {
    vocab: ProtocolVocab,
    fsm: ProtocolFsm,
    pos: usize,
    unit_start: u32,
    spoken_start: u32,
    system_done: bool,
    in_unit_prefill: bool,
    span_mode: Option<WrapperKind>,
    span_tokens: Vec<u32>,
    closed_spans: Vec<SpanTokens>,
}

impl IncrementalSymbolizer {
    pub fn new(vocab: ProtocolVocab, fsm: ProtocolFsm) -> Result<Self, TokenError> {
        let unit_start = vocab.token_id(SpecialTokenKey::UnitStart)?;
        let spoken_start = vocab.token_id(SpecialTokenKey::AiSpokenSlotStart)?;
        Ok(Self {
            vocab,
            fsm,
            pos: 0,
            unit_start,
            spoken_start,
            system_done: false,
            in_unit_prefill: false,
            span_mode: None,
            span_tokens: Vec::new(),
            closed_spans: Vec::new(),
        })
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn vocab(&self) -> &ProtocolVocab {
        &self.vocab
    }

    pub fn fsm(&self) -> &ProtocolFsm {
        &self.fsm
    }

    pub fn fsm_mut(&mut self) -> &mut ProtocolFsm {
        &mut self.fsm
    }

    pub fn into_fsm(self) -> ProtocolFsm {
        self.fsm
    }

    pub fn closed_spans(&self) -> &[SpanTokens] {
        &self.closed_spans
    }

    pub fn take_closed_spans(&mut self) -> Vec<SpanTokens> {
        std::mem::take(&mut self.closed_spans)
    }

    pub fn open_span(&self) -> Option<(WrapperKind, &[u32])> {
        self.span_mode
            .map(|kind| (kind, self.span_tokens.as_slice()))
    }

    pub fn flush_open_span(&mut self) -> Option<SpanTokens> {
        let kind = self.span_mode.take()?;
        let tokens = std::mem::take(&mut self.span_tokens);
        Some(match kind {
            WrapperKind::Think => SpanTokens::Think { tokens },
            WrapperKind::ToolCall => SpanTokens::ToolCall { tokens },
        })
    }

    pub fn resolve_spans(
        &self,
        definitions: &[OpenAIToolDefinition],
        serializer: ToolSerializer,
        decode: &mut dyn FnMut(&[u32]) -> Result<String, String>,
    ) -> Vec<ClosedSpan> {
        self.closed_spans
            .iter()
            .map(|span| resolve_span(span, definitions, serializer, decode))
            .collect()
    }

    pub fn sync(&mut self, output_ids: &[u32]) -> Result<(), ProtocolViolation> {
        let n = output_ids.len();
        while self.pos < n {
            let token = output_ids[self.pos];
            if !self.system_done {
                if token != self.unit_start {
                    self.pos += 1;
                    continue;
                }
                self.fsm
                    .advance(Symbol::Abstract(Abstract::SystemPrefill), None)?;
                self.system_done = true;
            }
            if self.in_unit_prefill {
                if token != self.spoken_start {
                    self.pos += 1;
                    continue;
                }
                self.fsm
                    .advance(Symbol::Abstract(Abstract::UnitPrefill), None)?;
                self.in_unit_prefill = false;
            }
            let symbol = self.vocab.symbol_of(token);
            self.fsm.advance(symbol, None)?;
            self.observe(token);
            self.pos += 1;
            if token == self.unit_start {
                self.in_unit_prefill = true;
            }
        }
        Ok(())
    }

    fn observe(&mut self, token: u32) {
        match self.vocab.key_of_id(token) {
            Some(SpecialTokenKey::ThinkStart) if self.span_mode.is_none() => {
                self.span_mode = Some(WrapperKind::Think);
                self.span_tokens.clear();
            }
            Some(SpecialTokenKey::ToolCallStart) if self.span_mode.is_none() => {
                self.span_mode = Some(WrapperKind::ToolCall);
                self.span_tokens.clear();
            }
            Some(SpecialTokenKey::ThinkEnd) if self.span_mode == Some(WrapperKind::Think) => {
                self.close_span(WrapperKind::Think);
            }
            Some(SpecialTokenKey::ToolCallEnd) if self.span_mode == Some(WrapperKind::ToolCall) => {
                self.close_span(WrapperKind::ToolCall);
            }
            _ if self.span_mode.is_some() && self.vocab.is_ordinary(token) => {
                self.span_tokens.push(token);
            }
            _ => {}
        }
    }

    fn close_span(&mut self, kind: WrapperKind) {
        let tokens = std::mem::take(&mut self.span_tokens);
        self.span_mode = None;
        self.closed_spans.push(match kind {
            WrapperKind::Think => SpanTokens::Think { tokens },
            WrapperKind::ToolCall => SpanTokens::ToolCall { tokens },
        });
    }
}

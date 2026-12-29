//! Port of `fc_protocol.ProtocolFsm`: phases, frames, spoken and non-spoken slots.
use crate::tokens::SpecialTokenKey;
use std::collections::BTreeSet;
use std::fmt;

pub const SPOKEN_BUDGET_FC: usize = 24;
pub const SPOKEN_BUDGET_NO_FC: usize = 20;
pub const NON_SPOKEN_BUDGET_LISTEN: usize = 45;
pub const NON_SPOKEN_BUDGET_SPEAK: usize = 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Abstract {
    Ordinary,
    SystemPrefill,
    UnitPrefill,
    SessionEnd,
}

impl Abstract {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ordinary => "ORDINARY",
            Self::SystemPrefill => "SYSTEM_PREFILL",
            Self::UnitPrefill => "UNIT_PREFILL",
            Self::SessionEnd => "SESSION_END",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Symbol {
    Special(SpecialTokenKey),
    Abstract(Abstract),
    Unknown(u32),
}

impl Symbol {
    pub fn name(self) -> String {
        match self {
            Self::Special(key) => key.as_str().to_owned(),
            Self::Abstract(value) => value.as_str().to_owned(),
            Self::Unknown(id) => format!("UNKNOWN_CONTROL({id})"),
        }
    }
}

impl From<SpecialTokenKey> for Symbol {
    fn from(value: SpecialTokenKey) -> Self {
        Self::Special(value)
    }
}

impl From<Abstract> for Symbol {
    fn from(value: Abstract) -> Self {
        Self::Abstract(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Actor {
    Model,
    Framework,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Track {
    Frame,
    Spoken,
    NonSpoken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    BeforeSystem,
    BetweenUnits,
    UnitOpen,
    Prefilled,
    Spoken,
    SpokenDone,
    SpokenClosed,
    NonSpoken,
    NonSpokenDone,
    NonSpokenClosed,
    Ended,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpokenStep {
    First,
    SpeakNoText,
    SpeakText,
    AfterTurnEos,
    AfterPad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum WrapperKind {
    Think,
    ToolCall,
}

impl WrapperKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Think => "think",
            Self::ToolCall => "tool_call",
        }
    }

    pub const fn closer(self) -> SpecialTokenKey {
        match self {
            Self::Think => SpecialTokenKey::ThinkEnd,
            Self::ToolCall => SpecialTokenKey::ToolCallEnd,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TtsPadProtocol {
    Revised,
    Legacy,
}

impl TtsPadProtocol {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Revised => "revised",
            Self::Legacy => "legacy",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsmConfig {
    pub allow_multi_wrapper_per_slot: bool,
    pub tts_pad_protocol: TtsPadProtocol,
}

impl Default for FsmConfig {
    fn default() -> Self {
        Self {
            allow_multi_wrapper_per_slot: true,
            tts_pad_protocol: TtsPadProtocol::Revised,
        }
    }
}

/// Runtime non-spoken close reasons. `Hold` and `Abort` exist as protocol
/// tokens and runtime close reasons, but the reference FSM never offers them
/// as options; injecting one with `close_reason` bypasses the symbolizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonSpokenCloseReason {
    Eos,
    NoAction,
    BudgetReached,
    Hold,
    Abort,
}

impl NonSpokenCloseReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::NoAction => "no_action",
            Self::BudgetReached => "budget_reached",
            Self::Hold => "hold",
            Self::Abort => "abort",
        }
    }

    pub fn parse(label: &str) -> Option<Self> {
        match label {
            "eos" => Some(Self::Eos),
            "no_action" => Some(Self::NoAction),
            "budget_reached" => Some(Self::BudgetReached),
            "hold" => Some(Self::Hold),
            "abort" => Some(Self::Abort),
            _ => None,
        }
    }

    pub const fn token_key(self) -> SpecialTokenKey {
        match self {
            Self::Eos => SpecialTokenKey::NonSpokenEos,
            Self::NoAction => SpecialTokenKey::NoAction,
            Self::BudgetReached => SpecialTokenKey::NonSpokenBudgetReached,
            Self::Hold => SpecialTokenKey::NonSpokenHold,
            Self::Abort => SpecialTokenKey::NonSpokenAbort,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOptions {
    pub track: Track,
    pub model: BTreeSet<Symbol>,
    pub framework: BTreeSet<Symbol>,
}

impl StepOptions {
    pub fn all(&self) -> BTreeSet<Symbol> {
        self.model.union(&self.framework).copied().collect()
    }

    pub fn contains(&self, symbol: Symbol, actor: Option<Actor>) -> bool {
        match actor {
            None => self.model.contains(&symbol) || self.framework.contains(&symbol),
            Some(Actor::Model) => self.model.contains(&symbol),
            Some(Actor::Framework) => self.framework.contains(&symbol),
        }
    }

    pub fn forced(&self) -> Option<(Symbol, Actor)> {
        if self.model.len() + self.framework.len() != 1 {
            return None;
        }
        if let Some(symbol) = self.model.iter().next() {
            return (*symbol != Symbol::Abstract(Abstract::Ordinary))
                .then_some((*symbol, Actor::Model));
        }
        self.framework
            .iter()
            .next()
            .map(|symbol| (*symbol, Actor::Framework))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViolationCode {
    SessionEndNotAllowed,
    FrameworkTokenByModel,
    ModelTokenByFramework,
    SpecialWithoutSemanticKey,
    ListenDuringOpenTurn,
    TtsPadWithoutOpenTurn,
    TtsPadWithoutSpeak,
    TtsPadAtTurnStart,
    OrdinaryBeforeOpener,
    StreamOpenedBeforeClose,
    AggregateKindChanged,
    EndWithoutStream,
    NotAllowed,
}

impl ViolationCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionEndNotAllowed => "session_end_not_allowed",
            Self::FrameworkTokenByModel => "framework_token_by_model",
            Self::ModelTokenByFramework => "model_token_by_framework",
            Self::SpecialWithoutSemanticKey => "special_without_semantic_key",
            Self::ListenDuringOpenTurn => "listen_during_open_turn",
            Self::TtsPadWithoutOpenTurn => "tts_pad_without_open_turn",
            Self::TtsPadWithoutSpeak => "tts_pad_without_speak",
            Self::TtsPadAtTurnStart => "tts_pad_at_turn_start",
            Self::OrdinaryBeforeOpener => "ordinary_before_opener",
            Self::StreamOpenedBeforeClose => "stream_opened_before_close",
            Self::AggregateKindChanged => "aggregate_kind_changed",
            Self::EndWithoutStream => "end_without_stream",
            Self::NotAllowed => "not_allowed",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolViolation {
    pub code: ViolationCode,
    pub symbol: Symbol,
    pub options: StepOptions,
    pub state: FsmSnapshot,
    pub message: String,
}

impl fmt::Display for ProtocolViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ProtocolViolation {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotLocal {
    pub first: bool,
    pub cur: Option<WrapperKind>,
    pub closed: usize,
    pub n_decode: usize,
}

impl Default for SlotLocal {
    fn default() -> Self {
        Self {
            first: true,
            cur: None,
            closed: 0,
            n_decode: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsmState {
    pub(crate) phase: Phase,
    pub(crate) unit_index: i64,
    pub(crate) turn_open: bool,
    pub(crate) wrapper: Option<WrapperKind>,
    pub(crate) wrapper_payload: usize,
    pub(crate) eos_owed: bool,
    pub(crate) spoken: SpokenStep,
    pub(crate) turn_open_at_slot_start: bool,
    pub(crate) ns: SlotLocal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsmSnapshot {
    pub phase: Phase,
    pub unit_index: i64,
    pub turn_open: bool,
    pub wrapper: Option<WrapperKind>,
    pub wrapper_payload: usize,
    pub eos_owed: bool,
    pub tts_pad_protocol: TtsPadProtocol,
    pub turn_open_at_slot_start: bool,
    pub spoken_step: SpokenStep,
    pub slot: SlotLocal,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct ProtocolFsm {
    pub(crate) config: FsmConfig,
    pub(crate) state: FsmState,
}
pub(crate) fn frame_next(phase: Phase) -> Option<Symbol> {
    Some(match phase {
        Phase::BeforeSystem => Symbol::Abstract(Abstract::SystemPrefill),
        Phase::BetweenUnits => Symbol::Special(SpecialTokenKey::UnitStart),
        Phase::UnitOpen => Symbol::Abstract(Abstract::UnitPrefill),
        Phase::Prefilled => Symbol::Special(SpecialTokenKey::AiSpokenSlotStart),
        Phase::SpokenDone => Symbol::Special(SpecialTokenKey::AiSpokenSlotEnd),
        Phase::SpokenClosed => Symbol::Special(SpecialTokenKey::AiNonSpokenSlotStart),
        Phase::NonSpokenDone => Symbol::Special(SpecialTokenKey::AiNonSpokenSlotEnd),
        Phase::NonSpokenClosed => Symbol::Special(SpecialTokenKey::UnitEnd),
        _ => return None,
    })
}

pub(crate) fn opener_kind(symbol: Symbol) -> Option<WrapperKind> {
    match symbol {
        Symbol::Special(SpecialTokenKey::ThinkStart) => Some(WrapperKind::Think),
        Symbol::Special(SpecialTokenKey::ToolCallStart) => Some(WrapperKind::ToolCall),
        _ => None,
    }
}

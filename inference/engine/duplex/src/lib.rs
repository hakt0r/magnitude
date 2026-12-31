//! Reusable MiniCPM-o 5.5 full-duplex (FC) protocol layer.
//!
//! Ownership boundaries: this crate owns the protocol special-token table,
//! `ProtocolFsm` (phases, spoken/non-spoken slots, wrapper spans, budgets,
//! `tts_pad` legacy/revised rules), `ProtocolConstraint` over the generation
//! `Constraint` API, the first-step listen/speak decision rules, the MiniCPM4
//! XML tool wire format (plus OpenAI JSON), and input-event token builders.
//!
//! It does not own tokenization (callers supply the ordinary-token predicate
//! and text encoder), model execution, audio/TTS pipelines, HTTP transport, or
//! the unit session loop.
mod constraint;
mod decision;
mod events;
mod fsm;
mod fsm_types;
mod fsm_violation;
mod json_fmt;
mod labels;
mod layout;
mod schema;
mod schema_cast;
mod symbolizer;
mod token_ids;
mod tokens;
mod tools;
mod tools_model;
mod tools_wire;
mod transcript;
mod xml;

pub use constraint::ProtocolConstraint;
pub use decision::{
    decide_first_step, DecisionError, FirstStepOutcome, ListenSpeakConfig, LsDecision,
    LsDecisionMode,
};
pub use events::{
    event_ids, normalize_tool_response_content, render_token_stream, EventError, InputEvent,
};
pub use fsm::{
    Abstract, Actor, FsmConfig, FsmSnapshot, FsmState, NonSpokenCloseReason, Phase, ProtocolFsm,
    ProtocolViolation, SlotLocal, SpokenStep, StepOptions, Symbol, Track, TtsPadProtocol,
    ViolationCode, WrapperKind, NON_SPOKEN_BUDGET_LISTEN, NON_SPOKEN_BUDGET_SPEAK,
    SPOKEN_BUDGET_FC, SPOKEN_BUDGET_NO_FC,
};
pub use json_fmt::py_json_dumps;
pub use layout::{
    build_system_prefill_plan, unit_prefill_ids, LayoutError, PrefillPart, SystemPrefillPlan,
    SystemSegment, UnitInput, AUDIO_PLACEHOLDERS_PER_UNIT, AUDIO_SAMPLE_RATE, UNIT_CHUNK_MS,
};
pub use schema_cast::cast_by_schema;
pub use symbolizer::IncrementalSymbolizer;
pub use token_ids::ProtocolTokenIds;
pub use tokens::{
    control_display_by_id, special_token_entry, OrdinaryPredicate, ProtocolVocab,
    ResolvedSpecialToken, SpecialTokenKey, SpecialTokenRegistry, TokenError,
    CONTROL_DISPLAY_RENAMES,
};
pub use tools::{
    discover_tool_name, safe_deserialize_tool_call, OpenAIFunctionCall, OpenAIFunctionDefinition,
    OpenAIToolCall, OpenAIToolDefinition, SafeToolCall, ToolError, ToolSerializer, ToolSystemBlock,
    GUIDELINES_MINI_CPM4_XML, GUIDELINES_OPENAI_JSON, PREAMBLE,
};
pub use transcript::{
    decode_output_ids, resolve_span, ClosedSpan, DecodedOutput, SpanTokens, UnitOutput,
};
pub use xml::{encode_string_body, has_xml_illegal_char, parse_xml, quote_attr, XmlElement};

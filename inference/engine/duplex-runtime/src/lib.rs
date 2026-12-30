//! Integrated duplex runtime for MiniCPM-o 5.5 on the Magnitude executor.
//!
//! The runtime drives a persistent sequence directly on an `ExecutorDomain`
//! (no worker or scheduler round trip), combines the `magnitude-duplex`
//! protocol FSM with host-side protocol decisions, and exposes per-unit
//! processing of events through the protocol/text/tool loop. Spoken hidden
//! rows are captured for the engine audio-components integration.

mod audio;
mod config;
mod direct;
mod error;
mod features;
mod memory;
mod protocol;
mod session;
mod unit;
mod vocab;

pub use config::DuplexRuntimeConfig;
pub use direct::{DirectDomain, StepOutcome};
pub use error::{Error, Result};
pub use features::decode_row;
pub use protocol::{DuplexProtocol, SpanTracker, UnitLayout};
pub use session::DuplexRuntime;
pub use unit::{SpokenEntry, UnitResult, UnitTimings};
pub use vocab::Vocab;

pub use magnitude_duplex::{
    FsmConfig, InputEvent, ListenSpeakConfig, LsDecisionMode, OpenAIToolDefinition, SafeToolCall,
    ToolSerializer,
};

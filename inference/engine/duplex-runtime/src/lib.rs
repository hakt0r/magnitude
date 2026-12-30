//! Integrated duplex runtime for MiniCPM-o 5.5 on the Magnitude executor.
//!
//! The runtime drives a persistent sequence directly on an `ExecutorDomain`
//! (no worker or scheduler round trip), combines the `magnitude-duplex`
//! protocol FSM with the CPU audio encoder, TTS and token2wav crates, and
//! exposes per-unit audio-in -> protocol -> text/tools (+ optional audio-out)
//! processing.

mod audio_out;
mod config;
mod direct;
mod error;
mod features;
mod memory;
mod protocol;
mod session;
mod unit;
mod vocab;
mod wav;

pub use config::DuplexRuntimeConfig;
pub use direct::{DirectDomain, StepOutcome};
pub use error::{Error, Result};
pub use features::decode_row;
pub use protocol::{DuplexProtocol, SpanTracker, UnitLayout};
pub use session::DuplexRuntime;
pub use unit::{UnitResult, UnitTimings};
pub use vocab::Vocab;
pub use wav::write_wav_pcm16;

pub use magnitude_duplex::{
    FsmConfig, InputEvent, ListenSpeakConfig, LsDecisionMode, OpenAIToolDefinition, SafeToolCall,
    ToolSerializer,
};

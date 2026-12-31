//! First-step listen/speak decision rules (`cap_fc_duplex.streaming_spoken_generate`).
use crate::fsm::{Abstract, Symbol, TtsPadProtocol};
use crate::tokens::{ProtocolVocab, SpecialTokenKey, TokenError};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsDecisionMode {
    Legacy,
    Binary,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ListenSpeakConfig {
    pub mode: LsDecisionMode,
    pub speak_threshold: f32,
    pub log_prob: bool,
    pub listen_prob_scale: f32,
    pub listen_top_k: Option<u32>,
    pub force_listen_count: u32,
}

impl Default for ListenSpeakConfig {
    fn default() -> Self {
        Self {
            mode: LsDecisionMode::Binary,
            speak_threshold: 0.3,
            log_prob: true,
            listen_prob_scale: 1.0,
            listen_top_k: None,
            force_listen_count: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsDecision {
    ForcedListen,
    BinaryLockedSpeak,
    BinaryTtsPad,
    BinarySpeak,
    BinaryListen,
    ForcedSpeak,
    ForcedOther,
    SampledListen,
    SampledSpeak,
    SampledTtsPad,
    SampledOther,
}

impl LsDecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ForcedListen => "forced_listen",
            Self::BinaryLockedSpeak => "binary_locked_speak",
            Self::BinaryTtsPad => "binary_tts_pad",
            Self::BinarySpeak => "binary_speak",
            Self::BinaryListen => "binary_listen",
            Self::ForcedSpeak => "forced_speak",
            Self::ForcedOther => "forced_other",
            Self::SampledListen => "sampled_listen",
            Self::SampledSpeak => "sampled_speak",
            Self::SampledTtsPad => "sampled_tts_pad",
            Self::SampledOther => "sampled_other",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionError {
    InvalidConfig(&'static str),
    MissingToken(SpecialTokenKey),
    LogitIndex(SpecialTokenKey),
    InvalidForced(Symbol),
    Sample(String),
}

impl fmt::Display for DecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid listen/speak config: {message}"),
            Self::MissingToken(key) => write!(f, "missing special token: {}", key.as_str()),
            Self::LogitIndex(key) => {
                write!(f, "logits have no entry for {}", key.as_str())
            }
            Self::InvalidForced(symbol) => {
                write!(f, "forced symbol is not a token: {}", symbol.name())
            }
            Self::Sample(message) => write!(f, "sampling failed: {message}"),
        }
    }
}

impl std::error::Error for DecisionError {}

impl From<TokenError> for DecisionError {
    fn from(error: TokenError) -> Self {
        match error {
            TokenError::MissingKey(key) => Self::MissingToken(key),
            _ => Self::MissingToken(SpecialTokenKey::Listen),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FirstStepOutcome {
    pub token_id: u32,
    pub symbol: Symbol,
    pub decision: LsDecision,
    pub p_speak: Option<f32>,
}

pub fn decide_first_step(
    config: &ListenSpeakConfig,
    vocab: &ProtocolVocab,
    call_index: u32,
    turn_open_at_start: bool,
    tts_pad_protocol: TtsPadProtocol,
    logits: &[f32],
    constrained_forced: Option<Symbol>,
    sample: &mut dyn FnMut(&[f32]) -> Result<u32, String>,
) -> Result<FirstStepOutcome, DecisionError> {
    validate_config(config)?;
    let listen_id = vocab.token_id(SpecialTokenKey::Listen)?;
    let speak_id = vocab.token_id(SpecialTokenKey::Speak)?;
    let tts_pad_id = vocab.token_id(SpecialTokenKey::TtsPad)?;
    let logit_listen = logit(logits, listen_id, SpecialTokenKey::Listen)?;
    let logit_speak = logit(logits, speak_id, SpecialTokenKey::Speak)?;
    let want_prob = config.log_prob || config.mode == LsDecisionMode::Binary;
    let p_speak = want_prob.then(|| pair_speak_probability(logit_listen, logit_speak));
    let outcome = |token_id: u32, decision: LsDecision| FirstStepOutcome {
        token_id,
        symbol: vocab.symbol_of(token_id),
        decision,
        p_speak,
    };
    let force_listen = call_index < config.force_listen_count && !turn_open_at_start;
    if force_listen {
        return Ok(outcome(listen_id, LsDecision::ForcedListen));
    }
    match config.mode {
        LsDecisionMode::Binary => {
            if turn_open_at_start {
                if tts_pad_protocol == TtsPadProtocol::Legacy {
                    let logit_pad = logit(logits, tts_pad_id, SpecialTokenKey::TtsPad)?;
                    if logit_speak >= logit_pad {
                        return Ok(outcome(speak_id, LsDecision::BinaryLockedSpeak));
                    }
                    return Ok(outcome(tts_pad_id, LsDecision::BinaryTtsPad));
                }
                return Ok(outcome(speak_id, LsDecision::BinaryLockedSpeak));
            }
            let probability =
                p_speak.unwrap_or_else(|| pair_speak_probability(logit_listen, logit_speak));
            if probability > config.speak_threshold {
                return Ok(outcome(speak_id, LsDecision::BinarySpeak));
            }
            Ok(outcome(listen_id, LsDecision::BinaryListen))
        }
        LsDecisionMode::Legacy => {
            if let Some(forced) = constrained_forced {
                let token_id = symbol_token_id(vocab, forced)?;
                let decision = if token_id == speak_id {
                    LsDecision::ForcedSpeak
                } else {
                    LsDecision::ForcedOther
                };
                return Ok(outcome(token_id, decision));
            }
            let mut step_logits = logits.to_vec();
            if config.listen_prob_scale != 1.0 && !turn_open_at_start {
                step_logits[listen_id as usize] += config.listen_prob_scale.ln();
            }
            let listen_by_top_k = config.listen_top_k.is_some_and(|top_k| {
                !turn_open_at_start
                    && step_logits
                        .iter()
                        .filter(|value| **value > step_logits[listen_id as usize])
                        .count()
                        < top_k as usize
            });
            let token_id = if listen_by_top_k {
                listen_id
            } else {
                sample(&step_logits).map_err(DecisionError::Sample)?
            };
            let decision = if token_id == listen_id {
                LsDecision::SampledListen
            } else if token_id == speak_id {
                LsDecision::SampledSpeak
            } else if token_id == tts_pad_id {
                LsDecision::SampledTtsPad
            } else {
                LsDecision::SampledOther
            };
            Ok(outcome(token_id, decision))
        }
    }
}

fn validate_config(config: &ListenSpeakConfig) -> Result<(), DecisionError> {
    if config.speak_threshold <= 0.0
        || config.speak_threshold >= 1.0
        || !config.speak_threshold.is_finite()
    {
        return Err(DecisionError::InvalidConfig(
            "speak_threshold must be within (0, 1)",
        ));
    }
    if config.listen_prob_scale <= 0.0 || !config.listen_prob_scale.is_finite() {
        return Err(DecisionError::InvalidConfig(
            "listen_prob_scale must be > 0",
        ));
    }
    if config.listen_top_k == Some(0) {
        return Err(DecisionError::InvalidConfig("listen_top_k must be >= 1"));
    }
    Ok(())
}

fn logit(logits: &[f32], token_id: u32, key: SpecialTokenKey) -> Result<f32, DecisionError> {
    logits
        .get(token_id as usize)
        .copied()
        .ok_or(DecisionError::LogitIndex(key))
}

fn pair_speak_probability(logit_listen: f32, logit_speak: f32) -> f32 {
    let max = logit_listen.max(logit_speak);
    let listen = (logit_listen - max).exp();
    let speak = (logit_speak - max).exp();
    speak / (listen + speak)
}

fn symbol_token_id(vocab: &ProtocolVocab, symbol: Symbol) -> Result<u32, DecisionError> {
    match symbol {
        Symbol::Special(key) => vocab.token_id(key).map_err(DecisionError::from),
        Symbol::Abstract(Abstract::Ordinary) => Err(DecisionError::InvalidForced(symbol)),
        Symbol::Abstract(_) => Err(DecisionError::InvalidForced(symbol)),
        Symbol::Unknown(token_id) => Ok(token_id),
    }
}

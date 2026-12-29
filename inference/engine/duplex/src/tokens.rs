//! Protocol special-token keys, display-name resolution and the vocabulary view.
use crate::fsm::{Abstract, Symbol};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// Raw tokenizer strings that the duplex protocol displays under another name.
pub const CONTROL_DISPLAY_RENAMES: [(u32, &str); 4] = [
    (248077, "<|image_placeholder|>"),
    (248096, "<|audio_placeholder|>"),
    (248114, "<|spoken_slot_eos|>"),
    (248143, "<|spoken_turn_eos|>"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpecialTokenKey {
    ImStart,
    ImEnd,
    AudioStart,
    AudioEnd,
    UnitStart,
    UnitEnd,
    UserVideoSlotStart,
    UserVideoSlotEnd,
    ImageStart,
    ImagePlaceholder,
    ImageEnd,
    SliceStart,
    SliceEnd,
    UserAudioSlotStart,
    AudioPlaceholder,
    UserAudioSlotEnd,
    InputEventSlotStart,
    InputEventSlotEnd,
    ToolResponseStart,
    ToolResponseEnd,
    ToolResponseEventStart,
    ToolResponseEventEnd,
    StandaloneEventStart,
    StandaloneEventEnd,
    ToolCallIdStart,
    ToolCallIdEnd,
    ToolStarted,
    EventBudgetReached,
    ToolResponseStreaming,
    AiSpokenSlotStart,
    AiSpokenSlotEnd,
    Listen,
    Speak,
    SpokenSlotEos,
    SpokenTurnEos,
    TtsPad,
    AiNonSpokenSlotStart,
    AiNonSpokenSlotEnd,
    NoAction,
    ThinkStart,
    ThinkEnd,
    ToolCallStart,
    ToolCallEnd,
    NonSpokenEos,
    NonSpokenBudgetReached,
    NonSpokenHold,
    NonSpokenAbort,
}

impl SpecialTokenKey {
    pub const ALL: [Self; 47] = [
        Self::ImStart,
        Self::ImEnd,
        Self::AudioStart,
        Self::AudioEnd,
        Self::UnitStart,
        Self::UnitEnd,
        Self::UserVideoSlotStart,
        Self::UserVideoSlotEnd,
        Self::ImageStart,
        Self::ImagePlaceholder,
        Self::ImageEnd,
        Self::SliceStart,
        Self::SliceEnd,
        Self::UserAudioSlotStart,
        Self::AudioPlaceholder,
        Self::UserAudioSlotEnd,
        Self::InputEventSlotStart,
        Self::InputEventSlotEnd,
        Self::ToolResponseStart,
        Self::ToolResponseEnd,
        Self::ToolResponseEventStart,
        Self::ToolResponseEventEnd,
        Self::StandaloneEventStart,
        Self::StandaloneEventEnd,
        Self::ToolCallIdStart,
        Self::ToolCallIdEnd,
        Self::ToolStarted,
        Self::EventBudgetReached,
        Self::ToolResponseStreaming,
        Self::AiSpokenSlotStart,
        Self::AiSpokenSlotEnd,
        Self::Listen,
        Self::Speak,
        Self::SpokenSlotEos,
        Self::SpokenTurnEos,
        Self::TtsPad,
        Self::AiNonSpokenSlotStart,
        Self::AiNonSpokenSlotEnd,
        Self::NoAction,
        Self::ThinkStart,
        Self::ThinkEnd,
        Self::ToolCallStart,
        Self::ToolCallEnd,
        Self::NonSpokenEos,
        Self::NonSpokenBudgetReached,
        Self::NonSpokenHold,
        Self::NonSpokenAbort,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ImStart => "im_start",
            Self::ImEnd => "im_end",
            Self::AudioStart => "audio_start",
            Self::AudioEnd => "audio_end",
            Self::UnitStart => "unit_start",
            Self::UnitEnd => "unit_end",
            Self::UserVideoSlotStart => "user_video_slot_start",
            Self::UserVideoSlotEnd => "user_video_slot_end",
            Self::ImageStart => "image_start",
            Self::ImagePlaceholder => "image_placeholder",
            Self::ImageEnd => "image_end",
            Self::SliceStart => "slice_start",
            Self::SliceEnd => "slice_end",
            Self::UserAudioSlotStart => "user_audio_slot_start",
            Self::AudioPlaceholder => "audio_placeholder",
            Self::UserAudioSlotEnd => "user_audio_slot_end",
            Self::InputEventSlotStart => "input_event_slot_start",
            Self::InputEventSlotEnd => "input_event_slot_end",
            Self::ToolResponseStart => "tool_response_start",
            Self::ToolResponseEnd => "tool_response_end",
            Self::ToolResponseEventStart => "tool_response_event_start",
            Self::ToolResponseEventEnd => "tool_response_event_end",
            Self::StandaloneEventStart => "standalone_event_start",
            Self::StandaloneEventEnd => "standalone_event_end",
            Self::ToolCallIdStart => "tool_call_id_start",
            Self::ToolCallIdEnd => "tool_call_id_end",
            Self::ToolStarted => "tool_started",
            Self::EventBudgetReached => "event_budget_reached",
            Self::ToolResponseStreaming => "tool_response_streaming",
            Self::AiSpokenSlotStart => "ai_spoken_slot_start",
            Self::AiSpokenSlotEnd => "ai_spoken_slot_end",
            Self::Listen => "listen",
            Self::Speak => "speak",
            Self::SpokenSlotEos => "spoken_slot_eos",
            Self::SpokenTurnEos => "spoken_turn_eos",
            Self::TtsPad => "tts_pad",
            Self::AiNonSpokenSlotStart => "ai_non_spoken_slot_start",
            Self::AiNonSpokenSlotEnd => "ai_non_spoken_slot_end",
            Self::NoAction => "no_action",
            Self::ThinkStart => "think_start",
            Self::ThinkEnd => "think_end",
            Self::ToolCallStart => "tool_call_start",
            Self::ToolCallEnd => "tool_call_end",
            Self::NonSpokenEos => "non_spoken_eos",
            Self::NonSpokenBudgetReached => "non_spoken_budget_reached",
            Self::NonSpokenHold => "non_spoken_hold",
            Self::NonSpokenAbort => "non_spoken_abort",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenError {
    MissingSpecialTokens(Vec<&'static str>),
    MissingKey(SpecialTokenKey),
    DuplicateTokenId(u32),
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSpecialTokens(keys) => write!(
                f,
                "tokenizer is missing required duplex special tokens: {}",
                keys.join(", ")
            ),
            Self::MissingKey(key) => write!(
                f,
                "special token registry does not contain key: {}",
                key.as_str()
            ),
            Self::DuplicateTokenId(id) => write!(f, "duplicate special token id: {id}"),
        }
    }
}

impl std::error::Error for TokenError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSpecialToken {
    pub key: SpecialTokenKey,
    pub token_id: u32,
    pub display_name: String,
}

/// Build the control-token display table: added-vocab names by id, then the
/// four protocol renames.
pub fn control_display_by_id(added_vocab: &BTreeMap<String, u32>) -> BTreeMap<u32, String> {
    let mut display_by_id = BTreeMap::new();
    for (name, token_id) in added_vocab {
        display_by_id.insert(*token_id, name.clone());
    }
    for (token_id, display) in CONTROL_DISPLAY_RENAMES {
        display_by_id.insert(token_id, display.to_owned());
    }
    display_by_id
}

/// Resolve one semantic key to `(token_id, display_name)` by the naming rules.
pub fn special_token_entry(
    key: &str,
    display_by_id: &BTreeMap<u32, String>,
    id_by_display: &BTreeMap<String, u32>,
) -> Option<(u32, String)> {
    let candidates: Vec<String> = if let Some(stem) = key.strip_suffix("_start") {
        vec![
            format!("<|{stem}|>"),
            format!("<{stem}>"),
            format!("<|{key}|>"),
        ]
    } else if let Some(stem) = key.strip_suffix("_end") {
        vec![
            format!("</{stem}>"),
            format!("<|{stem}|>"),
            format!("<|{key}|>"),
        ]
    } else {
        vec![format!("<|{key}|>"), format!("<{key}>")]
    };
    for display in candidates {
        if let Some(&token_id) = id_by_display.get(&display) {
            if display_by_id.get(&token_id) == Some(&display) {
                return Some((token_id, display));
            }
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct SpecialTokenRegistry {
    tokens: BTreeMap<SpecialTokenKey, ResolvedSpecialToken>,
    id_to_key: BTreeMap<u32, SpecialTokenKey>,
    display_by_id: BTreeMap<u32, String>,
}

impl SpecialTokenRegistry {
    pub fn from_added_vocab(added_vocab: &BTreeMap<String, u32>) -> Result<Self, TokenError> {
        let display_by_id = control_display_by_id(added_vocab);
        Self::from_display_by_id(&display_by_id)
    }

    pub fn from_display_by_id(display_by_id: &BTreeMap<u32, String>) -> Result<Self, TokenError> {
        let id_by_display: BTreeMap<String, u32> = display_by_id
            .iter()
            .map(|(token_id, display)| (display.clone(), *token_id))
            .collect();
        let mut resolved = Vec::with_capacity(SpecialTokenKey::ALL.len());
        let mut missing = Vec::new();
        for key in SpecialTokenKey::ALL {
            match special_token_entry(key.as_str(), display_by_id, &id_by_display) {
                Some((token_id, display_name)) => resolved.push(ResolvedSpecialToken {
                    key,
                    token_id,
                    display_name,
                }),
                None => missing.push(key.as_str()),
            }
        }
        if !missing.is_empty() {
            return Err(TokenError::MissingSpecialTokens(missing));
        }
        Self::from_resolved(resolved)
    }

    pub fn from_resolved(
        tokens: impl IntoIterator<Item = ResolvedSpecialToken>,
    ) -> Result<Self, TokenError> {
        let mut by_key = BTreeMap::new();
        let mut id_to_key = BTreeMap::new();
        let mut display_by_id = BTreeMap::new();
        for token in tokens {
            if id_to_key.insert(token.token_id, token.key).is_some() {
                return Err(TokenError::DuplicateTokenId(token.token_id));
            }
            display_by_id.insert(token.token_id, token.display_name.clone());
            by_key.insert(token.key, token);
        }
        let missing: Vec<&'static str> = SpecialTokenKey::ALL
            .into_iter()
            .filter(|key| !by_key.contains_key(key))
            .map(SpecialTokenKey::as_str)
            .collect();
        if !missing.is_empty() {
            return Err(TokenError::MissingSpecialTokens(missing));
        }
        Ok(Self {
            tokens: by_key,
            id_to_key,
            display_by_id,
        })
    }

    pub fn get(&self, key: SpecialTokenKey) -> Result<&ResolvedSpecialToken, TokenError> {
        self.tokens.get(&key).ok_or(TokenError::MissingKey(key))
    }

    pub fn token_id(&self, key: SpecialTokenKey) -> Result<u32, TokenError> {
        Ok(self.get(key)?.token_id)
    }

    pub fn key_of_id(&self, token_id: u32) -> Option<SpecialTokenKey> {
        self.id_to_key.get(&token_id).copied()
    }

    pub fn display_name(&self, token_id: u32) -> Option<&str> {
        self.display_by_id.get(&token_id).map(String::as_str)
    }

    pub fn tokens(&self) -> &BTreeMap<SpecialTokenKey, ResolvedSpecialToken> {
        &self.tokens
    }
}

pub type OrdinaryPredicate = Arc<dyn Fn(u32) -> bool + Send + Sync>;

#[derive(Clone)]
pub struct ProtocolVocab {
    registry: SpecialTokenRegistry,
    ordinary: OrdinaryPredicate,
    special_ids: BTreeSet<u32>,
}

impl ProtocolVocab {
    pub fn new(
        registry: SpecialTokenRegistry,
        ordinary: impl Fn(u32) -> bool + Send + Sync + 'static,
    ) -> Self {
        let special_ids = registry.tokens().values().map(|t| t.token_id).collect();
        Self {
            registry,
            ordinary: Arc::new(ordinary),
            special_ids,
        }
    }

    pub fn registry(&self) -> &SpecialTokenRegistry {
        &self.registry
    }

    pub fn token_id(&self, key: SpecialTokenKey) -> Result<u32, TokenError> {
        self.registry.token_id(key)
    }

    pub fn key_of_id(&self, token_id: u32) -> Option<SpecialTokenKey> {
        self.registry.key_of_id(token_id)
    }

    /// A protocol special token is never ordinary, even when the caller's
    /// predicate would accept its id.
    pub fn is_ordinary(&self, token_id: u32) -> bool {
        !self.special_ids.contains(&token_id) && (self.ordinary)(token_id)
    }

    pub fn symbol_of(&self, token_id: u32) -> Symbol {
        if let Some(key) = self.registry.key_of_id(token_id) {
            return Symbol::Special(key);
        }
        if self.is_ordinary(token_id) {
            return Symbol::Abstract(Abstract::Ordinary);
        }
        Symbol::Unknown(token_id)
    }

    /// Packed bitset of ordinary token ids below `vocabulary`.
    pub fn ordinary_bitset(&self, vocabulary: usize) -> Arc<[u32]> {
        let mut words = vec![0u32; vocabulary.div_ceil(32)];
        for token_id in 0..vocabulary {
            if self.is_ordinary(token_id as u32) {
                words[token_id / 32] |= 1u32 << (token_id % 32);
            }
        }
        words.into()
    }
}

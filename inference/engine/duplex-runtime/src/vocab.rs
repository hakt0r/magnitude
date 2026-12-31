use std::collections::BTreeMap;
use std::sync::Arc;

use magnitude_chat::{ByteBpeTokenizer, PieceKind, SpecialTokens};
use magnitude_duplex::{ProtocolVocab, SpecialTokenRegistry, CONTROL_DISPLAY_RENAMES};
use magnitude_executor::TokenId;

use crate::error::{Error, Result};

/// The target tokenizer paired with the duplex protocol vocabulary.
pub struct Vocab {
    protocol: ProtocolVocab,
    tokenizer: Arc<ByteBpeTokenizer>,
}

impl Vocab {
    pub fn new(tokenizer: Arc<ByteBpeTokenizer>) -> Result<Self> {
        let mut display_by_id = BTreeMap::new();
        for id in 0..tokenizer.vocabulary() as u32 {
            let token = TokenId(id);
            let kind = tokenizer.kind(token).map_err(Error::tokenizer)?;
            if !matches!(
                kind,
                PieceKind::Control
                    | PieceKind::UserDefined
                    | PieceKind::Unknown
                    | PieceKind::Unused
            ) {
                continue;
            }
            let raw = tokenizer.piece(token, false).map_err(Error::tokenizer)?;
            let raw = String::from_utf8_lossy(raw).into_owned();
            if raw.is_empty() {
                continue;
            }
            let display = CONTROL_DISPLAY_RENAMES
                .iter()
                .find(|(renamed, _)| *renamed == id)
                .map(|(_, name)| (*name).to_owned())
                .unwrap_or(raw);
            display_by_id.insert(id, display);
        }
        let registry = SpecialTokenRegistry::from_display_by_id(&display_by_id)?;
        let predicate_tokenizer = Arc::clone(&tokenizer);
        let protocol = ProtocolVocab::new(registry, move |id| {
            matches!(
                predicate_tokenizer.kind(TokenId(id)),
                Ok(PieceKind::Normal | PieceKind::Byte)
            )
        });
        Ok(Self {
            protocol,
            tokenizer,
        })
    }

    pub fn protocol(&self) -> &ProtocolVocab {
        &self.protocol
    }

    pub fn tokenizer(&self) -> &ByteBpeTokenizer {
        &self.tokenizer
    }

    /// Encode ordinary payload text; protocol control/user-defined tokens may
    /// never appear in ordinary payloads.
    pub fn encode_ordinary(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
        let ids = self
            .tokenizer
            .encode(text, SpecialTokens::Literal)
            .map_err(|error| error.to_string())?;
        let mut out = Vec::with_capacity(ids.len());
        for TokenId(id) in ids {
            if !self.protocol.is_ordinary(id) {
                return Err(format!(
                    "ordinary text encoded a control token id {id} ({text:?})"
                ));
            }
            out.push(id);
        }
        Ok(out)
    }

    pub fn decode(&self, tokens: &[u32]) -> std::result::Result<String, String> {
        let mut decoder = self.tokenizer.decoder(true);
        let mut out = String::new();
        for &id in tokens {
            out.push_str(
                &decoder
                    .push(TokenId(id))
                    .map_err(|error| error.to_string())?,
            );
        }
        out.push_str(&decoder.finish().map_err(|error| error.to_string())?);
        Ok(out)
    }

    pub fn render_token(&self, id: u32) -> String {
        if let Some(display) = self.protocol.registry().display_name(id) {
            return display.to_owned();
        }
        self.decode(&[id]).unwrap_or_else(|_| format!("<id:{id}>"))
    }
}

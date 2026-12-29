//! Resolve the 47 protocol keys from a tokenizer's token-string table.
use crate::tokens::{SpecialTokenKey, SpecialTokenRegistry, TokenError, CONTROL_DISPLAY_RENAMES};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct ProtocolTokenIds {
    registry: SpecialTokenRegistry,
}

impl ProtocolTokenIds {
    /// `tokens` enumerates the model vocabulary in id order; empty entries and
    /// non-protocol strings are ignored after display-name renaming.
    pub fn from_token_strings<I, S>(tokens: I) -> Result<Self, TokenError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut display_by_id = BTreeMap::new();
        for (id, raw) in tokens.into_iter().enumerate() {
            let raw = raw.as_ref();
            if raw.is_empty() {
                continue;
            }
            let display = rename(id as u32).unwrap_or_else(|| raw.to_owned());
            display_by_id.insert(id as u32, display);
        }
        let registry = SpecialTokenRegistry::from_display_by_id(&display_by_id)?;
        Ok(Self { registry })
    }

    pub fn registry(&self) -> &SpecialTokenRegistry {
        &self.registry
    }

    pub fn token_id(&self, key: SpecialTokenKey) -> Result<u32, TokenError> {
        self.registry.token_id(key)
    }
}

fn rename(token_id: u32) -> Option<String> {
    CONTROL_DISPLAY_RENAMES
        .iter()
        .find(|(id, _)| *id == token_id)
        .map(|(_, display)| (*display).to_owned())
}

//! The token2wav synthesis component described as data.

pub use crate::token2wav_types::*;

use crate::DefinitionError;

impl Token2WavDescription {
    pub fn validate(&self) -> Result<(), DefinitionError> {
        if self.encoder_architecture.is_empty()
            || self.flow_architecture.is_empty()
            || self.hift_architecture.is_empty()
            || self.prompt_architecture.is_empty()
        {
            return Err(DefinitionError::new(
                "invalid token2wav component architecture",
            ));
        }
        Ok(())
    }
}

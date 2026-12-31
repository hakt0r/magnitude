//! token2wav synthesis lifecycle for the executor domain.

use crate::token2wav::{Token2WavArtifacts, Token2WavConfig, Token2WavEngine};

use super::*;

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Attach the package's token2wav component so the domain can synthesize
    /// speech. The component opens on the selected device at the first chunk.
    pub fn attach_token2wav(
        &mut self,
        package: Arc<magnitude_artifacts::Package>,
    ) -> Result<(), DomainError> {
        if self.definition.token2wav().is_none() {
            return Err(DomainError::invariant(
                "the model definition has no token2wav component",
            ));
        }
        if package.token2wav().is_none() {
            return Err(DomainError::invariant(
                "the package has no token2wav component",
            ));
        }
        self.token2wav_package = Some(package);
        Ok(())
    }

    /// Push codec tokens through token2wav and return any audio produced.
    pub fn run_token2wav_chunk(
        &mut self,
        tokens: &[u32],
        end_of_utterance: bool,
    ) -> Result<Vec<f32>, DomainError> {
        self.open_token2wav()?;
        let mut engine = self.token2wav_engine.borrow_mut();
        let engine = engine
            .as_mut()
            .ok_or_else(|| DomainError::invariant("the token2wav component did not open"))?;
        let pcm = engine
            .push_tokens(tokens, end_of_utterance)
            .map_err(DomainError::Input)?;
        if end_of_utterance {
            engine.reset_turn().map_err(DomainError::Input)?;
        }
        Ok(pcm)
    }

    /// Push codec tokens with explicit chunk-flushing controls.
    pub fn run_token2wav_chunk_with(
        &mut self,
        tokens: &[u32],
        is_last_chunk: bool,
        force_flush: bool,
        chunk_terminators: &[u32],
    ) -> Result<Vec<f32>, DomainError> {
        self.open_token2wav()?;
        let mut engine = self.token2wav_engine.borrow_mut();
        let engine = engine
            .as_mut()
            .ok_or_else(|| DomainError::invariant("the token2wav component did not open"))?;
        let pcm = engine
            .push_tokens_with(tokens, is_last_chunk, force_flush, chunk_terminators)
            .map_err(DomainError::Input)?;
        if is_last_chunk {
            engine.reset_turn().map_err(DomainError::Input)?;
        }
        Ok(pcm)
    }

    /// Flush the current token2wav utterance and return its remaining audio.
    pub fn finish_token2wav(&mut self) -> Result<Vec<f32>, DomainError> {
        self.open_token2wav()?;
        let mut engine = self.token2wav_engine.borrow_mut();
        let engine = engine
            .as_mut()
            .ok_or_else(|| DomainError::invariant("the token2wav component did not open"))?;
        engine.finish().map_err(DomainError::Input)
    }

    /// Reset token2wav for a new conversation turn.
    pub fn reset_token2wav(&mut self) -> Result<(), DomainError> {
        if let Some(engine) = self.token2wav_engine.borrow_mut().as_mut() {
            engine.reset_turn().map_err(DomainError::Input)?;
        }
        Ok(())
    }

    fn open_token2wav(&mut self) -> Result<(), DomainError> {
        if self.token2wav_engine.borrow().is_some() {
            return Ok(());
        }
        if self.definition.token2wav().is_none() {
            return Err(DomainError::invariant(
                "the model definition has no token2wav component",
            ));
        }
        let package = self
            .token2wav_package
            .as_ref()
            .ok_or_else(|| DomainError::Input("no token2wav component was attached".into()))?;
        let components = package
            .token2wav()
            .ok_or_else(|| DomainError::invariant("the package has no token2wav component"))?;
        let artifacts = Token2WavArtifacts {
            encoder: components.encoder(),
            flow: components.flow(),
            extra: components.extra(),
            hift: components.hift(),
            prompt: components.prompt(),
        };
        let charges = self.component_charges();
        let engine = Token2WavEngine::open(
            self.domain.device(),
            &charges,
            &artifacts,
            Token2WavConfig::duplex(),
        )
        .map_err(DomainError::Input)?;
        *self.token2wav_engine.borrow_mut() = Some(Box::new(engine));
        Ok(())
    }
}

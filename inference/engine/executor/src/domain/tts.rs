//! TTS decoder lifecycle for the executor domain.

use crate::tts::{TtsChunk, TtsChunkInput, TtsEngine, TtsSampling};

use super::*;

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Attach the package's TTS component so the domain can run TTS chunks.
    /// The component opens on the selected device at the first chunk.
    pub fn attach_tts(
        &mut self,
        package: Arc<magnitude_artifacts::Package>,
    ) -> Result<(), DomainError> {
        if self.definition.tts.is_none() {
            return Err(DomainError::invariant(
                "the model definition has no TTS component",
            ));
        }
        if package.tts().is_none() {
            return Err(DomainError::invariant("the package has no TTS component"));
        }
        self.tts_package = Some(package);
        Ok(())
    }

    /// Run one TTS unit with the component's default sampling settings.
    pub fn run_tts_chunk(&mut self, input: TtsChunkInput<'_>) -> Result<TtsChunk, DomainError> {
        self.run_tts_chunk_with(input, None)
    }

    /// Run one TTS unit, sampling audio tokens as `sampling` says.
    pub fn run_tts_chunk_with(
        &mut self,
        input: TtsChunkInput<'_>,
        sampling: Option<TtsSampling>,
    ) -> Result<TtsChunk, DomainError> {
        self.open_tts()?;
        let mut engine = self.tts_engine.borrow_mut();
        let engine = engine
            .as_mut()
            .ok_or_else(|| DomainError::invariant("the TTS component did not open"))?;
        engine
            .run_chunk(&input, sampling)
            .map_err(DomainError::Input)
    }

    /// Open the attached TTS component now rather than at its first chunk.
    pub fn prepare_tts(&mut self) -> Result<(), DomainError> {
        if self.tts_package.is_some() {
            self.open_tts()?;
        }
        Ok(())
    }

    /// Reset the TTS decoder's KV position for a new conversation turn.
    pub fn reset_tts(&mut self) {
        if let Some(engine) = self.tts_engine.borrow_mut().as_mut() {
            engine.reset();
        }
    }

    fn open_tts(&mut self) -> Result<(), DomainError> {
        if self.tts_engine.borrow().is_some() {
            return Ok(());
        }
        let description =
            self.definition.tts.as_ref().ok_or_else(|| {
                DomainError::invariant("the model definition has no TTS component")
            })?;
        let package = self
            .tts_package
            .as_ref()
            .ok_or_else(|| DomainError::Input("no TTS component was attached".into()))?;
        let artifact = package
            .tts()
            .ok_or_else(|| DomainError::invariant("the package has no TTS component"))?;
        let charges = self.component_charges();
        // Opening the component prepares its kernels outside a load's planning
        // scope; the planning session keeps the decoded kernel bundle and its
        // checked entries shared across every kernel prepared here.
        let _planning = seismic::PlanningSession::begin();
        let engine = TtsEngine::open(self.domain.device(), &charges, artifact, description)
            .map_err(DomainError::Input)?;
        *self.tts_engine.borrow_mut() = Some(engine);
        Ok(())
    }
}

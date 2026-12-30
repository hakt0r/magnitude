//! audio encoder lifecycle for the executor domain.

use super::*;

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Audio launches encode one prepared clip each. The physical feature
    /// remains a proposal until `reconcile` installs it in admitted input.
    /// The flight holds `bindings` until `finish_audio` returns them.
    pub fn submit_audio(
        &mut self,
        bindings: StateBindings,
        operation: &Operation,
        workspace: NativeGraphWorkspaceLease,
        output: NativeGraphOutputLease,
    ) -> Result<AudioFlight<F>, SubmitFailure> {
        let (request, audio, batch) = match self.audio_batch(operation) {
            Ok(checked) => checked,
            Err(error) => return Err(SubmitFailure::Refused(error, bindings)),
        };
        let launch = ValidatedAudioLaunch::new(
            AudioLaunchInputs::new(batch, workspace, output),
            self.domain.id(),
        )
        .map_err(|(_, error)| SubmitFailure::Failed(DomainError::Invariant(error)))?;
        let started = Instant::now();
        let epoch = self.launch_epoch();
        self.host_turn = None;
        self.verify_turns.interrupt();
        let submission = match self.family.submit_audio(launch) {
            Ok(submission) => submission,
            Err((crate::SubmitError::Capacity(capacity), _)) => {
                return Err(SubmitFailure::Refused(
                    DomainError::Capacity(
                        capacity.normalize_resource(self.resources.ledgers().has_separate_host()),
                    ),
                    bindings,
                ));
            }
            Err((error, _)) => return Err(SubmitFailure::Failed(error.into())),
        };
        Ok(AudioFlight {
            request,
            audio,
            submission,
            started,
            epoch,
            bindings,
        })
    }

    /// The one clip `operation` encodes, checked against admitted input.
    fn audio_batch(
        &self,
        operation: &Operation,
    ) -> Result<(RequestId, AudioRef, crate::batching::ValidatedAudioBatch), DomainError> {
        let Operation::EncodeAudio { request, audio } = operation else {
            return Err("audio submission requires one EncodeAudio operation".into());
        };
        let entry = self
            .requests
            .get(request)
            .ok_or("audio request has no admitted input")?;
        let (identity, _) = entry
            .audios
            .iter()
            .find(|(_, candidate)| *candidate == audio)
            .ok_or("audio clip is not part of admitted input")?;
        let resident = entry.resident().ok_or("audio request is not resident")?;
        if resident.audio_features.contains_key(identity) {
            return Err("audio clip is already encoded".into());
        }
        let prepared = audio.prepared_input().map_err(|error| error.to_string())?;
        let class = self.audio_class(prepared.valid_frames())?;
        let batch = crate::batching::ValidatedAudioBatch::new(prepared, class)
            .map_err(|error| error.to_string())?;
        Ok((*request, audio.clone(), batch))
    }

    /// The mel-frame class a clip of `frames` mel columns encodes in, which
    /// the load prepared a graph for.
    pub(super) fn audio_class(&self, frames: usize) -> Result<usize, String> {
        let description = self
            .definition
            .audio
            .as_ref()
            .ok_or("audio definition is absent")?;
        let classes = crate::programs::native_audio::audio_frame_classes(description)?;
        let class = magnitude_batching::audio_frame_class(frames)
            .ok_or("audio clip carries no mel frames")? as u64;
        if !classes.contains(&class) {
            return Err(format!(
                "audio clip encodes {frames} mel frames in class {class}, which the load does not prepare"
            ));
        }
        Ok(class as usize)
    }

    /// Complete an encode and return the bindings its flight held. An error
    /// consumes them: the domain cannot continue.
    pub fn finish_audio(
        &mut self,
        flight: AudioFlight<F>,
    ) -> Result<(PendingOperationOutcome, StateBindings), DomainError> {
        let AudioFlight {
            request,
            audio,
            submission,
            started,
            epoch,
            bindings,
        } = flight;
        let completed = submission.finish().map_err(DomainError::Device)?;
        let duration = started.elapsed();
        let timed = self.timed(epoch);
        let (core, output) = completed.into_parts();
        let audio_description = self
            .definition
            .audio
            .as_ref()
            .ok_or_else(|| DomainError::invariant("an audio flight on a load without audio"))?;
        let output_rows = audio_description
            .output_rows(core.batch().valid_frames())
            .map_err(|error| DomainError::invariant(error.to_string()))?;
        let view = output
            .slice_leading(0, output_rows as u64)
            .map_err(|error| DomainError::invariant(error.to_string()))?;
        let features = self
            .domain
            .publish_graph_features(view)
            .map_err(|error| DomainError::invariant(error.to_string()))?;
        let pending = PendingOperationOutcome {
            request,
            outcome: Outcome::Encode { features },
            payload: PendingPayload::EncodeAudio { audio },
            rows: 0,
            committed_rows: 0,
            kind: WorkKind::Prefill,
            physical_duration: duration,
            timed,
        };
        self.idle_audio_slots();
        Ok((pending, bindings))
    }
}

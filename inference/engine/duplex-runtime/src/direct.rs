use std::sync::Arc;
use std::time::Instant;

use magnitude_artifacts::Package;
use magnitude_engine::build_native_domain;
use magnitude_engine::options::ExecutionManifest;
use magnitude_executor::{
    ConditioningRange, ConditioningRef, Demand, DomainError, ExecutorDomain, FeatureReader,
    FeatureSpan, Operation, Outcome, PhysicalDecision, RequestId, ReservedResources, SelectSpec,
    StateBindings, SubmitFailure, Token2WavTimings, TokenId, TtsChunk, TtsChunkInput,
    TtsConditionToken, WorkKind,
};
use magnitude_family_contracts::{ActivationDType, PreparedAudioInput, PreparedModelInput};
use magnitude_scheduler::owner::BetweenFlights;

use crate::error::{Error, Result};
use crate::features::{decode_feature_rows, summarize_rows};
use crate::memory;

pub struct StepOutcome {
    pub selected: Option<u32>,
    pub features: Option<Vec<Vec<f32>>>,
    pub logits: Option<Vec<f32>>,
}

/// One persistent sequence driven directly through an `ExecutorDomain`.
pub struct DirectDomain {
    domain: Box<ExecutorDomain>,
    bindings: Option<StateBindings>,
    request: RequestId,
    position: usize,
    memory: BetweenFlights,
    opened: Instant,
    vocabulary: usize,
    hidden: usize,
    activation: ActivationDType,
}

impl DirectDomain {
    pub fn open(manifest: &ExecutionManifest, package: Arc<Package>) -> Result<Self> {
        let definition = &manifest.definition;
        let hidden = usize::try_from(definition.decoder.hidden)
            .map_err(|_| Error::config("hidden width exceeds the host"))?;
        let vocabulary = usize::try_from(definition.decoder.active_vocabulary())
            .map_err(|_| Error::config("vocabulary exceeds the host domain"))?;
        let (mut domain, mut bindings, _) = build_native_domain(manifest, package)
            .map_err(|error| Error::engine(error.to_string()))?;
        let request = RequestId::admitted();
        domain
            .install_input(request, PreparedModelInput::continuation_only())
            .map_err(Error::domain)?;
        if definition.audio.is_some() {
            // A duplex session encodes input audio every unit: keep the audio
            // encoder resident instead of re-importing it after each clip.
            domain
                .retain_audio(request)
                .map_err(|error| Error::domain(error.to_string()))?;
        }
        let opened = Instant::now();
        let mut memory = BetweenFlights::new();
        let opened_request = memory::with_relief(
            &mut domain,
            &mut memory,
            &mut bindings,
            || now(opened),
            |domain, bindings| {
                let unchained = domain.unchained(bindings).ok_or_else(|| {
                    DomainError::Input("the fresh domain has a chain underway".into())
                })?;
                domain.open_state(unchained, request, None, 0).map(|_| ())
            },
        );
        if let Err(error) = opened_request {
            let _ = domain.close(request);
            return Err(Error::domain(error));
        }
        Ok(Self {
            domain,
            bindings: Some(bindings),
            request,
            position: 0,
            memory,
            opened,
            vocabulary,
            hidden,
            activation: definition.decoder.activation_dtype,
        })
    }

    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn activation(&self) -> ActivationDType {
        self.activation
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn max_prefill_rows(&self) -> usize {
        self.domain.execution_limits().max_prefill_rows
    }

    pub fn close(&mut self) -> Result<()> {
        self.domain.close(self.request).map_err(Error::domain)
    }

    /// Open the attached speech components (TTS decoder, token2wav) now so
    /// their one-time preparation is not on the first spoken unit.
    pub fn prepare_speech(&mut self) -> Result<()> {
        self.domain
            .prepare_tts()
            .map_err(|error| Error::domain(error.to_string()))?;
        self.domain
            .prepare_token2wav()
            .map_err(|error| Error::domain(error.to_string()))?;
        Ok(())
    }

    pub fn run_tts_chunk(
        &mut self,
        tokens: &[TtsConditionToken<'_>],
        end_of_turn: bool,
    ) -> Result<TtsChunk> {
        self.domain
            .run_tts_chunk(TtsChunkInput {
                tokens,
                end_of_turn,
            })
            .map_err(|error| Error::domain(error.to_string()))
    }

    pub fn push_audio_tokens(&mut self, tokens: &[u32], end_of_turn: bool) -> Result<Vec<f32>> {
        self.domain
            .run_token2wav_chunk(tokens, end_of_turn)
            .map_err(|error| Error::domain(error.to_string()))
    }

    pub fn push_audio_tokens_profiled(
        &mut self,
        tokens: &[u32],
        end_of_turn: bool,
    ) -> Result<(Vec<f32>, Token2WavTimings)> {
        self.domain
            .run_token2wav_chunk_profiled(tokens, end_of_turn)
            .map_err(|error| Error::domain(error.to_string()))
    }

    pub fn encode_audio(&mut self, prepared: PreparedAudioInput) -> Result<Vec<f32>> {
        let (identity, audio) = self
            .domain
            .attach_audio(self.request, prepared)
            .map_err(Error::domain)?;
        let operation = Operation::EncodeAudio {
            request: self.request,
            audio,
        };
        let operations = [operation];
        let Some(mut bindings) = self.bindings.take() else {
            return Err(Error::domain(
                "state bindings are held by an in-flight step",
            ));
        };
        let started = self.opened;
        let reservation = match memory::with_relief(
            &mut self.domain,
            &mut self.memory,
            &mut bindings,
            || now(started),
            |domain, bindings| domain.reserve(bindings, &operations),
        ) {
            Ok(reservation) => reservation,
            Err(error) => {
                self.bindings = Some(bindings);
                return Err(Error::domain(error));
            }
        };
        let ReservedResources::Audio(workspace, output) = reservation.into_resources() else {
            self.bindings = Some(bindings);
            return Err(Error::domain(
                "an audio step did not reserve the audio lane",
            ));
        };
        let flight = match self
            .domain
            .submit_audio(bindings, &operations[0], workspace, output)
        {
            Ok(flight) => flight,
            Err(SubmitFailure::Refused(error, bindings)) => {
                self.bindings = Some(bindings);
                return Err(Error::domain(error.to_string()));
            }
            Err(SubmitFailure::Failed(error)) => return Err(Error::domain(error.to_string())),
        };
        let (pending, bindings) = self
            .domain
            .finish_audio(flight)
            .map_err(|error| Error::domain(error.to_string()))?;
        self.bindings = Some(bindings);
        let outcome = pending.outcome().clone();
        let Outcome::Encode { features } = &outcome else {
            let _ = self.domain.abort(pending);
            return Err(Error::domain(format!(
                "an audio encode returned another outcome kind: {outcome:?}"
            )));
        };
        let values = match features.read_to_host() {
            Ok(values) => values,
            Err(error) => {
                let _ = self.domain.abort(pending);
                return Err(Error::domain(error.to_string()));
            }
        };
        self.domain
            .reconcile(pending, PhysicalDecision::rows(0))
            .map_err(|error| Error::domain(error.to_string()))?;
        self.domain
            .release_audio(self.request, &identity)
            .map_err(|error| Error::domain(error.to_string()))?;
        self.step_boundary()?;
        Ok(values)
    }

    fn conditioning(
        &self,
        tokens_len: usize,
        rows: &[f32],
        start: usize,
    ) -> Result<(
        ConditioningRef,
        magnitude_executor::memory::ledger::MeasurementCharges,
    )> {
        if self.hidden == 0 || rows.is_empty() || !rows.len().is_multiple_of(self.hidden) {
            return Err(Error::config(
                "conditioning rows are not a positive multiple of the hidden width",
            ));
        }
        let count = rows.len() / self.hidden;
        if start.checked_add(count).is_none_or(|end| end > tokens_len) {
            return Err(Error::config("conditioning rows exceed the forward tokens"));
        }
        let values = tokens_len
            .checked_mul(self.hidden)
            .ok_or_else(|| Error::config("conditioning shape overflows"))?;
        let byte_len = values
            .checked_mul(4)
            .ok_or_else(|| Error::config("conditioning bytes overflow"))?;
        let mut bytes = vec![0u8; byte_len];
        for (index, value) in rows.iter().enumerate() {
            let row = start + index / self.hidden;
            let column = index % self.hidden;
            let offset = (row * self.hidden + column) * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let demand = magnitude_executor::memory::ClaimDemand {
            device: u64::try_from(byte_len)
                .map_err(|_| Error::config("conditioning bytes exceed the device domain"))?,
            ..Default::default()
        };
        let measurement = self
            .domain
            .claim_measurement(demand)
            .map_err(|error| Error::domain(format!("claiming conditioning room: {error:?}")))?;
        let tensor = seismic::Tensor::from_host(
            measurement.charges(),
            seismic::Element::f32(),
            &[tokens_len as u64, self.hidden as u64],
            &bytes,
        )
        .map_err(|error| Error::domain(error.to_string()))?;
        let ranges = vec![ConditioningRange {
            destination: start..start + count,
        }];
        let lease = self
            .domain
            .resources()
            .publish_conditioning(tensor, ranges)
            .map_err(|error| Error::domain(error.to_string()))?;
        Ok((lease, measurement))
    }

    pub fn forward(
        &mut self,
        tokens: &[u32],
        kind: WorkKind,
        demand: Demand,
        select: Vec<SelectSpec>,
        conditioning: Option<(&[f32], usize)>,
    ) -> Result<StepOutcome> {
        if tokens.is_empty() {
            return Err(Error::domain("a forward needs at least one token"));
        }
        let (lease, _measurement) = match conditioning {
            Some((rows, start)) => {
                let (lease, measurement) = self.conditioning(tokens.len(), rows, start)?;
                (Some(lease), Some(measurement))
            }
            None => (None, None),
        };
        let token_ids: Vec<TokenId> = tokens.iter().copied().map(TokenId).collect();
        let operation = Operation::Forward {
            request: self.request,
            kind,
            tokens: token_ids,
            position: self.position,
            conditioning: lease,
            demand,
            select,
            committed: tokens.len(),
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        self.run_forward(operation)
    }

    fn run_forward(&mut self, operation: Operation) -> Result<StepOutcome> {
        loop {
            let operations = [operation.clone()];
            let Some(mut bindings) = self.bindings.take() else {
                return Err(Error::domain(
                    "state bindings are held by an in-flight step",
                ));
            };
            let started = self.opened;
            let reservation = match memory::with_relief(
                &mut self.domain,
                &mut self.memory,
                &mut bindings,
                || now(started),
                |domain, bindings| domain.reserve(bindings, &operations),
            ) {
                Ok(reservation) => reservation,
                Err(error) => {
                    self.bindings = Some(bindings);
                    return Err(Error::domain(error));
                }
            };
            let ReservedResources::Target(reservation) = reservation.into_resources() else {
                self.bindings = Some(bindings);
                return Err(Error::domain(
                    "a forward step did not reserve the target lane",
                ));
            };
            let flight = match self
                .domain
                .submit_target(bindings, &operations, reservation)
            {
                Ok(flight) => flight,
                Err(SubmitFailure::Refused(error, bindings)) => {
                    self.bindings = Some(bindings);
                    return Err(Error::domain(error.to_string()));
                }
                Err(SubmitFailure::Failed(error)) => return Err(Error::domain(error.to_string())),
            };
            let (mut pending, bindings) = self
                .domain
                .finish_target(flight)
                .map_err(|error| Error::domain(error.to_string()))?;
            self.bindings = Some(bindings);
            if pending.len() != 1 {
                for extra in pending {
                    let _ = self.domain.abort(extra);
                }
                return Err(Error::domain(
                    "a single forward produced other than one outcome",
                ));
            }
            let pending = pending
                .pop()
                .ok_or_else(|| Error::domain("a forward produced no outcome"))?;
            let outcome = pending.outcome().clone();
            if matches!(outcome, Outcome::Interrupted { .. }) {
                self.domain
                    .abort(pending)
                    .map_err(|error| Error::domain(error.to_string()))?;
                continue;
            }
            let rows = pending.rows();
            let Outcome::Forward {
                rows: result_rows, ..
            } = &outcome
            else {
                let _ = self.domain.abort(pending);
                return Err(Error::domain(format!(
                    "a forward returned another outcome kind: {outcome:?}"
                )));
            };
            let (selected, features_ref, logits_ref) = match summarize_rows(result_rows) {
                Ok(summary) => summary,
                Err(error) => {
                    let _ = self.domain.abort(pending);
                    return Err(error);
                }
            };
            let features = match self.read_features(features_ref, rows) {
                Ok(features) => features,
                Err(error) => {
                    let _ = self.domain.abort(pending);
                    return Err(error);
                }
            };
            let logits = match logits_ref {
                Some(logits) => match logits.read_to_host() {
                    Ok(values) => Some(values),
                    Err(error) => {
                        let _ = self.domain.abort(pending);
                        return Err(Error::domain(error.to_string()));
                    }
                },
                None => None,
            };
            self.domain
                .reconcile(pending, PhysicalDecision::rows(rows))
                .map_err(|error| Error::domain(error.to_string()))?;
            self.position += rows;
            self.step_boundary()?;
            return Ok(StepOutcome {
                selected,
                features,
                logits,
            });
        }
    }

    fn read_features(
        &mut self,
        features_ref: Option<magnitude_executor::FeatureRef>,
        rows: usize,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let Some(features) = features_ref else {
            return Ok(None);
        };
        let span = FeatureSpan::new(features, 0, rows)
            .map_err(|error| Error::domain(error.to_string()))?;
        let data = self.domain.read(&span).map_err(Error::domain)?;
        decode_feature_rows(&data, self.hidden, self.activation).map(Some)
    }

    fn step_boundary(&mut self) -> Result<()> {
        let now = now(self.opened).map_err(Error::domain)?;
        let bindings = self
            .bindings
            .as_mut()
            .ok_or_else(|| Error::domain("state bindings disappeared"))?;
        memory::between_steps(&mut self.domain, &mut self.memory, bindings, now)
            .map_err(Error::domain)
    }
}

fn now(opened: Instant) -> std::result::Result<u64, String> {
    u64::try_from(opened.elapsed().as_nanos())
        .map_err(|_| "the session outlasts the clock".to_owned())
}

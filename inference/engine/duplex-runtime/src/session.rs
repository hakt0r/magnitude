use std::num::NonZeroUsize;
use std::sync::Arc;

use magnitude_artifacts::Package;
use magnitude_duplex::{PrefillPart, SpecialTokenKey, AUDIO_PLACEHOLDERS_PER_UNIT};
use magnitude_engine::composition::EngineConfiguration;
use magnitude_engine::options::{ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection};
use magnitude_executor::platform::ReleaseRate;
use magnitude_executor::{Demand, ExecutionPath, Sampling, SelectSpec, Shaping, WorkKind};
use magnitude_scheduler::{PrefillAllowance, ServiceLimits};
use magnitude_state::KvCodec;

use crate::audio::AudioFrontend;
use crate::config::DuplexRuntimeConfig;
use crate::direct::{DirectDomain, StepOutcome};
use crate::error::{Error, Result};
use crate::protocol::{DuplexProtocol, SpanTracker};
use crate::vocab::Vocab;

pub struct DuplexRuntime {
    pub(crate) vocab: Vocab,
    pub(crate) protocol: DuplexProtocol,
    pub(crate) domain: DirectDomain,
    pub(crate) config: DuplexRuntimeConfig,
    pub(crate) audio: Option<AudioFrontend>,
    pub(crate) spans: SpanTracker,
    pub(crate) unit_index: usize,
}

impl DuplexRuntime {
    pub fn open(config: DuplexRuntimeConfig) -> Result<Self> {
        config.validate().map_err(Error::config)?;
        let mut package =
            PackageOptions::single(config.model.clone(), ProjectorSelection::Disabled, None);
        if let Some(audio) = config.audio_component() {
            package = package.with_audio(audio);
        }
        if config.generate_audio {
            if let Some(tts) = config.tts_component() {
                package = package.with_tts(tts);
            }
            if let Some(directory) = config.token2wav_directory() {
                package = package.with_token2wav_dir(directory);
            }
        }
        let resolved = EngineConfiguration {
            package,
            model: ModelPolicy {
                draft_policy: None,
                method: ModelMethod::Plain,
                mtp_proposals: None,
                kv_codec: Some(KvCodec::AffineK8V4),
                lookahead: false,
                exported_logits_rows: 1,
                numerical_profile: None,
                weight_bound: config.weight_bound,
                record_routes: false,
            },
            context_tokens: Some(config.context_tokens),
            service: ServiceLimits {
                prefill: PrefillAllowance::Explicit(512),
                decode_tokens: 8,
                decode_share: 0.5,
                locality_seconds: 1.0,
                conversations: NonZeroUsize::MIN,
            },
            path: ExecutionPath::Native,
            device: config.device,
            kernel_cache: config.kernel_cache.clone(),
            release: ReleaseRate::of_machine(None),
        }
        .resolve()
        .map_err(|error| Error::engine(error.to_string()))?;
        let package = Arc::new(
            Package::open_manifest(&resolved.manifest.package)
                .map_err(|error| Error::engine(error.to_string()))?,
        );
        let audio = AudioFrontend::new(&resolved.manifest.definition)?;
        let domain = DirectDomain::open(&resolved.manifest, package)?;
        let vocab = Vocab::new(resolved.host.shared_tokenizer())?;
        let protocol = DuplexProtocol::new(
            vocab.protocol().clone(),
            domain.vocabulary(),
            config.fsm_config,
            config.tools.clone(),
            config.tool_serializer,
        );
        let mut runtime = Self {
            vocab,
            protocol,
            domain,
            config,
            audio,
            spans: SpanTracker::new(),
            unit_index: 0,
        };
        runtime.domain.prepare_speech()?;
        let system_audio = runtime.config.system_audio.clone();
        let plan = runtime.protocol.system_prefill_plan(
            &runtime.vocab,
            runtime.config.system_prompt.as_deref().unwrap_or(""),
            system_audio.is_some(),
            &runtime.config.tools,
        )?;
        for part in &plan.parts {
            match part {
                PrefillPart::TokenIds(ids) => runtime.feed_plain(ids)?,
                PrefillPart::Audio { .. } => {
                    let pcm = system_audio.as_deref().ok_or_else(|| {
                        Error::config("a system audio segment has no reference audio")
                    })?;
                    runtime.feed_system_audio(pcm)?;
                }
            }
        }
        Ok(runtime)
    }

    pub fn position(&self) -> usize {
        self.domain.position()
    }

    pub fn close(&mut self) -> Result<()> {
        self.domain.close()
    }

    pub fn protocol_label(&self) -> String {
        self.protocol.step_label()
    }

    /// The session may not ask the sequence for rows past its configured
    /// context: a clean protocol error ends the session instead of letting a
    /// step overrun the request's reserved rows.
    fn ensure_context(&self, rows: usize) -> Result<()> {
        if self.position().saturating_add(rows) > self.config.context_tokens {
            return Err(Error::protocol("the session reached its context limit"));
        }
        Ok(())
    }

    pub(crate) fn feed_plain(&mut self, tokens: &[u32]) -> Result<()> {
        self.ensure_context(tokens.len())?;
        let max = self.domain.max_prefill_rows().max(1);
        for chunk in tokens.chunks(max) {
            self.domain
                .forward(chunk, WorkKind::Prefill, Demand::NONE, Vec::new(), None)?;
        }
        Ok(())
    }

    /// Feed the system prompt's reference-audio segment: encode the PCM through
    /// the streaming audio frontend in the same per-second units as user audio
    /// and place each unit's embeddings at audio-placeholder rows between the
    /// prompt's audio markers.
    fn feed_system_audio(&mut self, pcm: &[f32]) -> Result<()> {
        if pcm.is_empty() {
            return Err(Error::config("the system audio segment is empty"));
        }
        let placeholder = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::AudioPlaceholder)?;
        let tokens = vec![placeholder; AUDIO_PLACEHOLDERS_PER_UNIT];
        let mut cursor = 0usize;
        while cursor < pcm.len() {
            let want = self
                .audio
                .as_ref()
                .map(AudioFrontend::chunk_size)
                .ok_or_else(|| {
                    Error::unsupported("system audio requires the model's audio component")
                })?;
            let end = (cursor + want).min(pcm.len());
            let mut unit = pcm[cursor..end].to_vec();
            unit.resize(want, 0.0);
            cursor = end;
            let rows = self.encode_audio(&unit)?;
            self.feed_prefill(&tokens, Some((&rows, 0)), Demand::NONE, Vec::new())?;
        }
        Ok(())
    }

    pub(crate) fn feed_prefill(
        &mut self,
        tokens: &[u32],
        conditioning: Option<(&[f32], usize)>,
        final_demand: Demand,
        final_select: Vec<SelectSpec>,
    ) -> Result<StepOutcome> {
        self.ensure_context(tokens.len())?;
        let max = self.domain.max_prefill_rows().max(1);
        let hidden = self.domain.hidden();
        let audio = conditioning.map(|(rows, start)| (rows, start, rows.len() / hidden));
        let mut last = None;
        for (index, chunk) in tokens.chunks(max).enumerate() {
            let base = index * max;
            let is_last = base + chunk.len() == tokens.len();
            let chunk_conditioning = match audio {
                Some((rows, start, count)) => {
                    if start >= base && start + count <= base + chunk.len() {
                        Some((rows, start - base))
                    } else if start < base + chunk.len() && start + count > base {
                        return Err(Error::config(
                            "audio placeholder rows span prefill forward chunks",
                        ));
                    } else {
                        None
                    }
                }
                None => None,
            };
            let demand = if is_last { final_demand } else { Demand::NONE };
            let select = if is_last {
                final_select.clone()
            } else {
                Vec::new()
            };
            last = Some(self.domain.forward(
                chunk,
                WorkKind::Prefill,
                demand,
                select,
                chunk_conditioning,
            )?);
        }
        last.ok_or_else(|| Error::config("a prefill has no tokens"))
    }

    pub(crate) fn select_step(
        &mut self,
        tokens: &[u32],
        mask: Arc<[u32]>,
        features: bool,
        logits: bool,
    ) -> Result<StepOutcome> {
        self.ensure_context(tokens.len())?;
        let position = self.domain.position() + tokens.len() - 1;
        let spec = SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position,
            domain: 0,
            mask: Some(mask),
            shaping: Shaping::default(),
            history: None,
        };
        let mut demand = Demand::SELECT;
        if features {
            demand |= Demand::FEATURES;
        }
        if logits {
            demand |= Demand::LOGITS;
        }
        let kind = if tokens.len() == 1 {
            WorkKind::Decode
        } else {
            WorkKind::Prefill
        };
        self.domain.forward(tokens, kind, demand, vec![spec], None)
    }
}

pub(crate) fn last_logit_row(logits: &[f32], vocabulary: usize) -> &[f32] {
    if logits.len() == vocabulary || vocabulary == 0 || logits.len() < vocabulary {
        logits
    } else {
        let start = logits.len() - vocabulary;
        &logits[start..]
    }
}

pub(crate) fn greedy_masked(
    logits: &[f32],
    mask: &[u32],
    vocabulary: usize,
) -> std::result::Result<u32, String> {
    let mut best: Option<(f32, u32)> = None;
    for id in 0..vocabulary {
        let allowed = mask
            .get(id / 32)
            .is_some_and(|word| word & (1u32 << (id % 32)) != 0);
        if !allowed {
            continue;
        }
        let value = logits.get(id).copied().unwrap_or(f32::NEG_INFINITY);
        if best.is_none_or(|(best_value, _)| value > best_value) {
            let id = u32::try_from(id).map_err(|_| "token id exceeds u32".to_owned())?;
            best = Some((value, id));
        }
    }
    best.map(|(_, id)| id)
        .ok_or_else(|| "no token was allowed by the protocol mask".to_owned())
}

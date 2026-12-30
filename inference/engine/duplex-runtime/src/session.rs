use std::num::NonZeroUsize;
use std::sync::Arc;

use magnitude_artifacts::Package;
use magnitude_audio_encoder::{AudioEncoder, StreamingState};
use magnitude_duplex::TtsPadProtocol;
use magnitude_engine::composition::EngineConfiguration;
use magnitude_engine::options::{ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection};
use magnitude_executor::platform::ReleaseRate;
use magnitude_executor::{Demand, ExecutionPath, Sampling, SelectSpec, Shaping, WorkKind};
use magnitude_scheduler::{PrefillAllowance, ServiceLimits};
use magnitude_state::KvCodec;

use crate::audio_out::{validate_paths, AudioOutput, Synthesized};
use crate::config::DuplexRuntimeConfig;
use crate::direct::{DirectDomain, StepOutcome};
use crate::error::{Error, Result};
use crate::protocol::{DuplexProtocol, SpanTracker};
use crate::unit::SpokenEntry;
use crate::vocab::Vocab;

pub struct DuplexRuntime {
    pub(crate) vocab: Vocab,
    pub(crate) protocol: DuplexProtocol,
    pub(crate) domain: DirectDomain,
    pub(crate) config: DuplexRuntimeConfig,
    pub(crate) audio_encoder: Option<AudioEncoder>,
    pub(crate) audio_stream: Option<StreamingState>,
    pub(crate) audio_out: Option<AudioOutput>,
    pub(crate) spans: SpanTracker,
    pub(crate) unit_index: usize,
}

impl DuplexRuntime {
    pub fn open(config: DuplexRuntimeConfig) -> Result<Self> {
        config.validate().map_err(Error::config)?;
        let resolved = EngineConfiguration {
            package: PackageOptions::single(
                config.model.clone(),
                ProjectorSelection::Disabled,
                None,
            ),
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
        let domain = DirectDomain::open(&resolved.manifest, package)?;
        let vocab = Vocab::new(resolved.host.shared_tokenizer())?;
        let protocol = DuplexProtocol::new(
            vocab.protocol().clone(),
            domain.vocabulary(),
            config.fsm_config,
            config.tools.clone(),
            config.tool_serializer,
        );
        let (audio_encoder, audio_stream) = match &config.audio_encoder {
            Some(path) => {
                let encoder = AudioEncoder::open(path)?;
                if encoder.dims().output_hidden != domain.hidden() {
                    return Err(Error::config(format!(
                        "audio encoder emits {} values per token, expected the model hidden width {}",
                        encoder.dims().output_hidden,
                        domain.hidden()
                    )));
                }
                let state = encoder.streaming_state()?;
                (Some(encoder), Some(state))
            }
            None => (None, None),
        };
        let audio_out = if config.audio_out {
            if domain.hidden() != magnitude_tts::LLM_DIM {
                return Err(Error::config(format!(
                    "audio output requires hidden width {}, model has {}",
                    magnitude_tts::LLM_DIM,
                    domain.hidden()
                )));
            }
            let tts = config
                .tts
                .as_deref()
                .ok_or_else(|| Error::config("audio output requires a TTS GGUF"))?;
            let token2wav_dir = config
                .token2wav_dir
                .as_deref()
                .ok_or_else(|| Error::config("audio output requires a token2wav directory"))?;
            validate_paths(tts, token2wav_dir)?;
            let append_text_eos = config.fsm_config.tts_pad_protocol != TtsPadProtocol::Legacy;
            Some(AudioOutput::open(
                tts,
                config.tts_projector.as_deref(),
                token2wav_dir,
                config.tts_sampling.clone(),
                config.token2wav_policy.clone(),
                append_text_eos,
            )?)
        } else {
            None
        };
        let mut runtime = Self {
            vocab,
            protocol,
            domain,
            config,
            audio_encoder,
            audio_stream,
            audio_out,
            spans: SpanTracker::new(),
            unit_index: 0,
        };
        let system_tokens = runtime.protocol.system_prefill_ids(
            &runtime.vocab,
            runtime.config.system_prompt.as_deref().unwrap_or(""),
            &runtime.config.tools,
        )?;
        runtime.feed_plain(&system_tokens)?;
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

    pub fn reset_audio_stream(&mut self) {
        if let Some(state) = self.audio_stream.as_mut() {
            state.reset();
        }
    }

    pub(crate) fn audio_embeddings(&mut self, pcm: Option<&[f32]>) -> Result<Option<Vec<f32>>> {
        let Some(pcm) = pcm else {
            return Ok(None);
        };
        let encoder = self
            .audio_encoder
            .as_ref()
            .ok_or_else(|| Error::config("audio input requires a configured audio encoder"))?;
        let state = self
            .audio_stream
            .as_mut()
            .ok_or_else(|| Error::config("the audio encoder has no streaming state"))?;
        let unit = encoder
            .push_streaming_unit(state, pcm)?
            .ok_or_else(|| Error::config("the audio chunk did not complete one streaming unit"))?;
        let hidden = self.domain.hidden();
        if unit.tokens != magnitude_duplex::AUDIO_PLACEHOLDERS_PER_UNIT
            || unit.embeddings.len() != unit.tokens * hidden
        {
            return Err(Error::audio_mismatch(
                unit.tokens,
                unit.embeddings.len(),
                hidden,
            ));
        }
        Ok(Some(unit.embeddings))
    }

    pub(crate) fn synthesize_audio(
        &mut self,
        entries: &mut [SpokenEntry],
        turn_eos: bool,
    ) -> Result<Synthesized> {
        let Some(output) = self.audio_out.as_mut() else {
            return Ok(Synthesized::silent());
        };
        if entries.is_empty() && !turn_eos {
            return Ok(Synthesized::silent());
        }
        let mut prepared = Vec::with_capacity(entries.len());
        for entry in entries.iter() {
            let hidden = entry.hidden.clone().ok_or_else(|| {
                Error::domain(format!(
                    "spoken token {} has no captured hidden row",
                    entry.token
                ))
            })?;
            prepared.push((entry.token, hidden));
        }
        output.synthesize(&prepared, turn_eos)
    }

    pub(crate) fn feed_plain(&mut self, tokens: &[u32]) -> Result<()> {
        let max = self.domain.max_prefill_rows().max(1);
        for chunk in tokens.chunks(max) {
            self.domain
                .forward(chunk, WorkKind::Prefill, Demand::NONE, Vec::new(), None)?;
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

use std::path::Path;
use std::time::Instant;

use magnitude_token2wav::{SessionState, T2WPolicy, Token2Wav};
use magnitude_tts::{SamplingParams, TtsModel};

use crate::error::{Error, Result};

pub struct Synthesized {
    pub pcm: Vec<f32>,
    pub audio_tokens: usize,
    pub tts_ms: f64,
    pub token2wav_ms: f64,
}

impl Synthesized {
    pub fn silent() -> Self {
        Self {
            pcm: Vec::new(),
            audio_tokens: 0,
            tts_ms: 0.0,
            token2wav_ms: 0.0,
        }
    }
}

/// The audio-out pipeline: MiniCPM-o TTS token generation plus token2wav
/// streaming synthesis. Both components load lazily relative to text-only use.
pub struct AudioOutput {
    tts: TtsModel,
    token2wav: Token2Wav,
    session: SessionState,
    sampling: SamplingParams,
    append_text_eos: bool,
}

impl AudioOutput {
    pub fn open(
        tts_path: &Path,
        projector_path: Option<&Path>,
        token2wav_dir: &Path,
        sampling: SamplingParams,
        policy: T2WPolicy,
        append_text_eos: bool,
    ) -> Result<Self> {
        let tts = TtsModel::open(tts_path, projector_path)?;
        let token2wav = Token2Wav::open(token2wav_dir)?;
        let session = token2wav.new_session_state_with_policy(policy)?;
        Ok(Self {
            tts,
            token2wav,
            session,
            sampling,
            append_text_eos,
        })
    }

    /// Synthesize one unit's spoken tokens (`token_ids` aligned with `hidden`
    /// rows, both `[T, 2048]` flattened). `end_of_turn` finalizes both models
    /// and resets the turn state for the next spoken turn.
    pub fn synthesize(
        &mut self,
        entries: &[(u32, Vec<f32>)],
        end_of_turn: bool,
    ) -> Result<Synthesized> {
        let text_ids: Vec<u32> = entries.iter().map(|(id, _)| *id).collect();
        let hidden: Vec<f32> = entries
            .iter()
            .flat_map(|(_, row)| row.iter().copied())
            .collect();
        let tts_started = Instant::now();
        let tokens = self.tts.generate_chunk_with_inputs(
            &text_ids,
            &hidden,
            end_of_turn,
            self.append_text_eos,
            &self.sampling,
        )?;
        let tts_ms = tts_started.elapsed().as_secs_f64() * 1000.0;
        let count = tokens.len();
        let audio_tokens: Vec<u32> = tokens.into_iter().map(u32::from).collect();
        let t2w_started = Instant::now();
        let pcm = self.session.push_tokens_with(
            &self.token2wav,
            &audio_tokens,
            end_of_turn,
            !end_of_turn,
            &[],
        )?;
        let token2wav_ms = t2w_started.elapsed().as_secs_f64() * 1000.0;
        if end_of_turn {
            self.session.reset_turn(&self.token2wav);
        }
        Ok(Synthesized {
            pcm,
            audio_tokens: count,
            tts_ms,
            token2wav_ms,
        })
    }
}

/// Validate that an audio-out configuration names existing paths before a
/// lengthy model load.
pub fn validate_paths(tts: &Path, token2wav_dir: &Path) -> Result<()> {
    if !tts.is_file() {
        return Err(Error::config(format!(
            "TTS GGUF does not exist: {}",
            tts.display()
        )));
    }
    for component in [
        "encoder.gguf",
        "flow_matching.gguf",
        "flow_extra.gguf",
        "causal_hift.gguf",
        "prompt_cache.gguf",
    ] {
        let path = token2wav_dir.join(component);
        if !path.is_file() {
            return Err(Error::config(format!(
                "token2wav component does not exist: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

//! Server configuration and per-session runtime configuration resolution.
use std::path::{Path, PathBuf};

use magnitude_duplex_runtime::{DuplexRuntimeConfig, OpenAIToolDefinition};
use magnitude_executor::platform::DeviceRequest;
use magnitude_executor::WeightBound;
use serde_json::Value;

use crate::protocol::{SessionInit, SessionSummary};

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. In the user_audio_slot, you receive the user's speech for the current unit. When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate tool_call content, but you must not generate think content; if no additional action is needed, generate no_action. In the input_event_slot, you receive tool results or other independent event information. Unless there are other special requirements, you must follow these interaction principles: you should not speak while the user is speaking. You should begin replying to the user in the unit where the user finishes expressing their intent. If the user's intent can be answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the user's request requires a tool call to fulfill, then in that same unit you should begin generating a short filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin the tool call content in the ai_non_spoken_slot of the same unit.";

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model: PathBuf,
    pub served_model: String,
    pub audio_encoder: Option<PathBuf>,
    pub tts: Option<PathBuf>,
    pub tts_projector: Option<PathBuf>,
    pub token2wav_dir: Option<PathBuf>,
    pub device: DeviceRequest,
    pub context_tokens: usize,
    pub weight_bound: Option<WeightBound>,
    pub kernel_cache: Option<PathBuf>,
    pub system_prompt: Option<String>,
    pub tools: Vec<OpenAIToolDefinition>,
    pub max_session_seconds: u64,
}

impl ServerConfig {
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            served_model: "minicpm-o5-5-realtime".to_owned(),
            audio_encoder: None,
            tts: None,
            tts_projector: None,
            token2wav_dir: None,
            device: DeviceRequest::Automatic,
            context_tokens: 8192,
            weight_bound: None,
            kernel_cache: None,
            system_prompt: None,
            tools: Vec::new(),
            max_session_seconds: 900,
        }
    }

    pub fn has_audio_out(&self) -> bool {
        self.tts.is_some() && self.token2wav_dir.is_some()
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.model.is_file() {
            return Err(format!(
                "model GGUF does not exist: {}",
                self.model.display()
            ));
        }
        if let Some(encoder) = &self.audio_encoder {
            if !encoder.is_file() {
                return Err(format!(
                    "audio encoder GGUF does not exist: {}",
                    encoder.display()
                ));
            }
        }
        if let Some(projector) = &self.tts_projector {
            if !projector.is_file() {
                return Err(format!(
                    "TTS projector GGUF does not exist: {}",
                    projector.display()
                ));
            }
        }
        if self.tts.is_some() != self.token2wav_dir.is_some() {
            return Err("audio output needs both a TTS GGUF and a token2wav directory".into());
        }
        if let Some(dir) = &self.token2wav_dir {
            if !dir.is_dir() {
                return Err(format!(
                    "token2wav directory does not exist: {}",
                    dir.display()
                ));
            }
        }
        if self.context_tokens == 0 {
            return Err("context tokens must be positive".into());
        }
        if self.max_session_seconds == 0 {
            return Err("max session seconds must be positive".into());
        }
        Ok(())
    }

    pub fn runtime_config(&self, init: &SessionInit) -> Result<DuplexRuntimeConfig, String> {
        if init.fc_duplex == Some(false) {
            return Err("fc_duplex must be true; only FC duplex mode is supported".into());
        }
        let mut config = DuplexRuntimeConfig::new(&self.model)
            .with_device(self.device)
            .with_context_tokens(self.context_tokens);
        if let Some(bound) = self.weight_bound {
            config = config.with_weight_bound(bound);
        }
        if let Some(cache) = &self.kernel_cache {
            config = config.with_kernel_cache(cache.clone());
        }
        config.audio_encoder = self.audio_encoder.clone();
        config.tts = self.tts.clone();
        config.tts_projector = self.tts_projector.clone();
        config.token2wav_dir = self.token2wav_dir.clone();
        config.system_prompt = Some(
            init.system
                .clone()
                .or_else(|| self.system_prompt.clone())
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_owned()),
        );
        config.tools = init.tools.clone().unwrap_or_else(|| self.tools.clone());
        let generate_audio = init.generate_audio.unwrap_or(self.has_audio_out());
        if generate_audio && !self.has_audio_out() {
            return Err(
                "generate_audio requested but the server has no TTS/token2wav configuration".into(),
            );
        }
        config.audio_out = generate_audio;
        apply_budgets(&mut config, init);
        config.validate()?;
        Ok(config)
    }
}

fn apply_budgets(config: &mut DuplexRuntimeConfig, init: &SessionInit) {
    if let Some(value) = init.max_spoken_tokens {
        config.max_spoken_tokens = value;
    }
    if let Some(value) = init.non_spoken_budget_listen {
        config.non_spoken_budget_listen = value;
    }
    if let Some(value) = init.non_spoken_budget_speak {
        config.non_spoken_budget_speak = value;
    }
    if let Some(value) = init.force_listen_count {
        config.listen_speak.force_listen_count = value;
    }
    if let Some(value) = init.speak_threshold {
        config.listen_speak.speak_threshold = value;
    }
}

pub fn session_summary<'a>(
    config: &'a DuplexRuntimeConfig,
    language: Option<&'a str>,
) -> SessionSummary<'a> {
    SessionSummary {
        system_prompt: config.system_prompt.as_deref(),
        tools: &config.tools,
        generate_audio: config.audio_out,
        max_spoken_tokens: config.max_spoken_tokens,
        non_spoken_budget_listen: config.non_spoken_budget_listen,
        non_spoken_budget_speak: config.non_spoken_budget_speak,
        force_listen_count: config.listen_speak.force_listen_count,
        speak_threshold: config.listen_speak.speak_threshold,
        language,
    }
}

pub fn load_tools_file(path: &Path) -> Result<Vec<OpenAIToolDefinition>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("reading tools file {}: {error}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| format!("parsing tools file {}: {error}", path.display()))?;
    let list = value
        .as_array()
        .ok_or_else(|| "tools file must hold a JSON array".to_owned())?;
    let mut tools = Vec::with_capacity(list.len());
    for item in list {
        let tool = OpenAIToolDefinition::from_json(item).map_err(|error| error.to_string())?;
        tools.push(tool);
    }
    Ok(tools)
}

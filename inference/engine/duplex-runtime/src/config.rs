use magnitude_duplex::{
    FsmConfig, ListenSpeakConfig, OpenAIToolDefinition, ToolSerializer, NON_SPOKEN_BUDGET_LISTEN,
    NON_SPOKEN_BUDGET_SPEAK, SPOKEN_BUDGET_FC,
};
use magnitude_executor::{platform::DeviceRequest, WeightBound};
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct DuplexRuntimeConfig {
    pub model: PathBuf,
    pub audio: Option<PathBuf>,
    pub tts: Option<PathBuf>,
    pub token2wav_dir: Option<PathBuf>,
    pub generate_audio: bool,
    pub device: DeviceRequest,
    pub context_tokens: usize,
    pub weight_bound: Option<WeightBound>,
    pub kernel_cache: Option<PathBuf>,
    pub system_prompt: Option<String>,
    /// Reference voice PCM (mono, 16 kHz) placed in the system prompt's
    /// audio segment so the model speaks with that voice.
    pub system_audio: Option<Vec<f32>>,
    pub tools: Vec<OpenAIToolDefinition>,
    pub tool_serializer: ToolSerializer,
    pub listen_speak: ListenSpeakConfig,
    pub fsm_config: FsmConfig,
    pub max_spoken_tokens: usize,
    pub non_spoken_budget_listen: usize,
    pub non_spoken_budget_speak: usize,
}

impl DuplexRuntimeConfig {
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            audio: None,
            tts: None,
            token2wav_dir: None,
            generate_audio: false,
            device: DeviceRequest::Automatic,
            context_tokens: 8192,
            weight_bound: None,
            kernel_cache: None,
            system_prompt: None,
            system_audio: None,
            tools: Vec::new(),
            tool_serializer: ToolSerializer::MiniCpm4Xml,
            listen_speak: ListenSpeakConfig::default(),
            fsm_config: FsmConfig::default(),
            max_spoken_tokens: SPOKEN_BUDGET_FC,
            non_spoken_budget_listen: NON_SPOKEN_BUDGET_LISTEN,
            non_spoken_budget_speak: NON_SPOKEN_BUDGET_SPEAK,
        }
    }

    pub fn with_audio(mut self, path: impl Into<PathBuf>) -> Self {
        self.audio = Some(path.into());
        self
    }

    pub fn with_tts(mut self, path: impl Into<PathBuf>) -> Self {
        self.tts = Some(path.into());
        self
    }

    pub fn with_token2wav_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.token2wav_dir = Some(path.into());
        self
    }

    pub fn with_generate_audio(mut self, generate_audio: bool) -> Self {
        self.generate_audio = generate_audio;
        self
    }

    pub fn audio_component(&self) -> Option<PathBuf> {
        if let Some(path) = &self.audio {
            return Some(path.clone());
        }
        let directory = self.model.parent()?.join("audio");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(directory)
            .ok()?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "gguf")
            })
            .collect();
        paths.sort();
        paths.into_iter().next()
    }

    /// The TTS decoder GGUF: explicit, or the `tts/*tts*.gguf` component beside
    /// the model.
    pub fn tts_component(&self) -> Option<PathBuf> {
        if let Some(path) = &self.tts {
            return Some(path.clone());
        }
        let directory = self.model.parent()?.join("tts");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(directory)
            .ok()?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "gguf")
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.to_ascii_lowercase().contains("tts"))
            })
            .collect();
        paths.sort();
        paths.into_iter().next()
    }

    /// The token2wav directory: explicit, or `token2wav-gguf` beside the
    /// model when it holds all five component files.
    pub fn token2wav_directory(&self) -> Option<PathBuf> {
        if let Some(path) = &self.token2wav_dir {
            return Some(path.clone());
        }
        let directory = self.model.parent()?.join("token2wav-gguf");
        let paths = magnitude_artifacts::Token2WavPaths::from_directory(&directory);
        if paths.paths().iter().all(|path| path.is_file()) {
            Some(directory)
        } else {
            None
        }
    }

    pub fn with_device(mut self, device: DeviceRequest) -> Self {
        self.device = device;
        self
    }

    pub fn with_context_tokens(mut self, tokens: usize) -> Self {
        self.context_tokens = tokens;
        self
    }

    pub fn with_weight_bound(mut self, bound: WeightBound) -> Self {
        self.weight_bound = Some(bound);
        self
    }

    pub fn with_kernel_cache(mut self, path: impl Into<PathBuf>) -> Self {
        self.kernel_cache = Some(path.into());
        self
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    pub fn with_system_audio(mut self, pcm: Vec<f32>) -> Self {
        self.system_audio = Some(pcm);
        self
    }

    pub fn with_tools(mut self, tools: Vec<OpenAIToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_listen_speak(mut self, config: ListenSpeakConfig) -> Self {
        self.listen_speak = config;
        self
    }

    pub fn with_fsm_config(mut self, config: FsmConfig) -> Self {
        self.fsm_config = config;
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.system_audio.as_ref().is_some_and(|pcm| pcm.is_empty()) {
            return Err("system audio has no samples".into());
        }
        if let Some(audio) = &self.audio {
            if !audio.is_file() {
                return Err(format!("audio GGUF does not exist: {}", audio.display()));
            }
        }
        if let Some(tts) = &self.tts {
            if !tts.is_file() {
                return Err(format!("TTS GGUF does not exist: {}", tts.display()));
            }
        }
        if let Some(directory) = &self.token2wav_dir {
            validate_token2wav_directory(directory)?;
        }
        if self.generate_audio {
            let tts = self
                .tts_component()
                .ok_or("audio generation needs the model's TTS component")?;
            if !tts.is_file() {
                return Err(format!("TTS GGUF does not exist: {}", tts.display()));
            }
            let directory = self
                .token2wav_directory()
                .ok_or("audio generation needs the model's token2wav components")?;
            validate_token2wav_directory(&directory)?;
        }
        if self.context_tokens == 0 {
            return Err("context_tokens must be positive".into());
        }
        if self.max_spoken_tokens == 0 {
            return Err("max_spoken_tokens must be positive".into());
        }
        if self.non_spoken_budget_listen == 0 || self.non_spoken_budget_speak == 0 {
            return Err("non-spoken budgets must be positive".into());
        }
        let threshold = self.listen_speak.speak_threshold;
        if !threshold.is_finite() || threshold <= 0.0 || threshold >= 1.0 {
            return Err("speak_threshold must be within (0, 1)".into());
        }
        let scale = self.listen_speak.listen_prob_scale;
        if !scale.is_finite() || scale <= 0.0 {
            return Err("listen_prob_scale must be positive and finite".into());
        }
        if self.listen_speak.listen_top_k == Some(0) {
            return Err("listen_top_k must be at least 1".into());
        }
        Ok(())
    }
}

fn validate_token2wav_directory(directory: &std::path::Path) -> Result<(), String> {
    for path in magnitude_artifacts::Token2WavPaths::from_directory(directory).paths() {
        if !path.is_file() {
            return Err(format!("token2wav GGUF does not exist: {}", path.display()));
        }
    }
    Ok(())
}

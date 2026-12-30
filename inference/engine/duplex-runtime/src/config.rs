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
    pub device: DeviceRequest,
    pub context_tokens: usize,
    pub weight_bound: Option<WeightBound>,
    pub kernel_cache: Option<PathBuf>,
    pub system_prompt: Option<String>,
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
            device: DeviceRequest::Automatic,
            context_tokens: 8192,
            weight_bound: None,
            kernel_cache: None,
            system_prompt: None,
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

    pub fn audio_component(&self) -> Option<PathBuf> {
        if let Some(path) = &self.audio {
            return Some(path.clone());
        }
        let directory = self.model.parent()?.join("audio");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(directory)
            .ok()?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "gguf"))
            .collect();
        paths.sort();
        paths.into_iter().next()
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
        if let Some(audio) = &self.audio {
            if !audio.is_file() {
                return Err(format!("audio GGUF does not exist: {}", audio.display()));
            }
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

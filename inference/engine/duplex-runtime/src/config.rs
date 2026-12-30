use magnitude_duplex::{
    FsmConfig, ListenSpeakConfig, OpenAIToolDefinition, ToolSerializer, NON_SPOKEN_BUDGET_LISTEN,
    NON_SPOKEN_BUDGET_SPEAK, SPOKEN_BUDGET_FC,
};
use magnitude_executor::{platform::DeviceRequest, WeightBound};
use magnitude_token2wav::T2WPolicy;
use magnitude_tts::SamplingParams;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct DuplexRuntimeConfig {
    pub model: PathBuf,
    pub device: DeviceRequest,
    pub context_tokens: usize,
    pub weight_bound: Option<WeightBound>,
    pub kernel_cache: Option<PathBuf>,
    pub system_prompt: Option<String>,
    pub tools: Vec<OpenAIToolDefinition>,
    pub tool_serializer: ToolSerializer,
    pub audio_encoder: Option<PathBuf>,
    pub tts: Option<PathBuf>,
    pub tts_projector: Option<PathBuf>,
    pub token2wav_dir: Option<PathBuf>,
    pub listen_speak: ListenSpeakConfig,
    pub fsm_config: FsmConfig,
    pub max_spoken_tokens: usize,
    pub non_spoken_budget_listen: usize,
    pub non_spoken_budget_speak: usize,
    pub audio_out: bool,
    pub tts_sampling: SamplingParams,
    pub token2wav_policy: T2WPolicy,
}

impl DuplexRuntimeConfig {
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            device: DeviceRequest::Automatic,
            context_tokens: 8192,
            weight_bound: None,
            kernel_cache: None,
            system_prompt: None,
            tools: Vec::new(),
            tool_serializer: ToolSerializer::MiniCpm4Xml,
            audio_encoder: None,
            tts: None,
            tts_projector: None,
            token2wav_dir: None,
            listen_speak: ListenSpeakConfig::default(),
            fsm_config: FsmConfig::default(),
            max_spoken_tokens: SPOKEN_BUDGET_FC,
            non_spoken_budget_listen: NON_SPOKEN_BUDGET_LISTEN,
            non_spoken_budget_speak: NON_SPOKEN_BUDGET_SPEAK,
            audio_out: false,
            tts_sampling: SamplingParams::duplex(),
            token2wav_policy: T2WPolicy::default(),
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

    pub fn with_tools(mut self, tools: Vec<OpenAIToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_audio_encoder(mut self, path: impl Into<PathBuf>) -> Self {
        self.audio_encoder = Some(path.into());
        self
    }

    pub fn with_tts(mut self, path: impl Into<PathBuf>, projector: Option<PathBuf>) -> Self {
        self.tts = Some(path.into());
        self.tts_projector = projector;
        self
    }

    pub fn with_token2wav_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.token2wav_dir = Some(dir.into());
        self
    }

    pub fn with_audio_out(mut self, enabled: bool) -> Self {
        self.audio_out = enabled;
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
        if self.audio_out && (self.tts.is_none() || self.token2wav_dir.is_none()) {
            return Err("audio output requires both a TTS GGUF and a token2wav directory".into());
        }
        Ok(())
    }
}

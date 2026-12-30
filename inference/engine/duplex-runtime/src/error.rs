use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("configuration: {0}")]
    Config(String),
    #[error("engine: {0}")]
    Engine(String),
    #[error("domain: {0}")]
    Domain(String),
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("token: {0}")]
    Token(#[from] magnitude_duplex::TokenError),
    #[error("layout: {0}")]
    Layout(#[from] magnitude_duplex::LayoutError),
    #[error("event: {0}")]
    Event(#[from] magnitude_duplex::EventError),
    #[error("tool: {0}")]
    Tool(#[from] magnitude_duplex::ToolError),
    #[error("decision: {0}")]
    Decision(#[from] magnitude_duplex::DecisionError),
    #[error("audio encoder: {0}")]
    AudioEncoder(#[from] magnitude_audio_encoder::Error),
    #[error("tts: {0}")]
    Tts(#[from] magnitude_tts::Error),
    #[error("token2wav: {0}")]
    Token2Wav(#[from] magnitude_token2wav::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    pub fn engine(message: impl Into<String>) -> Self {
        Self::Engine(message.into())
    }

    pub fn domain(message: impl Into<String>) -> Self {
        Self::Domain(message.into())
    }

    pub fn protocol(message: impl Into<String>) -> Self {
        Self::Protocol(message.into())
    }

    pub fn tokenizer(message: impl Into<String>) -> Self {
        Self::Tokenizer(message.into())
    }

    pub fn audio_mismatch(tokens: usize, values: usize, hidden: usize) -> Self {
        Self::Config(format!(
            "audio encoder produced {tokens} tokens / {values} values, expected 10 tokens of width {hidden}"
        ))
    }
}

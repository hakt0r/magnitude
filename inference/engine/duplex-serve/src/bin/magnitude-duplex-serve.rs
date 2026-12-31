use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use magnitude_duplex_serve::config::{load_reference_audio, load_tools_file, ServerConfig};
use magnitude_duplex_serve::serve;
use magnitude_duplex_serve::ServerState;
use magnitude_executor::platform::DeviceRequest;
use magnitude_executor::WeightBound;

#[derive(Debug, Parser)]
#[command(
    name = "magnitude-duplex-serve",
    version,
    about = "Realtime WebSocket server for MiniCPM-o duplex"
)]
struct Cli {
    #[arg(long, env = "MINICPM_O_MODEL")]
    model: PathBuf,
    #[arg(long, env = "MINICPM_O_AUDIO")]
    audio: Option<PathBuf>,
    #[arg(long, env = "MINICPM_O_TTS")]
    tts: Option<PathBuf>,
    #[arg(long, env = "MINICPM_O_TOKEN2WAV_DIR")]
    token2wav_dir: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, default_value = "minicpm-o5-5-realtime")]
    served_model: String,
    #[arg(long, env = "MINICPM_O_DEVICE", default_value = "auto")]
    device: String,
    #[arg(long, env = "MINICPM_O_CONTEXT", default_value_t = 8192)]
    context_tokens: usize,
    #[arg(long, env = "MINICPM_O_KERNEL_CACHE")]
    kernel_cache: Option<PathBuf>,
    #[arg(long, help = "Weight cap in bytes")]
    weight_cap: Option<u64>,
    #[arg(long, help = "Device weight room in bytes")]
    device_room: Option<u64>,
    #[arg(long, env = "MINICPM_O_SYSTEM")]
    system_prompt: Option<String>,
    #[arg(
        long,
        env = "MINICPM_O_REF_AUDIO",
        help = "Reference-voice WAV (16 kHz mono) for the system audio segment; 'none' disables it"
    )]
    ref_audio: Option<String>,
    #[arg(long, help = "JSON array of OpenAI function tool definitions")]
    tools_file: Option<PathBuf>,
    #[arg(long, default_value_t = 900)]
    max_session_seconds: u64,
}

fn build_config(cli: Cli) -> Result<ServerConfig, String> {
    let device: DeviceRequest = cli.device.parse().map_err(
        |error: magnitude_executor::platform::DeviceRequestParseError| error.to_string(),
    )?;
    let weight_bound = match (cli.weight_cap, cli.device_room) {
        (Some(_), Some(_)) => return Err("set only one of --weight-cap and --device-room".into()),
        (Some(bytes), None) => Some(WeightBound::Cap(bytes)),
        (None, Some(bytes)) => Some(WeightBound::Room(bytes)),
        (None, None) => None,
    };
    let tools = match &cli.tools_file {
        Some(path) => load_tools_file(path)?,
        None => Vec::new(),
    };
    let mut config = ServerConfig::new(cli.model);
    config.audio = cli.audio;
    config.tts = cli.tts;
    config.token2wav_dir = cli.token2wav_dir;
    config.served_model = cli.served_model;
    config.device = device;
    config.context_tokens = cli.context_tokens;
    config.weight_bound = weight_bound;
    config.kernel_cache = cli.kernel_cache;
    config.system_prompt = cli.system_prompt;
    config.system_audio = load_reference_audio(cli.ref_audio.as_deref())?;
    config.tools = tools;
    config.max_session_seconds = cli.max_session_seconds;
    config.validate()?;
    Ok(config)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let outcome: Result<(), String> = seismic_threads::main("magnitude-duplex-serve", || {
        let cli = Cli::parse();
        let address: SocketAddr = format!("{}:{}", cli.host, cli.port)
            .parse()
            .map_err(|error| format!("invalid bind address: {error}"))?;
        let config = build_config(cli)?;
        let runtime = seismic_threads_tokio::runtime().map_err(|error| error.to_string())?;
        runtime.block_on(async move {
            let state = Arc::new(ServerState::new(config));
            let listener = tokio::net::TcpListener::bind(address)
                .await
                .map_err(|error| format!("binding {address}: {error}"))?;
            let bound = listener
                .local_addr()
                .map_err(|error| format!("reading bound address: {error}"))?;
            eprintln!(
                "magnitude-duplex-serve: listening on http://{bound} model={}",
                state.config.served_model
            );
            serve(listener, state)
                .await
                .map_err(|error| error.to_string())
        })
    });
    outcome.map_err(Into::into)
}

use std::path::PathBuf;

use magnitude_duplex_runtime::{
    write_wav_pcm16, DuplexRuntime, DuplexRuntimeConfig, InputEvent, ListenSpeakConfig,
};
use magnitude_executor::platform::DeviceRequest;

const USAGE: &str = "usage: duplex-demo [MODEL.gguf]\n\nEnvironment: MINICPM_O_MODEL, MINICPM_O_DEVICE, MINICPM_O_KERNEL_CACHE, MINICPM_O_CONTEXT,\nMINICPM_O_UNITS, MINICPM_O_SYSTEM, MINICPM_O_FORCE_LISTEN, MINICPM_O_SPEAK_THRESHOLD,\nMINICPM_O_AUDIO_GGUF, MINICPM_O_AUDIO_MODE, MINICPM_O_TTS_GGUF, MINICPM_O_TTS_PROJECTOR,\nMINICPM_O_TOKEN2WAV_DIR, MINICPM_O_AUDIO_OUT, MINICPM_O_WAV_OUT\n";

const DEFAULT_SYSTEM_PROMPT: &str = "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. In the user_audio_slot, you receive the user's speech for the current unit. When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate tool_call content, but you must not generate think content; if no additional action is needed, generate no_action. In the input_event_slot, you receive tool results or other independent event information. Unless there are other special requirements, you must follow these interaction principles: you should not speak while the user is speaking. You should begin replying to the user in the unit where the user finishes expressing their intent. If the user's intent can be answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the user's request requires a tool call to fulfill, then in that same unit you should begin generating a short filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin the tool call content in the ai_non_spoken_slot of the same unit.";

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn model_path() -> Result<PathBuf, String> {
    if let Some(arg) = std::env::args().nth(1) {
        if !arg.starts_with('-') {
            return Ok(PathBuf::from(arg));
        }
    }
    env_path("MINICPM_O_MODEL").ok_or_else(|| "set MINICPM_O_MODEL or pass the model path".into())
}

fn device() -> Result<DeviceRequest, String> {
    let value = std::env::var("MINICPM_O_DEVICE").unwrap_or_else(|_| "auto".to_owned());
    value.parse().map_err(|error| format!("{error}"))
}

fn synthetic_audio(unit: usize, samples: usize) -> Vec<f32> {
    let mode = std::env::var("MINICPM_O_AUDIO_MODE").unwrap_or_else(|_| "sine".to_owned());
    if mode == "silence" {
        return vec![0.0; samples];
    }
    let phase = unit as f32 * 0.25;
    (0..samples)
        .map(|index| {
            let t = index as f32 / 16_000.0;
            (2.0 * std::f32::consts::PI * (220.0 + 80.0 * unit as f32) * t + phase).sin() * 0.1
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args()
        .skip(1)
        .any(|arg| arg == "--help" || arg == "-h")
    {
        print!("{USAGE}");
        return Ok(());
    }
    let model = model_path()?;
    let mut config = DuplexRuntimeConfig::new(model).with_device(device()?);
    config.context_tokens = env_usize("MINICPM_O_CONTEXT", 8192);
    if let Some(cache) = env_path("MINICPM_O_KERNEL_CACHE") {
        config.kernel_cache = Some(cache);
    }
    if let Some(encoder) = env_path("MINICPM_O_AUDIO_GGUF") {
        config.audio_encoder = Some(encoder);
    }
    if let Some(tts) = env_path("MINICPM_O_TTS_GGUF") {
        config.tts = Some(tts);
        config.tts_projector = env_path("MINICPM_O_TTS_PROJECTOR");
    }
    if let Some(dir) = env_path("MINICPM_O_TOKEN2WAV_DIR") {
        config.token2wav_dir = Some(dir);
    }
    config.audio_out = std::env::var("MINICPM_O_AUDIO_OUT").is_ok_and(|value| value == "1");
    config.system_prompt = Some(
        std::env::var("MINICPM_O_SYSTEM").unwrap_or_else(|_| DEFAULT_SYSTEM_PROMPT.to_owned()),
    );
    let force_listen = std::env::var("MINICPM_O_FORCE_LISTEN")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(0);
    if force_listen > 0 {
        config.listen_speak = ListenSpeakConfig {
            force_listen_count: force_listen,
            ..config.listen_speak
        };
    }
    if let Ok(speak) = std::env::var("MINICPM_O_SPEAK_THRESHOLD") {
        if let Ok(threshold) = speak.parse::<f32>() {
            config.listen_speak = ListenSpeakConfig {
                speak_threshold: threshold,
                ..config.listen_speak
            };
        }
    }
    let units = env_usize("MINICPM_O_UNITS", 1);
    let mut runtime = DuplexRuntime::open(config)?;
    let has_audio = std::env::var_os("MINICPM_O_AUDIO_GGUF").is_some();
    let mut all_audio = Vec::new();
    let events: Vec<InputEvent> = Vec::new();
    for unit_index in 0..units {
        let samples = if unit_index == 0 { 16_480 } else { 16_000 };
        let chunk = has_audio.then(|| synthetic_audio(unit_index, samples));
        let result = runtime.process_unit(chunk.as_deref(), events.clone())?;
        println!(
            "unit {}: listen={} speaking={} decision={:?} p_speak={:?} text={:?} terminator={:?} tool_calls={} audio_tokens={} pcm_samples={}",
            result.unit_index,
            result.is_listen,
            result.is_speaking,
            result.ls_decision,
            result.p_speak,
            result.spoken_text,
            result.non_spoken_terminator,
            result.tool_calls.len(),
            result.audio_tokens,
            result.audio.len()
        );
        for call in &result.tool_calls {
            println!(
                "  tool_call name={:?} args={:?} error={:?}",
                call.name, call.arguments, call.error
            );
        }
        if !result.think_text.is_empty() {
            println!("  think={:?}", result.think_text);
        }
        all_audio.extend_from_slice(&result.audio);
    }
    if let Some(path) = env_path("MINICPM_O_WAV_OUT") {
        if !all_audio.is_empty() {
            write_wav_pcm16(&path, &all_audio, 24_000)?;
            println!("wrote {} samples to {}", all_audio.len(), path.display());
        }
    }
    runtime.close()?;
    Ok(())
}

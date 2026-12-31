#![allow(dead_code)]
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use magnitude_duplex::SafeToolCall;
use magnitude_duplex_runtime::{DuplexRuntimeConfig, InputEvent, UnitResult, UnitTimings};
use magnitude_duplex_serve::session::{SessionBackend, SessionFactory};
use magnitude_duplex_serve::{ServerConfig, ServerState};
use serde_json::{json, Map, Value};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

pub type Client = WebSocketStream<MaybeTlsStream<TcpStream>>;

#[derive(Debug, Clone)]
pub struct Recorded {
    pub events: Vec<InputEvent>,
    pub samples: usize,
}

pub struct StubBackend {
    units: usize,
    recorded: Arc<Mutex<Vec<Recorded>>>,
}

impl SessionBackend for StubBackend {
    fn process_unit(
        &mut self,
        pcm: Option<&[f32]>,
        events: Vec<InputEvent>,
    ) -> Result<UnitResult, String> {
        let samples = pcm.map_or(0, <[f32]>::len);
        self.recorded
            .lock()
            .unwrap()
            .push(Recorded { events, samples });
        let unit_index = self.units;
        self.units += 1;
        Ok(if unit_index == 0 {
            first_unit()
        } else {
            listen_unit(unit_index)
        })
    }

    fn close(&mut self) -> Result<(), String> {
        Ok(())
    }
}

pub fn timings() -> UnitTimings {
    UnitTimings {
        audio_ms: 1.0,
        llm_ms: 2.0,
        tts_ms: 3.0,
        token2wav_ms: 4.0,
        t2w_encoder_ms: 0.0,
        t2w_flow_ms: 0.0,
        t2w_hift_ms: 0.0,
        total_ms: 10.0,
    }
}

pub fn first_unit() -> UnitResult {
    let mut arguments = Map::new();
    arguments.insert("city".into(), Value::String("Berlin".into()));
    UnitResult {
        unit_index: 0,
        is_listen: false,
        is_speaking: true,
        p_speak: Some(0.9),
        ls_decision: Some("binary_speak".into()),
        spoken_text: "Hello, let me check.".into(),
        spoken_terminator: Some("spoken_turn_eos".into()),
        spoken_token_ids: vec![1],
        non_spoken_token_ids: vec![2],
        non_spoken_terminator: Some("no_action".into()),
        think_text: "checking".into(),
        tool_calls: vec![SafeToolCall {
            wire: "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\"}}".into(),
            name: Some("get_weather".into()),
            arguments: Some(arguments),
            error: None,
        }],
        spans: Vec::new(),
        spoken_entries: Vec::new(),
        audio: vec![0.25, -0.25],
        audio_tokens: 1,
        position_after: 10,
        timings: timings(),
    }
}

pub fn listen_unit(unit_index: usize) -> UnitResult {
    UnitResult {
        unit_index,
        is_listen: true,
        is_speaking: false,
        p_speak: Some(0.1),
        ls_decision: Some("binary_listen".into()),
        spoken_text: String::new(),
        spoken_terminator: Some("listen".into()),
        spoken_token_ids: vec![1],
        non_spoken_token_ids: vec![2],
        non_spoken_terminator: Some("no_action".into()),
        think_text: String::new(),
        tool_calls: Vec::new(),
        spans: Vec::new(),
        spoken_entries: Vec::new(),
        audio: Vec::new(),
        audio_tokens: 0,
        position_after: 20,
        timings: timings(),
    }
}

pub fn stub_state(recorded: Arc<Mutex<Vec<Recorded>>>) -> Arc<ServerState> {
    let factory: SessionFactory = Arc::new(move |_config: &DuplexRuntimeConfig| {
        Ok(Box::new(StubBackend {
            units: 0,
            recorded: recorded.clone(),
        }) as Box<dyn SessionBackend>)
    });
    let mut config = ServerConfig::new("stub.gguf");
    config.max_session_seconds = 60;
    Arc::new(ServerState::with_factory(config, factory))
}

pub fn weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
            },
        },
    })
}

pub async fn recv_json(ws: &mut Client) -> Option<Value> {
    loop {
        let message = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .ok()?
            .and_then(Result::ok)?;
        match message {
            WsMessage::Text(text) => return serde_json::from_str(&text).ok(),
            WsMessage::Close(_) => return None,
            _ => continue,
        }
    }
}

pub async fn expect_silence(ws: &mut Client, ms: u64) {
    let waited = tokio::time::timeout(Duration::from_millis(ms), ws.next()).await;
    let quiet = matches!(
        waited,
        Err(_) | Ok(None) | Ok(Some(Ok(WsMessage::Ping(_)))) | Ok(Some(Ok(WsMessage::Pong(_))))
    );
    assert!(quiet, "unexpected message before a unit completed");
}

pub async fn send_json(ws: &mut Client, value: Value) {
    ws.send(WsMessage::Text(value.to_string().into()))
        .await
        .unwrap();
}

pub async fn init_session(ws: &mut Client) {
    let queue = recv_json(ws).await.unwrap();
    assert_eq!(queue["type"], "session.queue_done");
    send_json(
        ws,
        json!({
            "type": "session.init",
            "payload": {
                "system_prompt": "You are a duplex test assistant.",
                "tools": [weather_tool()],
            },
        }),
    )
    .await;
    let created = recv_json(ws).await.unwrap();
    assert_eq!(created["type"], "session.created");
    assert_eq!(created["model"], "minicpm-o5-5-realtime");
    assert_eq!(
        created["config"]["tools"][0]["function"]["name"],
        "get_weather"
    );
}

pub async fn collect_until_committed(ws: &mut Client) -> Vec<Value> {
    let mut events = Vec::new();
    loop {
        let event = recv_json(ws).await.expect("event stream ended early");
        let kind = event["type"].as_str().unwrap_or_default().to_owned();
        events.push(event);
        if kind == "response.unit.committed" {
            return events;
        }
    }
}

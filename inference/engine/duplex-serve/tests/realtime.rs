mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use futures_util::StreamExt;
use http_body_util::BodyExt;
use magnitude_duplex_runtime::InputEvent;
use magnitude_duplex_serve::audio::{encode_f32_base64, FIRST_UNIT_SAMPLES, UNIT_SAMPLES};
use magnitude_duplex_serve::router;
use serde_json::{json, Value};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tower::ServiceExt;

use common::*;

#[test]
fn health_and_models_routes() {
    let runtime = seismic_threads_tokio::runtime().unwrap();
    runtime.block_on(async {
        let state = stub_state(Arc::new(Mutex::new(Vec::new())));
        let app = router(state);
        let response = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let health: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["active_sessions"], 0);
        assert_eq!(health["max_active_sessions"], 1);

        let response = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let models: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(models["data"][0]["id"], "minicpm-o5-5-realtime");
    });
}

#[test]
fn realtime_websocket_session_lifecycle_and_events() {
    let runtime = seismic_threads_tokio::runtime().unwrap();
    runtime.block_on(Box::pin(async {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let state = stub_state(recorded.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(magnitude_duplex_serve::serve(listener, state));

        let mut ws = connect_async(format!(
            "ws://{address}/v1/realtime?model=minicpm-o5-5-realtime"
        ))
        .await
        .unwrap()
        .0;
        init_session(&mut ws).await;

        let first_half = encode_f32_base64(&vec![0.05f32; 10_000]);
        send_json(
            &mut ws,
            json!({
                "type": "input.append",
                "input": { "input_id": "u1", "audio_base64": first_half },
            }),
        )
        .await;
        expect_silence(&mut ws, 200).await;

        let remainder = encode_f32_base64(&vec![0.05f32; FIRST_UNIT_SAMPLES - 10_000]);
        send_json(
            &mut ws,
            json!({
                "type": "input.append",
                "input": { "input_id": "u1b", "audio_base64": remainder },
            }),
        )
        .await;
        let events = collect_until_committed(&mut ws).await;
        let types: Vec<&str> = events
            .iter()
            .map(|event| event["type"].as_str().unwrap_or_default())
            .collect();
        assert_eq!(types.first(), Some(&"response.unit.started"));
        for wanted in [
            "response.think.begin",
            "response.think.delta",
            "response.think.end",
            "response.tool_call.begin",
            "response.tool_call.delta",
            "response.tool_call.done",
            "response.spoken.delta",
            "response.spoken.end",
            "response.output.delta",
            "response.non_spoken.end",
            "response.unit.committed",
        ] {
            assert!(types.contains(&wanted), "missing event {wanted}: {types:?}");
        }
        assert_eq!(events[0]["has_audio"], true);
        let done = events
            .iter()
            .find(|event| event["type"] == "response.tool_call.done")
            .unwrap();
        let call_id = done["tool_call_id"].as_str().unwrap().to_owned();
        assert_eq!(done["name"], "get_weather");
        assert_eq!(done["arguments"]["city"], "Berlin");
        let audio = events
            .iter()
            .find(|event| event["type"] == "response.output.delta")
            .unwrap();
        assert_eq!(audio["kind"], "audio");
        assert_eq!(audio["sample_rate"], 24_000);
        assert_eq!(audio["samples"], 3);
        let committed = events.last().unwrap();
        assert_eq!(committed["unit"], 0);
        assert_eq!(committed["text"], "Hello, let me check.");
        assert_eq!(committed["timings"]["total_ms"], 10.0);
        assert_eq!(committed["audio_samples"], 3);
        assert_eq!(committed["tool_calls"][0]["tool_call_id"], call_id);

        let first_record = recorded.lock().unwrap()[0].clone();
        assert_eq!(first_record.pcm, Some(FIRST_UNIT_SAMPLES));

        send_json(
            &mut ws,
            json!({
                "type": "input.tool_result",
                "tool_call_id": call_id,
                "content": { "weather": "Sunny, 24C" },
            }),
        )
        .await;
        send_json(
            &mut ws,
            json!({
                "type": "input.append",
                "input": { "input_id": "u2" },
            }),
        )
        .await;
        let events = collect_until_committed(&mut ws).await;
        assert_eq!(events[0]["type"], "response.unit.started");
        assert_eq!(events[0]["has_audio"], false);
        assert_eq!(events[0]["tool_events"][0]["tool_call_id"], call_id);
        assert_eq!(events[0]["tool_events"][0]["type"], "tool_response");
        let committed = events.last().unwrap();
        assert_eq!(committed["unit"], 1);
        assert_eq!(committed["is_listen"], true);
        assert_eq!(committed["decision"], "binary_listen");

        let second_record = recorded.lock().unwrap()[1].clone();
        assert_eq!(second_record.pcm, None);
        assert_eq!(
            second_record.events[0],
            InputEvent::ToolResponse {
                call_id: call_id.clone(),
                content: "{\"weather\": \"Sunny, 24C\"}".into(),
            }
        );

        let mut active = ws;
        send_json(&mut active, json!({ "type": "session.close" })).await;
        let closed = recv_json(&mut active).await.unwrap();
        assert_eq!(closed["type"], "session.closed");
        assert_eq!(closed["reason"], "client_closed");
        loop {
            match tokio::time::timeout(Duration::from_secs(5), active.next()).await {
                Ok(Some(Ok(WsMessage::Close(_)))) | Ok(None) | Err(_) => break,
                Ok(Some(Ok(_))) => continue,
                Ok(Some(Err(_))) => break,
            }
        }

        server.abort();
    }));
}

#[test]
fn multi_unit_append_emits_each_unit_with_events_on_the_first() {
    let runtime = seismic_threads_tokio::runtime().unwrap();
    runtime.block_on(Box::pin(async {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let state = stub_state(recorded.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(magnitude_duplex_serve::serve(listener, state));
        let mut ws = connect_async(format!("ws://{address}/v1/realtime"))
            .await
            .unwrap()
            .0;
        init_session(&mut ws).await;

        let audio = encode_f32_base64(&vec![0.0f32; FIRST_UNIT_SAMPLES + UNIT_SAMPLES]);
        send_json(
            &mut ws,
            json!({
                "type": "input.append",
                "input": {
                    "input_id": "multi",
                    "audio_base64": audio,
                    "event": { "type": "standalone_event", "content": "note" },
                },
            }),
        )
        .await;
        let first = collect_until_committed(&mut ws).await;
        let second = collect_until_committed(&mut ws).await;
        assert_eq!(first[0]["type"], "response.unit.started");
        assert_eq!(first[0]["unit"], 0);
        assert_eq!(first[0]["standalone_events"].as_array().unwrap().len(), 1);
        assert_eq!(first.last().unwrap()["type"], "response.unit.committed");
        assert_eq!(first.last().unwrap()["unit"], 0);
        assert_eq!(second[0]["type"], "response.unit.started");
        assert_eq!(second[0]["unit"], 1);
        assert_eq!(second[0]["standalone_events"].as_array().unwrap().len(), 0);
        assert_eq!(second.last().unwrap()["type"], "response.unit.committed");
        assert_eq!(second.last().unwrap()["unit"], 1);
        let lengths: Vec<_> = recorded
            .lock()
            .unwrap()
            .iter()
            .map(|entry| entry.pcm)
            .collect();
        assert_eq!(lengths, vec![Some(FIRST_UNIT_SAMPLES), Some(UNIT_SAMPLES)]);

        send_json(&mut ws, json!({ "type": "session.close" })).await;
        let closed = recv_json(&mut ws).await.unwrap();
        assert_eq!(closed["type"], "session.closed");
        server.abort();
    }));
}

#[test]
fn busy_and_bad_init_and_reconnect() {
    let runtime = seismic_threads_tokio::runtime().unwrap();
    runtime.block_on(Box::pin(async {
        let state = stub_state(Arc::new(Mutex::new(Vec::new())));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(magnitude_duplex_serve::serve(listener, state));
        bad_init_closes(address).await;
        Box::pin(bad_fc_duplex_closes(address)).await;
        let mut first = connect_async(format!("ws://{address}/v1/realtime"))
            .await
            .unwrap()
            .0;
        init_session(&mut first).await;
        busy_second_closes(address).await;
        close_and_wait(&mut first).await;
        reconnect_after_close(address).await;
        server.abort();
    }));
}

async fn bad_init_closes(address: std::net::SocketAddr) {
    let mut ws = connect_async(format!("ws://{address}/v1/realtime"))
        .await
        .unwrap()
        .0;
    let queue = recv_json(&mut ws).await.unwrap();
    assert_eq!(queue["type"], "session.queue_done");
    send_json(&mut ws, json!({ "type": "input.append" })).await;
    let error = recv_json(&mut ws).await.unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["code"], "invalid_request");
    assert_eq!(close_code_of(&mut ws).await, Some(1008));
}

async fn bad_fc_duplex_closes(address: std::net::SocketAddr) {
    let mut ws = connect_async(format!("ws://{address}/v1/realtime"))
        .await
        .unwrap()
        .0;
    let queue = recv_json(&mut ws).await.unwrap();
    assert_eq!(queue["type"], "session.queue_done");
    send_json(
        &mut ws,
        json!({
            "type": "session.init",
            "payload": { "fc_duplex": false },
        }),
    )
    .await;
    let error = recv_json(&mut ws).await.unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["code"], "invalid_request");
    assert_eq!(close_code_of(&mut ws).await, Some(1008));
}

async fn busy_second_closes(address: std::net::SocketAddr) {
    let mut ws = connect_async(format!("ws://{address}/v1/realtime"))
        .await
        .unwrap()
        .0;
    let queue = recv_json(&mut ws).await.unwrap();
    assert_eq!(queue["type"], "session.queue_done");
    send_json(
        &mut ws,
        json!({
            "type": "session.init",
            "payload": { "generate_audio": false },
        }),
    )
    .await;
    let error = recv_json(&mut ws).await.unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["code"], "worker_busy");
    assert_eq!(close_code_of(&mut ws).await, Some(1013));
}

async fn close_and_wait(ws: &mut Client) {
    send_json(ws, json!({ "type": "session.close" })).await;
    let closed = recv_json(ws).await.unwrap();
    assert_eq!(closed["type"], "session.closed");
    let _ = close_code_of(ws).await;
}

async fn reconnect_after_close(address: std::net::SocketAddr) {
    let mut ws = connect_async(format!("ws://{address}/v1/realtime"))
        .await
        .unwrap()
        .0;
    init_session(&mut ws).await;
    send_json(&mut ws, json!({ "type": "session.close" })).await;
    let closed = recv_json(&mut ws).await.unwrap();
    assert_eq!(closed["type"], "session.closed");
}

async fn close_code_of(ws: &mut Client) -> Option<u16> {
    while let Some(Ok(message)) = tokio::time::timeout(Duration::from_secs(5), ws.next())
        .await
        .ok()
        .flatten()
    {
        if let WsMessage::Close(Some(frame)) = message {
            return Some(u16::from(frame.code));
        }
    }
    None
}

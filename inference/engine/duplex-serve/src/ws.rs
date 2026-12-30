//! Axum WebSocket endpoint for `/v1/realtime`.
use std::sync::Arc;

use axum::extract::ws::{close_code, CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use futures_util::stream::SplitSink;
use futures_util::{SinkExt, StreamExt};
use magnitude_duplex_runtime::InputEvent;
use serde_json::Value;

use crate::audio::{decode_audio_base64, MAX_AUDIO_SAMPLES};
use crate::events;
use crate::protocol::{self, ClientMessage};
use crate::session::{SessionHandle, SessionLimits, UnitReport, MAX_PENDING_EVENTS};
use crate::ServerState;

pub const MAX_MESSAGE_BYTES: usize = 8 * 1024 * 1024;

pub async fn realtime_ws(
    upgrade: WebSocketUpgrade,
    State(state): State<Arc<ServerState>>,
) -> Response {
    upgrade
        .protocols(["map.realtime"])
        .max_message_size(MAX_MESSAGE_BYTES)
        .max_frame_size(MAX_MESSAGE_BYTES)
        .on_upgrade(move |socket| handle_socket(socket, state))
}

enum Flow {
    Continue,
    Close,
}

struct WsSession {
    handle: SessionHandle,
    _slot: crate::ActiveSlot,
    pending: Vec<InputEvent>,
}

impl WsSession {
    async fn shutdown(self) {
        self.handle.shutdown().await;
    }
}

async fn handle_socket(socket: WebSocket, state: Arc<ServerState>) {
    let (mut sink, mut stream) = socket.split();
    if !send_value(&mut sink, events::queue_done()).await {
        return;
    }
    let mut session: Option<WsSession> = None;
    loop {
        let message = match stream.next().await {
            Some(Ok(message)) => message,
            Some(Err(_)) | None => break,
        };
        let flow = match message {
            Message::Text(text) => handle_text(&mut session, &state, &mut sink, &text).await,
            Message::Close(_) => break,
            Message::Binary(_) => {
                let event =
                    events::error_event("invalid_request", "binary frames are not supported");
                if send_value(&mut sink, event).await {
                    Flow::Continue
                } else {
                    Flow::Close
                }
            }
            Message::Ping(_) | Message::Pong(_) => Flow::Continue,
        };
        if matches!(flow, Flow::Close) {
            break;
        }
    }
    if let Some(session) = session.take() {
        session.shutdown().await;
    }
}

async fn handle_text(
    session: &mut Option<WsSession>,
    state: &Arc<ServerState>,
    sink: &mut SplitSink<WebSocket, Message>,
    text: &str,
) -> Flow {
    if text.len() > MAX_MESSAGE_BYTES {
        return send_error(sink, "invalid_request", "message exceeds the size limit").await;
    }
    let value: Value = match serde_json::from_str(text) {
        Ok(value) => value,
        Err(error) => {
            return send_error(sink, "invalid_request", &format!("invalid JSON: {error}")).await;
        }
    };
    let message = match protocol::parse_client_message(value) {
        Ok(message) => message,
        Err(error) => return send_error(sink, "invalid_request", &error.to_string()).await,
    };
    match session {
        None => handle_uninitialized(session, state, sink, message).await,
        Some(active) => handle_active(active, sink, message).await,
    }
}

async fn handle_uninitialized(
    session: &mut Option<WsSession>,
    state: &Arc<ServerState>,
    sink: &mut SplitSink<WebSocket, Message>,
    message: ClientMessage,
) -> Flow {
    let ClientMessage::SessionInit(init) = message else {
        let _ = send_value(
            sink,
            events::error_event("invalid_request", "expected session.init"),
        )
        .await;
        close_socket(sink, close_code::POLICY, "expected session.init").await;
        return Flow::Close;
    };
    match open_session(state, sink, init).await {
        Ok(active) => {
            *session = Some(active);
            Flow::Continue
        }
        Err(failure) => {
            let _ = send_value(sink, events::error_event(failure.code(), &failure.message)).await;
            close_socket(sink, failure.close_code(), failure.reason()).await;
            Flow::Close
        }
    }
}

struct InitFailure {
    kind: &'static str,
    message: String,
}

impl InitFailure {
    fn code(&self) -> &'static str {
        self.kind
    }

    fn close_code(&self) -> u16 {
        match self.kind {
            "worker_busy" => 1013,
            "invalid_request" => close_code::POLICY,
            _ => 1011,
        }
    }

    fn reason(&self) -> &'static str {
        match self.kind {
            "worker_busy" => "worker_busy",
            "invalid_request" => "invalid_request",
            _ => "internal_error",
        }
    }
}

async fn open_session(
    state: &Arc<ServerState>,
    sink: &mut SplitSink<WebSocket, Message>,
    init: protocol::SessionInit,
) -> Result<WsSession, InitFailure> {
    let Some(slot) = state.try_acquire() else {
        return Err(InitFailure {
            kind: "worker_busy",
            message: "an active session already owns the model".into(),
        });
    };
    let runtime_config = match state.config.runtime_config(&init) {
        Ok(config) => config,
        Err(message) => {
            drop(slot);
            return Err(InitFailure {
                kind: "invalid_request",
                message,
            });
        }
    };
    let session_id = state.next_session_id();
    let created = {
        let summary = crate::config::session_summary(&runtime_config, init.language.as_deref());
        events::session_created(&session_id, &state.config.served_model, &summary)
    };
    let limits = SessionLimits {
        max_session_seconds: state.config.max_session_seconds,
    };
    let handle = match SessionHandle::start(state.factory.clone(), runtime_config, limits).await {
        Ok(handle) => handle,
        Err(message) => {
            drop(slot);
            return Err(InitFailure {
                kind: "internal_error",
                message,
            });
        }
    };
    if !send_value(sink, created).await {
        let _ = handle.shutdown().await;
        drop(slot);
        return Err(InitFailure {
            kind: "internal_error",
            message: "client disconnected during session creation".into(),
        });
    }
    Ok(WsSession {
        handle,
        _slot: slot,
        pending: Vec::new(),
    })
}

async fn handle_active(
    active: &mut WsSession,
    sink: &mut SplitSink<WebSocket, Message>,
    message: ClientMessage,
) -> Flow {
    match message {
        ClientMessage::SessionInit(_) => {
            send_error(sink, "invalid_request", "session is already initialized").await
        }
        ClientMessage::SessionClose => {
            let _ = send_value(sink, events::session_closed("client_closed")).await;
            Flow::Close
        }
        ClientMessage::ToolResult(event) | ClientMessage::Standalone(event) => {
            if active.pending.len() >= MAX_PENDING_EVENTS {
                return send_error(sink, "invalid_request", "too many pending input events").await;
            }
            active.pending.push(event);
            Flow::Continue
        }
        ClientMessage::InputAppend(append) => handle_append(active, sink, append).await,
    }
}

async fn handle_append(
    active: &mut WsSession,
    sink: &mut SplitSink<WebSocket, Message>,
    append: protocol::InputAppend,
) -> Flow {
    if active.pending.len() + append.events.len() > MAX_PENDING_EVENTS {
        return send_error(sink, "invalid_request", "too many pending input events").await;
    }
    let pcm = match decode_append_audio(append.audio_base64.as_deref(), sink).await {
        Ok(pcm) => pcm,
        Err(flow) => return flow,
    };
    let mut events = std::mem::take(&mut active.pending);
    events.extend(append.events);
    let mut reports = match active.handle.unit(pcm, events).await {
        Ok(reports) => reports,
        Err(error) => return fail_session(active, sink, &error).await,
    };
    loop {
        let report = match reports.recv().await {
            Some(Ok(report)) => report,
            Some(Err(error)) => return fail_session(active, sink, &error).await,
            None => return fail_session(active, sink, "session worker ended unexpectedly").await,
        };
        match deliver_report(sink, report).await {
            ReportFlow::Continue => {}
            ReportFlow::Done => break,
            ReportFlow::Close => return Flow::Close,
        }
    }
    Flow::Continue
}

async fn decode_append_audio(
    audio_base64: Option<&str>,
    sink: &mut SplitSink<WebSocket, Message>,
) -> Result<Option<Vec<f32>>, Flow> {
    let Some(encoded) = audio_base64 else {
        return Ok(None);
    };
    match decode_audio_base64(encoded) {
        Ok(samples) if samples.len() > MAX_AUDIO_SAMPLES => {
            let event = events::error_event("invalid_request", "audio chunk exceeds 60 seconds");
            let _ = send_value(sink, event).await;
            Err(Flow::Continue)
        }
        Ok(samples) if samples.is_empty() => Ok(None),
        Ok(samples) => Ok(Some(samples)),
        Err(error) => {
            let event = events::error_event("invalid_request", &error.to_string());
            let _ = send_value(sink, event).await;
            Err(Flow::Continue)
        }
    }
}

enum ReportFlow {
    Continue,
    Done,
    Close,
}

async fn deliver_report(
    sink: &mut SplitSink<WebSocket, Message>,
    report: UnitReport,
) -> ReportFlow {
    match report {
        UnitReport::Started {
            unit,
            has_audio,
            events,
        } => {
            let event = events::unit_started(unit, has_audio, &events);
            report_send(sink, event).await
        }
        UnitReport::Finished(result) => {
            for event in events::unit_finished_events(result.unit_index, &result) {
                if matches!(report_send(sink, event).await, ReportFlow::Close) {
                    return ReportFlow::Close;
                }
            }
            ReportFlow::Continue
        }
        UnitReport::Done => ReportFlow::Done,
    }
}

async fn report_send(sink: &mut SplitSink<WebSocket, Message>, value: Value) -> ReportFlow {
    if send_value(sink, value).await {
        ReportFlow::Continue
    } else {
        ReportFlow::Close
    }
}

async fn fail_session(
    _active: &mut WsSession,
    sink: &mut SplitSink<WebSocket, Message>,
    message: &str,
) -> Flow {
    let _ = send_value(sink, events::error_event("internal_error", message)).await;
    let _ = send_value(sink, events::session_closed("error")).await;
    close_socket(sink, 1011u16, "session_error").await;
    Flow::Close
}

async fn send_error(sink: &mut SplitSink<WebSocket, Message>, code: &str, message: &str) -> Flow {
    send_or_close(sink, events::error_event(code, message)).await
}

async fn send_or_close(sink: &mut SplitSink<WebSocket, Message>, value: Value) -> Flow {
    if send_value(sink, value).await {
        Flow::Continue
    } else {
        Flow::Close
    }
}

async fn send_value(sink: &mut SplitSink<WebSocket, Message>, value: Value) -> bool {
    sink.send(Message::Text(value.to_string().into()))
        .await
        .is_ok()
}

async fn close_socket(sink: &mut SplitSink<WebSocket, Message>, code: u16, reason: &'static str) {
    let _ = sink
        .send(Message::Close(Some(CloseFrame {
            code,
            reason: reason.into(),
        })))
        .await;
}

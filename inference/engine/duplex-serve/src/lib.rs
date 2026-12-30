//! Realtime WebSocket transport for the MiniCPM-o duplex runtime.
pub mod audio;
pub mod config;
pub mod events;
pub mod protocol;
pub mod session;

mod ws;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};

pub use crate::config::ServerConfig;
use crate::session::{native_factory, SessionFactory};

pub struct ServerState {
    pub config: ServerConfig,
    pub factory: SessionFactory,
    active: AtomicBool,
    sessions: AtomicU64,
    started: Instant,
}

impl ServerState {
    pub fn new(config: ServerConfig) -> Self {
        Self::with_factory(config, native_factory())
    }

    pub fn with_factory(config: ServerConfig, factory: SessionFactory) -> Self {
        Self {
            config,
            factory,
            active: AtomicBool::new(false),
            sessions: AtomicU64::new(0),
            started: Instant::now(),
        }
    }

    pub fn try_acquire(self: &Arc<Self>) -> Option<ActiveSlot> {
        self.active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ActiveSlot(self.clone()))
    }

    pub fn active_sessions(&self) -> usize {
        usize::from(self.active.load(Ordering::Acquire))
    }

    pub(crate) fn next_session_id(&self) -> String {
        format!(
            "sess-{}-{}",
            std::process::id(),
            self.sessions.fetch_add(1, Ordering::Relaxed)
        )
    }
}

pub struct ActiveSlot(Arc<ServerState>);

impl Drop for ActiveSlot {
    fn drop(&mut self) {
        self.0.active.store(false, Ordering::Release);
    }
}

pub fn router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/realtime", get(ws::realtime_ws))
        .with_state(state)
}

async fn health(State(state): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.config.served_model,
        "active_sessions": state.active_sessions(),
        "max_active_sessions": 1,
        "max_session_seconds": state.config.max_session_seconds,
        "uptime_seconds": state.started.elapsed().as_secs(),
    }))
}

async fn models(State(state): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.config.served_model,
            "object": "model",
            "created": 0,
            "owned_by": "magnitude",
        }],
    }))
}

pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<ServerState>,
) -> std::io::Result<()> {
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

//! Session worker: owns the non-`Send` duplex runtime on a dedicated thread and
//! exchanges plain data with the Tokio connection task over bounded channels.
use std::sync::Arc;
use std::time::Instant;

use magnitude_duplex_runtime::{DuplexRuntime, DuplexRuntimeConfig, InputEvent, UnitResult};
use tokio::sync::{mpsc, oneshot};

use crate::audio::PcmFramer;

const COMMAND_QUEUE: usize = 8;
const REPORT_QUEUE: usize = 64;
const WORKER_NAME: &str = "duplex-session";
pub const MAX_PENDING_EVENTS: usize = 1024;

pub trait SessionBackend {
    fn process_unit(
        &mut self,
        pcm: Option<&[f32]>,
        events: Vec<InputEvent>,
    ) -> Result<UnitResult, String>;

    fn close(&mut self) -> Result<(), String>;
}

pub type SessionFactory =
    Arc<dyn Fn(&DuplexRuntimeConfig) -> Result<Box<dyn SessionBackend>, String> + Send + Sync>;

struct NativeBackend {
    runtime: DuplexRuntime,
}

impl SessionBackend for NativeBackend {
    fn process_unit(
        &mut self,
        pcm: Option<&[f32]>,
        events: Vec<InputEvent>,
    ) -> Result<UnitResult, String> {
        self.runtime
            .process_unit(pcm, events)
            .map_err(|error| error.to_string())
    }

    fn close(&mut self) -> Result<(), String> {
        self.runtime.close().map_err(|error| error.to_string())
    }
}

pub fn native_factory() -> SessionFactory {
    Arc::new(|config| {
        let runtime = DuplexRuntime::open(config.clone()).map_err(|error| error.to_string())?;
        Ok(Box::new(NativeBackend { runtime }))
    })
}

#[derive(Clone, Copy, Debug)]
pub struct SessionLimits {
    pub max_session_seconds: u64,
}

impl Default for SessionLimits {
    fn default() -> Self {
        Self {
            max_session_seconds: 900,
        }
    }
}

pub enum UnitReport {
    Started {
        unit: usize,
        has_audio: bool,
        events: Vec<InputEvent>,
    },
    Finished(Box<UnitResult>),
    Done,
}

enum Command {
    Unit {
        pcm: Option<Vec<f32>>,
        events: Vec<InputEvent>,
        reports: mpsc::Sender<Result<UnitReport, String>>,
    },
    Close {
        reply: oneshot::Sender<Result<(), String>>,
    },
}

pub struct SessionHandle {
    commands: mpsc::Sender<Command>,
    join: Option<std::thread::JoinHandle<()>>,
    closed: bool,
}

impl SessionHandle {
    pub async fn start(
        factory: SessionFactory,
        config: DuplexRuntimeConfig,
        limits: SessionLimits,
    ) -> Result<Self, String> {
        let (commands, command_rx) = mpsc::channel(COMMAND_QUEUE);
        let (ready_tx, ready_rx) = oneshot::channel();
        let join = seismic_threads::spawn(WORKER_NAME, move || {
            worker_main(factory, config, limits, command_rx, ready_tx);
        })
        .map_err(|error| format!("starting the session worker thread: {error}"))?;
        match ready_rx.await {
            Ok(Ok(())) => Ok(Self {
                commands,
                join: Some(join),
                closed: false,
            }),
            Ok(Err(error)) => {
                let _ = tokio::task::spawn_blocking(move || join.join()).await;
                Err(error)
            }
            Err(_) => {
                let _ = tokio::task::spawn_blocking(move || join.join()).await;
                Err("session worker exited before opening the runtime".into())
            }
        }
    }

    pub async fn unit(
        &self,
        pcm: Option<Vec<f32>>,
        events: Vec<InputEvent>,
    ) -> Result<mpsc::Receiver<Result<UnitReport, String>>, String> {
        let (reports, receiver) = mpsc::channel(REPORT_QUEUE);
        self.commands
            .send(Command::Unit {
                pcm,
                events,
                reports,
            })
            .await
            .map_err(|_| "session worker is not accepting commands".to_owned())?;
        Ok(receiver)
    }

    pub async fn close(&mut self) -> Result<(), String> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let (reply, receiver) = oneshot::channel();
        if self.commands.send(Command::Close { reply }).await.is_err() {
            return Ok(());
        }
        receiver.await.unwrap_or(Ok(()))
    }

    pub async fn shutdown(mut self) {
        if !self.closed {
            let _ = self.close().await;
        }
        if let Some(join) = self.join.take() {
            let _ = tokio::task::spawn_blocking(move || join.join()).await;
        }
    }
}

fn worker_main(
    factory: SessionFactory,
    config: DuplexRuntimeConfig,
    limits: SessionLimits,
    mut command_rx: mpsc::Receiver<Command>,
    ready: oneshot::Sender<Result<(), String>>,
) {
    let mut backend = match factory(&config) {
        Ok(backend) => backend,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        let _ = backend.close();
        return;
    }
    let mut state = WorkerState {
        framer: PcmFramer::new(),
        pending_events: Vec::new(),
        unit_counter: 0,
        opened: Instant::now(),
        limits,
    };
    while let Some(command) = command_rx.blocking_recv() {
        match command {
            Command::Unit {
                pcm,
                events,
                reports,
            } => {
                let outcome = run_unit_command(&mut *backend, &mut state, pcm, events, &reports);
                match outcome {
                    Ok(()) => {
                        if reports.blocking_send(Ok(UnitReport::Done)).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = reports.blocking_send(Err(error));
                        let _ = backend.close();
                        break;
                    }
                }
            }
            Command::Close { reply } => {
                let result = backend.close();
                let _ = reply.send(result);
                break;
            }
        }
    }
}

struct WorkerState {
    framer: PcmFramer,
    pending_events: Vec<InputEvent>,
    unit_counter: usize,
    opened: Instant,
    limits: SessionLimits,
}

fn run_unit_command(
    backend: &mut dyn SessionBackend,
    state: &mut WorkerState,
    pcm: Option<Vec<f32>>,
    events: Vec<InputEvent>,
    reports: &mpsc::Sender<Result<UnitReport, String>>,
) -> Result<(), String> {
    state.pending_events.extend(events);
    if state.pending_events.len() > MAX_PENDING_EVENTS {
        return Err("too many pending input events".into());
    }
    match pcm {
        Some(samples) => {
            let units = state.framer.push(&samples);
            for unit in units {
                let unit_events = std::mem::take(&mut state.pending_events);
                run_single(backend, state, Some(&unit), unit_events, reports)?;
            }
            Ok(())
        }
        None => {
            let unit_events = std::mem::take(&mut state.pending_events);
            run_single(backend, state, None, unit_events, reports)
        }
    }
}

fn run_single(
    backend: &mut dyn SessionBackend,
    state: &mut WorkerState,
    pcm: Option<&[f32]>,
    events: Vec<InputEvent>,
    reports: &mpsc::Sender<Result<UnitReport, String>>,
) -> Result<(), String> {
    if reports.is_closed() {
        return Err("client disconnected".into());
    }
    if state.opened.elapsed().as_secs() >= state.limits.max_session_seconds {
        return Err("max_session_seconds exceeded".into());
    }
    let unit = state.unit_counter;
    let started = UnitReport::Started {
        unit,
        has_audio: pcm.is_some(),
        events: events.clone(),
    };
    reports
        .blocking_send(Ok(started))
        .map_err(|_| "client disconnected".to_owned())?;
    let result = backend.process_unit(pcm, events)?;
    state.unit_counter += 1;
    reports
        .blocking_send(Ok(UnitReport::Finished(Box::new(result))))
        .map_err(|_| "client disconnected".to_owned())?;
    Ok(())
}

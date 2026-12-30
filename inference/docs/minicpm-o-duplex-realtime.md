# MiniCPM-o 5.5 duplex realtime transport

`magnitude-duplex-serve` (`engine/duplex-serve`) is the realtime WebSocket
transport for the integrated duplex runtime (`engine/duplex-runtime`). It is a
clean subset of the MiniCPM-o realtime server protocol, implemented directly
on the in-process runtime: one persistent execution sequence and the protocol
FSM with host-side protocol decisions.

The current implementation is text/event-only. The engine audio-encoder, TTS
and token2wav model components are not integrated yet: audio input returns an
explicit `unsupported_component` error and no audio output is generated. The
goal architecture runs those components through Seismic/executor on the device
selected for the session; there is no CPU reference implementation or fake
audio fallback.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | `status`, `model`, `active_sessions`, `max_active_sessions`, `max_session_seconds`, `uptime_seconds` |
| `GET` | `/v1/models` | OpenAI-style model list with the served model id |
| `WS` | `/v1/realtime` | Realtime session (`?model=...` accepted; `map.realtime` subprotocol echoed when offered) |

On connect the server sends `{"type":"session.queue_done"}`. The first client
message must be `session.init`; anything else returns an `error` event with
`code=invalid_request` and closes with WebSocket code 1008.

## Server flags

Model paths may also be set through the `MINICPM_O_*` environment variables
shown in parentheses.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` (`MINICPM_O_MODEL`) | required | LLM GGUF |
| `--host` / `--port` | `127.0.0.1` / `8080` | bind address |
| `--served-model` | `minicpm-o5-5-realtime` | id returned by `/v1/models` and `session.created` |
| `--device` (`MINICPM_O_DEVICE`) | `auto` | `DeviceRequest`, e.g. `vulkan:00000000-0300-0000-0000-000000000000` |
| `--context-tokens` (`MINICPM_O_CONTEXT`) | `8192` | persistent sequence context budget |
| `--weight-cap` / `--device-room` | unset | `WeightBound` in bytes (set only one) |
| `--kernel-cache` (`MINICPM_O_KERNEL_CACHE`) | unset | Seismic kernel cache directory |
| `--system-prompt` (`MINICPM_O_SYSTEM`) | built-in duplex instruction prompt | default system prompt when `session.init` omits one |
| `--tools-file` | empty | JSON array of OpenAI function tool definitions used as default tools |
| `--max-session-seconds` | `900` | hard session duration limit |

## Client protocol

Messages are JSON text frames. `session.init` accepts its fields either under
`payload` (reference envelope) or at top level. `input.append` accepts its
fields under `input` or at top level.

### `session.init`

```json
{"type":"session.init","payload":{
  "fc_duplex": true,
  "system_prompt": "You are a helpful assistant.",
  "tools": [/* OpenAI function definitions */],
  "max_spoken_tokens": 24,
  "non_spoken_budget_listen": 45,
  "non_spoken_budget_speak": 25,
  "force_listen_count": 0,
  "speak_threshold": 0.3,
  "language": "en"
}}
```

* `system`, or `system_prompt` / `instructions`, accepts a string. `system` may
  also be `{"segments":[{"kind":"text","text":"..."}]}`; audio segments are
  rejected. When absent, the server default prompt is used.
* `tools` replaces the server defaults (an empty array means no tools).
* Budgets and `listen_speak` overrides are applied per session and validated.
* `fc_duplex` is accepted for compatibility and must be true (FC is the only
  supported mode). `language` is accepted and echoed in `session.created`
  config; it does not currently select a different prompt or tokenizer behavior.
* `generate_audio: true` returns `invalid_request`: the engine TTS component is
  not yet integrated.

Success sends `session.created` with `session_id`, `model`, and the effective
`config`. A second `session.init` returns an `invalid_request` error. Only one
session may own the model at a time; a concurrent init sends
`{"type":"error","error":{"code":"worker_busy",...}}` and closes with 1013.

### `input.append`

```json
{"type":"input.append","input":{
  "input_id": "u1",
  "tool_results": [/* optional events */],
  "event": {/* optional standalone/tool event */}
}}
```

Each `input.append` runs one no-audio unit immediately, carrying its events and
any pending events from earlier `input.tool_result` / `input.standalone_event`
messages. Any non-empty `audio_base64` returns
`{"type":"error","error":{"code":"unsupported_component",...}}` and no unit is
run; audio input will be wired to the engine audio-encoder component.

* Events in `tool_results` / `events` (array) and `event` / `tool_result`
  (single object) use `InputEvent::from_wire` (`tool_response`,
  `tool_started`, `standalone_event`). Events are held until the next unit is
  processed.
* Maximum WebSocket message/frame is 8 MiB.

### `input.tool_result`, `input.standalone_event`, `session.close`

```json
{"type":"input.tool_result","tool_call_id":"call_2_0","content":{"weather":"Sunny, 24C"}}
{"type":"input.standalone_event","content":"note"}
{"type":"session.close"}
```

`input.tool_result` and `input.standalone_event` queue an `InputEvent` for the
next unit. `content` may be a string, object, array, or null. `session.close`
ends the session; the server replies `{"type":"session.closed","reason":"client_closed"}`
and releases the runtime/GPU.

## Server events

| Event | Fields |
| --- | --- |
| `session.queue_done` | sent on connect |
| `session.created` | `session_id`, `model`, `config` |
| `response.unit.started` | `unit`, `has_audio`, echoed `tool_events`, `standalone_events` |
| `response.think.begin/delta/end` | `unit`, `text` (when non-spoken output contains `<think>` text) |
| `response.tool_call.begin/delta/done` | `unit`, `index`, `tool_call_id`, `name`; `done` adds `arguments` object, `wire`, `error` |
| `response.spoken.delta` | `unit`, `text`, `is_listen`, `decision`, `p_speak` (when text is non-empty) |
| `response.spoken.end` | `unit`, `text`, `full_text`, `is_listen`, `speaking`, `decision`, `p_speak`, `reason` |
| `response.non_spoken.end` | `unit`, `terminator` (`no_action`/`eos`/`abort`/`budget_reached`) |
| `response.unit.committed` | `unit`, `is_listen`, `speaking`, `decision`, `p_speak`, `text`, `spoken_terminator`, `terminator`, `tool_calls`, `position_after`, `timings` (`llm_ms`, `total_ms`) |
| `session.closed` | `reason` (`client_closed`, `error`) |
| `error` | `error: {type, code, message}` with `code` in `invalid_request`, `unsupported_component`, `worker_busy`, `internal_error` |

Tool call ids are deterministic as `call_{unit}_{index}` and match the entries
in `response.unit.committed.tool_calls`. A runtime error mid-unit is
session-fatal: the server sends `error`, `session.closed` (`reason=error`),
closes with 1011, shuts down the worker and releases the model.

## Threading and ownership

`DuplexRuntime` and its executor/device handles stay on a dedicated thread
created through `seismic_threads::spawn` (never on the Tokio pool). The
connection task exchanges only unit commands and reports (`InputEvent`s,
`UnitResult`s) with it over bounded Tokio channels:

* Unit commands go through a bounded `tokio::sync::mpsc` command channel
  (capacity 8); per-unit progress/results come back through a bounded report
  channel (capacity 64). A connection processes messages serially: init, then
  each append/tool result/close in order.
* `session.init` opens the runtime on the worker (`DuplexRuntime::open`), so
  each session performs a fresh model load and `session.close` drops the
  runtime, joins the worker thread, and releases GPU memory. There is no model
  preload or cross-session reuse.
* The HTTP/Tokio runtime never executes model work. Writes to a slow client
  backpressure through the report channel; if the socket closes, the worker
  stops before the next unit and the session is torn down.
* One active session: an atomic slot is claimed at `session.init` and released
  only after the worker has shut down.

## Limits

* One active session (`worker_busy`, close 1013), no queueing.
* 8 MiB WebSocket message/frame, 1024 pending input events per session.
* `max_session_seconds` (default 900) fails the session with `internal_error`.
* Context growth is bounded only by `context_tokens`; there is no sliding
  window or truncation, and a full context is a session-fatal error.
* think/tool/spoken events are emitted after unit completion from the runtime's
  `UnitResult`, not token-by-token.

## Transport client

`scripts/duplex-e2e-client.py` is a transport probe against a running server:
it opens a session, sends no-audio `input.append` units carrying a standalone
event, answers tool calls with `input.tool_result`, prints the event stream,
and closes the session:

```
python3 scripts/duplex-e2e-client.py \
  --url ws://127.0.0.1:8080/v1/realtime?model=minicpm-o5-5-realtime \
  --units 2 --event note
```

It requires the `websockets` Python package. It does not send audio or save
audio output.

## Known gaps

* Audio input encoding, TTS and token2wav await the real engine components
  executed through Seismic/executor on the selected device.
* Per-unit emission only: no token-level streaming of think/tool/spoken and no
  incremental audio while the unit is generating.
* No barge-in/cancel: an in-flight unit cannot be cancelled; `session.close`
  waits for the worker to finish or be joined after the unit.
* Model load happens synchronously inside `session.init` and the connection
  task does not poll the WebSocket during the ~160 s load, so WebSocket
  ping/pong keepalives are not answered until `session.created`. Clients must
  disable keepalive or allow a long timeout.
* No context sliding window/truncation; context exhaustion is session-fatal.
* Greedy decoding only; `language`, system audio segments,
  `tool_response_streaming`, `session.reset`, and session queueing are not
  implemented.
* No preload: each session reloads the model (~160 s).
* `send` errors while emitting events tear down the connection; there is no
  resumable event replay.

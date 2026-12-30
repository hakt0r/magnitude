# MiniCPM-o 5.5 duplex realtime transport

`magnitude-duplex-serve` (`engine/duplex-serve`) is the realtime WebSocket
transport for the integrated duplex runtime (`engine/duplex-runtime`). It is a
clean subset of the MiniCPM-o realtime server protocol, implemented directly
on the in-process runtime: one persistent execution sequence, audio encoder,
protocol FSM, TTS and token2wav.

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
| `--audio-encoder` (`MINICPM_O_AUDIO_GGUF`) | unset | Whisper audio GGUF; required for audio input |
| `--tts` (`MINICPM_O_TTS_GGUF`) | unset | TTS GGUF |
| `--tts-projector` (`MINICPM_O_TTS_PROJECTOR`) | unset | optional standalone projector GGUF (validated against the TTS embedded projector) |
| `--token2wav-dir` (`MINICPM_O_TOKEN2WAV_DIR`) | unset | token2wav component directory (`encoder`, `flow_matching`, `flow_extra`, `causal_hift`, `prompt_cache` GGUFs) |
| `--system-prompt` (`MINICPM_O_SYSTEM`) | built-in duplex instruction prompt | default system prompt when `session.init` omits one |
| `--tools-file` | empty | JSON array of OpenAI function tool definitions used as default tools |
| `--max-session-seconds` | `900` | hard session duration limit |

`generate_audio=true` requires `--tts` and `--token2wav-dir`. The token2wav
default voice prompt cache is `prompt_cache.gguf` inside `--token2wav-dir`;
there is no separate voice-cache flag yet.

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
  "generate_audio": true,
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
* `generate_audio` defaults to whether the server has TTS + token2wav configured.
* Budgets and `listen_speak` overrides are applied per session and validated.
* `fc_duplex` is accepted for compatibility and must be true (FC is the only
  supported mode). `language` is accepted and echoed in `session.created`
  config; it does not currently select a different prompt or tokenizer behavior.

Success sends `session.created` with `session_id`, `model`, and the effective
`config`. A second `session.init` returns an `invalid_request` error. Only one
session may own the model at a time; a concurrent init sends
`{"type":"error","error":{"code":"worker_busy",...}}` and closes with 1013.

### `input.append`

```json
{"type":"input.append","input":{
  "input_id": "u1",
  "audio_base64": "<base64>",
  "tool_results": [/* optional events */],
  "event": {/* optional standalone/tool event */}
}}
```

`audio_base64` is either raw little-endian float32 mono 16 kHz PCM or a WAV
file (16 kHz mono, PCM16 or IEEE float32). Input framing:

* The streaming audio encoder's first unit is **16 480 samples** (1 035 ms
  aligned to 10 ms); every later unit is **16 000 samples**.
* The server buffers samples across `input.append` messages and emits one unit
  for every complete chunk; a single append may produce multiple units, or none
  while buffering. A client sending 16 000-sample chunks produces its first
  unit on the second append.
* Empty audio (or no `audio_base64`) runs one **no-audio** unit immediately,
  carrying any pending events. This is the text/event-only path and the way to
  submit a `tool_result` unit.
* Events in `tool_results` / `events` (array) and `event` / `tool_result`
  (single object) use `InputEvent::from_wire` (`tool_response`,
  `tool_started`, `standalone_event`). Events are held until the next unit is
  processed. For multi-unit appends they attach to the first unit.
* Maximum decoded audio per append is 60 s (16 kHz) and the maximum WebSocket
  message/frame is 8 MiB.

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
| `response.output.delta` | `kind:"audio"`, `unit`, `sample_rate:24000`, `format:"f32le"`, `samples`, `audio` (base64 of at most 8 192 samples = ~43 KiB text) |
| `response.non_spoken.end` | `unit`, `terminator` (`no_action`/`eos`/`abort`/`budget_reached`) |
| `response.unit.committed` | `unit`, `is_listen`, `speaking`, `decision`, `p_speak`, `text`, `spoken_terminator`, `terminator`, `tool_calls`, `audio_samples`, `audio_tokens`, `position_after`, `timings` (`audio_encode_ms`, `llm_ms`, `tts_ms`, `token2wav_ms`, `total_ms`) |
| `session.closed` | `reason` (`client_closed`, `error`) |
| `error` | `error: {type, code, message}` with `code` in `invalid_request`, `worker_busy`, `internal_error` |

Tool call ids are deterministic as `call_{unit}_{index}` and match the entries
in `response.unit.committed.tool_calls`. A runtime error mid-unit is
session-fatal: the server sends `error`, `session.closed` (`reason=error`),
closes with 1011, shuts down the worker and releases the model.

## Threading and ownership

`DuplexRuntime` and its executor/device handles stay on a dedicated thread
created through `seismic_threads::spawn` (never on the Tokio pool). The
connection task exchanges only unit commands and reports (`Option<Vec<f32>>`,
`InputEvent`s, `UnitResult`s) with it over bounded Tokio channels:

* Token commands go through a bounded `tokio::sync::mpsc` command channel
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
* 8 MiB WebSocket message/frame, 60 s audio per append, 1024 pending input events per session.
* `max_session_seconds` (default 900) fails the session with `internal_error`.
* Context growth is bounded only by `context_tokens`; there is no sliding
  window or truncation, and a full context is a session-fatal error.
* Output audio is delivered after the unit completes (per-unit PCM chunks);
  think/tool/spoken events are also emitted after unit completion from the
  runtime's `UnitResult`, not token-by-token.

## E2E client

`scripts/duplex-e2e-client.py` drives one session against a running server: it
sends a 16 kHz mono WAV as framed `input.append` units (first 16 480 samples,
later 16 000, final chunk zero-padded), answers the first
`response.tool_call.done` with `input.tool_result`, optionally appends silence
units, writes the concatenated 24 kHz output audio to a WAV and closes the
session:

```
python3 scripts/duplex-e2e-client.py \
  --url ws://127.0.0.1:8080/v1/realtime?model=minicpm-o5-5-realtime \
  --audio /tmp/hello.wav --out /tmp/duplex-out.wav --extra-silence-units 3
```

It requires the `websockets` Python package; `--no-generate-audio` disables
audio output.

## Measured result on durandal

Environment: MiniCPM-o 5.5 Q4_K_M, audio F16 encoder, TTS F16 + projector,
token2wav GGUF directory, Vulkan selector
`vulkan:00000000-0300-0000-0000-000000000000`, kernel cache
`/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/magnitude/kcache`, `--context-tokens 4096`, debug build on 2026-12-30.

* Server started in <1 s; `/health` and `/v1/models` returned 200. First
  `session.init` loaded the model (same ~160 s class as the existing engine
  load); WebSocket keepalive must be disabled or tolerate that load (see gaps).
* Input: `espeak-ng` + `ffmpeg` synthesized "Hello, what is the weather in
  Berlin?" as 16 kHz mono WAV (44 844 samples, 2.8 s) -> 3 audio units, then 3
  silence units, `generate_audio=true`.
* Unit transcript (wall / encode / LLM / TTS / token2wav / total):
  * unit 0 (audio): listen, `p_speak=2.3e-6`, encode 1590 ms, LLM 281 ms, total 1871 ms.
  * unit 1 (audio): listen, `p_speak=1.9e-7`, encode 1606 ms, LLM 194 ms, total 1800 ms.
  * unit 2 (audio end): speak, `p_speak=0.998`, text "Let me check the weather in Berlin", tool call `get_weather({"city":"Berlin"})` id `call_2_0`, encode 1621 ms, LLM 998 ms, TTS 1702 ms, token2wav 4356 ms, total 8678 ms, 24 000 output samples (17 TTS tokens).
  * client sent `input.tool_result({"weather":"Sunny, 24C","city":"Berlin"})` for `call_2_0`.
  * unit 3 (silence + tool result): speak, " for you.", total 6413 ms, 24 000 samples.
  * unit 4 (silence): speak, empty text with `spoken_turn_eos`, total 7934 ms, 15 360 samples.
  * unit 5 (silence): speak, " The weather in Berlin is", total 4987 ms, 24 000 samples.
* Output audio: 87 360 samples at 24 kHz (3.64 s) written to
  `/tmp/duplex-e2e/output.wav`.
* `session.close` -> `session.closed` (`client_closed`); worker joined and
  model unloaded. Post-session VRAM used was 497 MB (desktop baseline ~491 MB,
  total 25 753 MB) — the ~24 GB model was fully released. Peak VRAM during
  the session was not sampled.

## Known gaps

* Per-unit emission only: no token-level streaming of think/tool/spoken and no
  audio chunks interleaved while the unit is generating.
* Audio input encoding, TTS and token2wav run on the CPU inside the worker
  thread (no accelerator path yet), which dominates per-unit latency in the
  measured run (about 1.6 s audio encode and up to ~4–6 s token2wav per spoken
  unit).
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

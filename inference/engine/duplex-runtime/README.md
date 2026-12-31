# magnitude-duplex-runtime

Integrated duplex runtime for MiniCPM-o 5.5 on the Magnitude executor.
It drives one persistent sequence directly through an `ExecutorDomain`
(`build_native_domain` + `Operation::Forward`, no worker or scheduler round
trip) and combines the `magnitude-duplex` protocol FSM with host-side protocol
decisions.

Audio input is wired to the native engine audio-encoder component (streaming
Whisper mel on the host, encoder/projector/pool on the Seismic device) through
`DirectDomain::encode_audio` and the unit's conditioning rows. With
`generate_audio` enabled, each unit's spoken hidden rows also drive the native
TTS decoder and token2wav synthesis components on the same device, returning
24 kHz PCM in `UnitResult::audio`.

## Architecture

- **Persistent sequence**: `DirectDomain` installs a `continuation_only`
  `PreparedModelInput`, opens one `RequestId`, and advances `position` with
  every forward. System prefill is fed once at open; each unit appends its
  own tokens at the current position. Opening and reservations go through the
  scheduler's memory-relief path, an interrupted flight is aborted and
  retried, and a pending outcome is aborted on any pre-reconcile failure.
- **Audio input plumbing**: `AudioFrontend` runs the stateful streaming mel,
  builds a `PreparedAudioInput`, and `DirectDomain::encode_audio` runs an
  `Operation::EncodeAudio` through the executor's audio lane. The published
  10 x 2048 features are fed to `feed_prefill` as conditioning rows over the
  unit's `audio_placeholder` rows (`ConditioningRange`). There is no CPU
  encoder or fallback.
- **Protocol / masks**: per step the FSM's `ProtocolConstraint::allowed_mask`
  is a packed vocabulary bitset of ordinary ids plus the allowed specials.
  It is applied as `SelectSpec.mask` on the final row of each forward, with
  greedy device sampling. Forced single-symbol FSM options are naturally the
  only set bit; the first spoken step calls `decide_first_step` host-side
  from the prefill's exported logits (`Demand::LOGITS`,
  `exported_logits_rows = 1`) and picks listen/speak according to the
  configured `ListenSpeakConfig`.
- **Hidden rows**: forwards feeding spoken tokens request `Demand::FEATURES`
  and read the per-row hidden features through `FeatureReader`
  (`FeatureSpan` + `FeatureRows`). `FeatureSource::Output` is the final-norm
  hidden row (the post-output-norm row corresponding to Python
  `hidden_states[-1]`), stored in the model's activation dtype (BF16/F16 for
  Qwen3.5-MoE) and decoded to F32 rows. Per-token hidden rows pair with the
  token row where that token is fed and are returned as `SpokenEntry`s in
  `UnitResult` for the upcoming engine TTS component.
- **Tools**: non-spoken tokens are observed by a session-persistent
  `SpanTracker`; closed `<think>` and `<tool_call>` spans resolve through
  `magnitude_duplex::resolve_span` / `safe_deserialize_tool_call`. An open
  wrapper cut by `non_spoken_budget_reached` keeps accumulating in the next
  unit until its closer arrives. Tool results enter the next unit through
  `InputEvent` in `input_event_slot_*`; the caller supplies them explicitly.

## CLI

```
MINICPM_O_MODEL=/path/MiniCPM-o-5_5-Q4_K_M.gguf \
MINICPM_O_DEVICE=vulkan:<uuid> \
MINICPM_O_KERNEL_CACHE=/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/magnitude/kcache \
MINICPM_O_UNITS=1 \
cargo run -p magnitude-duplex-runtime --bin duplex-demo
```

Optional: `MINICPM_O_CONTEXT`, `MINICPM_O_SPEAK_THRESHOLD`,
`MINICPM_O_FORCE_LISTEN`, `MINICPM_O_SYSTEM`.

## Tests

- `tests/pure.rs` — protocol vocab resolution, unit/audio-row layout, mask
  shape, BF16/F16/F32 feature-row decode, config validation.
- `tests/tiny_model.rs` — synthetic 347-token F32 llama GGUF loaded through
  `EngineConfiguration` + `build_native_domain` on CPU; runs two protocol
  units (forced listen, then speak path) exercising masks, forced tokens,
  `ProtocolFsm`, feature capture and persistent sequence state.

## Realtime transport

`magnitude-duplex-serve` (`../duplex-serve`) exposes this runtime over
`/v1/realtime` WebSocket plus `/health` and `/v1/models`. Protocol, flags,
threading and current scope are in
[`docs/minicpm-o-duplex-realtime.md`](../../docs/minicpm-o-duplex-realtime.md).
`UnitResult` carries `spoken_terminator` and per-unit `timings` for the server.

## Known gaps / risks

- Audio input, TTS and token2wav all run on the engine components; there is no
  CPU fallback. Audio output is emitted after unit completion, not incrementally
  while the unit runs.
- The realtime server is a synchronous per-unit subset: no token-level event
  streaming or barge-in cancellation; each session reloads the model (~160 s).
- The persistent sequence grows until the executor's memory capacity refuses
  it; there is no context sliding window or truncation policy yet (session-fatal
  in the realtime server).
- System audio segments are rejected; tool result streaming tokens
  (`tool_response_streaming` / `event_budget_reached`) are not wired beyond
  the standard event slot.
- Spoken/non-spoken decoding is greedy only (`SelectSpec` categorical sampling
  and repetition shaping are not plumbed into the protocol loop).
- `non_spoken_hold`/`abort` keep the existing FSM gap (injected close reasons
  bypass constrained masks); max-token spoken close assumes the FSM allows
  `spoken_slot_eos` in the current step (the `speak`-only max edge can fail).
- Non-spoken slot end emitted by the model under raise-protocol-error is
  rejected rather than tolerated.
- A protocol or executor error mid-unit leaves the FSM and sequence partly
  advanced; errors are treated as session-fatal rather than resumable.

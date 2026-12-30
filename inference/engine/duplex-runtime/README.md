# magnitude-duplex-runtime

First integrated duplex runtime for MiniCPM-o 5.5 on the Magnitude executor.
It drives one persistent sequence directly through an `ExecutorDomain`
(`build_native_domain` + `Operation::Forward`, no worker or scheduler round
trip) and combines the `magnitude-duplex` protocol FSM with
`magnitude-audio-encoder`, `magnitude-tts` and `magnitude-token2wav`.

## Architecture

- **Persistent sequence**: `DirectDomain` installs a `continuation_only`
  `PreparedModelInput`, opens one `RequestId`, and advances `position` with
  every forward. System prefill is fed once at open; each unit appends its
  own tokens at the current position. Opening and reservations go through the
  scheduler's memory-relief path, an interrupted flight is aborted and
  retried, and a pending outcome is aborted on any pre-reconcile failure.
- **Audio input conditioning**: `StreamingAudioEncoder` emits 10×2048 f32
  rows per streaming unit (first chunk 16 480 samples, later 16 000). The rows
  are uploaded as an F32 device tensor (via `claim_measurement` +
  `ResourceDomain::publish_conditioning`) and passed as
  `Operation::Forward.conditioning` with a single `ConditioningRange`
  covering the unit's 10 `audio_placeholder` rows. The embedding overlay
  replaces those rows after the token gather; no executor `append_input`
  change is needed.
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
  Qwen3.5-MoE) and decoded to F32 rows for TTS. Per-token hidden rows pair
  with the token row where that token is fed, matching the reference loop.
- **Tools**: non-spoken tokens are observed by a session-persistent
  `SpanTracker`; closed `<think>` and `<tool_call>` spans resolve through
  `magnitude_duplex::resolve_span` / `safe_deserialize_tool_call`. An open
  wrapper cut by `non_spoken_budget_reached` keeps accumulating in the next
  unit until its closer arrives. Tool results enter the next unit through
  `InputEvent` in `input_event_slot_*`; the caller supplies them explicitly.
- **Audio out**: spoken entries `(token, hidden row)` (ordinary tokens after
  `speak`, `tts_pad`, and `spoken_turn_eos` for revised protocol) become the
  TTS condition with `TtsModel::generate_chunk_with_inputs`
  (`[merged | text_eos? | audio_bos]`, 26 tokens/chunk). Resulting codec
  tokens feed `token2wav`'s owned `SessionState` (default 5-step prompt
  cache, silence prefix, seam notch, and `T2WPolicy::default()` flush policy:
  `first_flush_min=Some(10)`, `short_turn_pad_to=8`,
  `left_pad_non_final_to_1s=true`, `flush_empty_final_chunk=true`);
  non-final unit chunks are force-flushed so each unit can return 24 kHz PCM
  when enough codec tokens accumulated, final chunks flush on `end_of_turn`
  and reset the turn. Listen units stay silent. `write_wav_pcm16` writes the
  collected PCM. Audio-in and audio-out hidden widths are validated against
  the model at open.

## CLI

```
MINICPM_O_MODEL=/path/MiniCPM-o-5_5-Q4_K_M.gguf \
MINICPM_O_DEVICE=vulkan:<uuid> \
MINICPM_O_KERNEL_CACHE=/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/magnitude/kcache \
MINICPM_O_AUDIO_GGUF=/path/audio/MiniCPM-o-5_5-audio-F16.gguf \
MINICPM_O_UNITS=1 \
cargo run -p magnitude-duplex-runtime --bin duplex-demo
```

Optional: `MINICPM_O_CONTEXT`, `MINICPM_O_TTS_GGUF`, `MINICPM_O_TTS_PROJECTOR`,
`MINICPM_O_TOKEN2WAV_DIR`, `MINICPM_O_AUDIO_OUT=1`,
`MINICPM_O_SPEAK_THRESHOLD`, `MINICPM_O_FORCE_LISTEN`, `MINICPM_O_SYSTEM`,
`MINICPM_O_AUDIO_MODE=sine|silence`, `MINICPM_O_WAV_OUT=/tmp/out.wav`.

## Tests

- `tests/pure.rs` — protocol vocab resolution, unit/audio-row layout, mask
  shape, BF16/F16/F32 feature-row decode, WAV header, config validation.
- `tests/tiny_model.rs` — synthetic 347-token F32 llama GGUF loaded through
  `EngineConfiguration` + `build_native_domain` on CPU; runs two protocol
  units (forced listen, then speak path) exercising masks, forced tokens,
  `ProtocolFsm`, feature capture and persistent sequence state.
- `cargo test -p magnitude-audio-encoder --lib` and
  `cargo test -p magnitude-token2wav --lib` cover the streaming-state splits
  used here; `tests/streaming.rs` (token2wav) and `tests/golden.rs`
  (audio-encoder) are the heavier fixture-backed checks.

## Realtime transport

`magnitude-duplex-serve` (`../duplex-serve`) exposes this runtime over
`/v1/realtime` WebSocket plus `/health` and `/v1/models`. Protocol, flags,
threading and measured results are in
[`docs/minicpm-o-duplex-realtime.md`](../../docs/minicpm-o-duplex-realtime.md).
`UnitResult` carries `spoken_terminator` and per-unit `timings` for the server.

## Known gaps / risks

- The realtime server is a synchronous per-unit subset: no token-level event
  streaming, barge-in cancellation, or incremental audio-out while a unit is
  generating; each session reloads the model (~160 s).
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
- The audio-out non-final force-flush choice is a pragmatic reconstruction
  (`utils.py` is absent) and differs from the FC defaults recorded in
  `docs/minicpm-o-duplex.md` (`first_flush_min=None`, `short_turn_pad_to=0`,
  `left_pad_non_final_to_1s=false`, `flush_empty_final_chunk=false`); turn
  finalization matches the reference `spoken_turn_eos`/`text_eos`/`reset_turn`
  behavior.

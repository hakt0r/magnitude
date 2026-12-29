# magnitude-tts

Correctness-first, pure-Rust CPU implementation of the MiniCPM-o 5.5 TTS
speech-token generator (`MiniCPMTTS`), ported from the validated Python oracle
(`minicpm-ref/tts/tts_ref.py`) and the duplex helpers in `utils.py`.

It loads `MiniCPM-o-5_5-tts-F16.gguf` (20-layer Llama decoder + `emb_text`
248144x768, `emb_code.0`/`head_code.0` 6562x768, and `projector_semantic`) and
optionally verifies `MiniCPM-o-5_5-projector-F16.gguf` (`linear1`/`linear2`)
matches the TTS file's projector bit-for-bit. The unused 32000-vocab
`token_embd.weight` is never loaded. GGUF tensors are decoded to `f32` through
`magnitude-artifacts`; layer weights have no biases, `head_code.0.weight` is
already weight_norm-folded.

## Public API

```rust
let mut model = TtsModel::open(tts_gguf, projector_gguf)?; // Option<&Path>

let cond = model.condition(&text_ids, &llm_hidden, end_of_turn, append_text_eos)?;
let tokens: Vec<u16> = model.generate_chunk(&cond, &params)?;

// or condition + generate together; resets the turn when end_of_turn is true
let tokens = model.generate_chunk_with_inputs(
    &text_ids, &llm_hidden, end_of_turn, append_text_eos, &params,
)?;

model.reset_turn();    // clears KV cache and text_start_pos
model.reset_session(); // alias for a fresh session
```

- `condition` builds `[merged_text | (text_eos if end_of_turn && append_text_eos) | audio_bos]`
  as row-major `[T, 768]`. `merged_text = emb_text(ids) + l2_normalize(projector_semantic(hidden))`
  (ReLU MLP, L2 eps 1e-12, no speaker channel). If hidden rows exceed text ids
  (or vice versa) both are truncated to the minimum, matching the oracle. All text
  ids are range-checked before truncation; non-empty text with no hidden rows or
  hidden length not a multiple of 2048 is an error.
- `generate_chunk` returns audio tokens `0..6560` (EOS 6561 is never included).
  KV cache and `text_start_pos` persist across calls; prefill positions are
  `text_start_pos..+condition_len`, decode positions are
  `text_start_pos + condition_len + t - 1`, and `text_start_pos` advances by
  `condition_len + generated.len()`. `end_of_turn` callers use `reset_turn`
  (or `generate_chunk_with_inputs` with `end_of_turn = true`). Invalid sampling
  parameters (non-finite temperature, non-positive/non-finite repetition penalty,
  `top_p` outside `(0, 1]`, `min_p` outside `[0, 1]`) return `Error::Invalid`.
- When a chunk hits `max_new_token` without EOS, the last generated token is
  also fed through the decoder so the KV cache and `text_start_pos` stay
  aligned with all returned tokens. This matches `tts_ref.generate` (golden
  includes the last of 10 tokens); Python's `generate_chunk` returns `0:t`
  and drops the last token on the max path.

## Sampling defaults and ambiguities

`SamplingParams::default()` matches the `tts_ref.py` oracle: greedy, temperature
0.8, top_p 0.85, top_k 25, min_p 0.01, repetition penalty 1.05 over the last 16
generated tokens, max_new_token 26.

`SamplingParams::duplex()` matches `utils.gen_logits` as used by
`ensure_tts_sampling_objects`/`generate_tts_chunk`: non-greedy, top_p 0.7,
top_k 20, min_p disabled, temperature 0.8, repetition penalty 1.05,
max_new_token 26.

Known oracle divergence, documented deliberately:

- Repetition penalty uses token frequencies in the window
  (`alpha = penalty ** freq`, positive logits divide, negative multiply) as in
  `README §1.4` / `utils.CustomRepetitionPenaltyLogitsProcessorRepeat`; the
  `tts_ref.py` helper penalises each unique token once. The golden token list
  is identical under both.
- Warper order follows `tts_ref.py`: top_k -> min_p -> top_p (min_tokens_to_keep
  3). `utils.gen_logits` applies top_p then top_k and has no min_p; the duplicated
  `duplex()` preset keeps the `tts_ref` order.
- Repetition history is per `generate_chunk` call, matching
  `modeling_minicpmo.MiniCPMTTS.generate_chunk` (which uses `new_tokens[:, 0:t]`).
- Seeded sampling uses a deterministic SplitMix64 stream in this crate, not
  PyTorch's MT19937 + `torch.multinomial` sequence; greedy is the golden path.

## Validation

`cargo test -p magnitude-tts` runs offline unit tests (RoPE, RMSNorm, SwiGLU,
causal attention with cache, projector/L2/condition layout, repetition penalty,
top-k/min-p/top-p, EOS masks, F16 decode, linear). The golden test is skipped
unless `MINICPM_O_TTS_DIR` (or `MINICPM_O_TTS_GGUF`) points at the real weights;
waveform comparison additionally requires `MINICPM_O_TOKEN2WAV_DIR`.

Golden `tts_chain` (text ids `[10,20,30,40]`, seeded hidden from fixture,
greedy 10 tokens, HiFT seed 456, flow noise seed 0, 5 timesteps):

- tokens exactly `[3704, 6486, 6486, 4299, 2112, 60, 2193, 5109, 5835, 5832]`
- mel `[1,80,20]`: max_abs 9.54e-6, mean_abs 1.93e-6, diff_rms 2.51e-6
- waveform 9600 samples: max_abs 6.26e-7, mean_abs 5.96e-8, diff_rms 9.52e-8
  (golden RMS 0.006045)

The golden test asserts tokens exactly, mel max_abs <= 1e-4 and waveform max_abs
<= 1e-4. An additional env-gated check in the same test drives two duplex chunks
across the persistent KV cache (non-final then final/turn reset, using the
max-path keep-last-token semantics above) and asserts the oracle-derived token
continuation.

## Out of scope / deferred

- The 35B LLM backbone and construction of `llm_hidden` (2048-dim layer -1)
  live outside this crate; callers pass token ids and hidden rows.
- No speaker embedding (`num_spk_embs = 0`), no `projector_spk`, no
  `projector_semantic_norm` LayerNorm (`l2_norm` is selected).
- No PyTorch bit-identical RNG for sampling; no GPU/Seismic backend.

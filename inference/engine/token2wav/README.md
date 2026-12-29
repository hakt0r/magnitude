# magnitude-token2wav

Correctness-first, pure-Rust CPU implementation of the MiniCPM-o 5.5
`token2wav` speech decoder, ported from the validated Python oracle
(`minicpm-ref/tts/token2wav_ref.py`) over the five GGUF components:

- `encoder.gguf` — `UpsampleConformerEncoderV2` (206 tensors, 6+4 layers,
  ESPnet relative-position attention, pre-lookahead, ×2 upsampling)
- `flow_matching.gguf` — `CausalMaskedDiffWithXvec` / 16-block DiT
  (394 tensors, 512 hidden, 8×64 attention, causal conv block, adaLN)
- `flow_extra.gguf` — input embedding (6561×512), speaker affine (192→80),
  encoder projection (512→80)
- `causal_hift.gguf` — causal HiFT vocoder (246 tensors, folded weight_norm,
  Snake activations, NSF harmonic source, causal conv upsampling, STFT/ISTFT)
- `prompt_cache.gguf` — 5-step default-voice streaming flow cache + speaker

Weights are read through `magnitude-artifacts::gguf::GgufArtifact` (validated
header + tensor bytes); `GgufArtifact` exposes raw tensor slices but no numeric
decoder, so only the F32/F16/BF16/F64 decode into `f32` lives in this crate
(`src/tensor.rs`). No GPU, threads, or additional runtime crates are used.
All five GGUF files store F32 tensors already; loaded weights total ~918 MB
(856 tensors: 151 MB encoder, 458 MB flow_matching, 14 MB flow_extra, 83 MB
causal_hift, 212 MB prompt_cache), loaded one file at a time with load peak
~1.1 GB. A streaming `Session` clones the prompt caches (~212 MB) plus bounded
vocoder history; the streaming noise table is generated on demand.

## Public API

```rust
let model = Token2Wav::open(token2wav_gguf_dir)?;
let pcm_f32 = model.synthesize(&tokens)?;          // 24 kHz mono f32, clamped ±0.99
let pcm_i16 = model.synthesize_pcm16(&tokens)?;    // clip ±1 × 32767
let (mel, frames) = model.synthesize_mel(&tokens)?; // channel-major [80][frames]
let audio = model.vocode_mel(&mel, frames)?;
```

`Token2WavConfig` fixes the two unseeded reference RNG streams:
`flow_noise_seed` (default 0, `torch.randn(1,80,50*600)`) and `hift_seed`
(default 0, SineGen2 uniform noise table `(300*24000, 9)`). `n_timesteps` is
fixed to 5 by `prompt_cache.gguf`; any other value is rejected by `open`.
The golden fixture was produced with `hift_seed = 123`; the golden test reads
that from the fixture metadata.

### Streaming / duplex session

`Token2Wav::new_session()` returns a `Session` seeded with default
`T2WPolicy` values (silence prefix 3 tokens = 4218, mel flat prefix 2 frames,
seam notch centre 6 / half 1.5 frames, chunk 25 fresh tokens + 3 lookahead,
short-turn pad 8, empty final flush, non-final 1 s left pad):

```rust
let mut session = model.new_session()?;
let audio = session.push_tokens(&new_tokens, false)?; // non-final chunk(s)
let tail = session.push_tokens(&remaining, true)?;    // end of utterance
// session.push_tokens_with(..., force_flush, chunk_terminators) is available
// for the higher-level flush policy; session.reset_turn() starts a new turn.
```

The streaming path uses the prompt-cache 5-step state, `f64` streaming phase,
bounded vocoder history (f0_left 8, f0_right 3, decoder_right 5, history 31,
block 16), cache trimming to prompt+100 frames, first-chunk 3840-sample zero
pad, and seam notch on `gate_pos`. Streaming chunks return i16-quantized audio
converted `/32768` (matching the reference high-level flush conversion); full
`synthesize` returns raw f32.

## Precision requirements

- Weight loading: GGUF → `f32`. `weight_norm` is already folded in the GGUF
  files.
- F0 predictor (`CausalConvRNNF0Predictor`): **f64** compute, as in the
  reference.
- Streaming harmonic source (`SineGen2` causal): **f64** cumulative phase
  modulo 1, `f64` sin, cast to `f32`; each mel frame is held for 480 samples
  (sample-and-hold nearest phase upsampling).
- Non-streaming full source (`source_from_f0`): intentionally reproduces the
  reference's f32 phase arithmetic and per-frame sample-and-hold so the golden
  waveform matches bit-close.
- LayerNorm epsilons: encoder 1e-12/1e-5, DiT 1e-6 no-affine and 1e-5 for
  q/k/conv norms; Snake uses linear alpha with 1e-9 epsilon; phase channel
  applies `sin` twice (reference quirk) before STFT/ISTFT.
- RNG: PyTorch CPU MT19937-compatible (`src/rng.rs`): uniform floats use the
  low 24 bits / 2^24; randn uses the 16-wide Box-Muller `normal_fill` block
  algorithm.

## Validation

`cargo test -p magnitude-token2wav` runs unit tests offline (STFT/ISTFT
roundtrip, causal/stride/dilation conv1d, Snake, Linear, RNG vs PyTorch values,
ops). The golden and streaming tests are skipped unless
`MINICPM_O_TOKEN2WAV_DIR` points at the directory with the five GGUF files.

Golden (`token2wav_default_voice`, hift seed 123, noise seed 0):
- mel `[1,80,26]`: max_abs 7.63e-6, mean_abs 1.58e-6, diff RMS 2.00e-6
- waveform 12,480 samples exact: max_abs 1.25e-4, mean_abs 5.20e-6,
  diff RMS 1.34e-5 (golden RMS 0.0339)

## GPU / Seismic portability

The public surface (`Token2Wav::{open, synthesize, synthesize_mel, vocode_mel,
new_session}`, `Session`, `CausalHiFT`, `StreamingHiFT`) is independent of the
CPU tensor storage. A GPU/Seismic version can keep the same API and signatures
while replacing the opaque weight structs and `Linear`/`Conv1d`/attention/
activation calls with device kernels, provided it preserves:

- GGUF tensor names, PyTorch logical shapes and transposes (`encoders.*`,
  `up_encoders.*`, DiT `estimator.blocks.*`, HiFT causal conv weights,
  `[out][in][k]` conv layout);
- cache layouts in `src/cache.rs`:
  `conformer_cnn_cache [512][6]`, `conformer_att_cache [10][head][t][128]`
  (token layers 0..5 packed `[cache, cache]`), `estimator_cnn_cache
  [step][depth][batch][1024][2]`, `estimator_att_cache
  [step][depth][batch][head][t][128]` (DiT new keys first, encoder cached keys
  first);
- 5-step prompt cache lock-in, CFG 0.7 (`1.7*dphi0 - 0.7*dphi1`), cosine Euler
  schedule, and deterministic RNG streams;
- `f64` F0 and streaming phase, and the streaming policy/notch/normalization
  rules.

## Deferred / out of scope

- Rebuilding a prompt cache from a new prompt wav (s3tokenizer 25 Hz mel,
  campplus fbank speaker embedding, 24 kHz mel front-end, `setup_cache`) is
  not implemented; the crate consumes `prompt_cache.gguf` (5 Euler steps).
- Non-streaming `CausalMaskedDiffWithXvec.inference` with prompt tokens/mels
  (the original non-causal HiFT is absent from the GGUF set) is not exposed;
  full synthesis uses the causal vocoder (`finalize=True`) like the golden.
- Higher-level duplex flush helpers (`left_pad_non_final_to_1s`, token
  terminator gating) are provided in `T2WPolicy`/`Session`, but the
  `generate_chunk` LLM token loop and audio-token sampling live outside this
  crate.

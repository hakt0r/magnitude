# MiniCPM-o 5.5 audio mel fixtures

Copied verbatim from `/home/anx/Code/jsrex/minicpm-ref/oracle/golden_audio.npz`
and the GGUF metadata key `filters` of
`/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/huggingface/hub/models--openbmb--MiniCPM-o-5_5-gguf/snapshots/409762fc4236f3ed9b1e32bbcd68522a6ca4817f/audio/MiniCPM-o-5_5-audio-F16.gguf`
(reshaped row-major to `[80, 201]`).

Each `.f32` file holds little-endian float32 values in row-major order:

| file | shape | contents |
| --- | --- | --- |
| `filters.f32` | `[80, 201]` | Whisper mel filterbank (`filters` GGUF metadata) |
| `pcm_1s.f32` | `[16000]` | 1 s 440 Hz sine, amplitude 0.5 |
| `pcm_zero.f32` | `[16000]` | silence |
| `pcm_stream.f32` | `[48480]` | 3-unit deterministic mix (3.03 s) |
| `mel_1s.f32` | `[80, 100]` | offline mel for `pcm_1s` |
| `mel_zero.f32` | `[80, 100]` | offline mel for `pcm_zero` |
| `unit0_mel.f32` | `[80, 102]` | streaming mel unit 0 |
| `unit1_mel.f32` | `[80, 104]` | streaming mel unit 1 |
| `unit2_mel.f32` | `[80, 104]` | streaming mel unit 2 |

The oracle README recommends `max_abs <= 1e-3` for mel comparisons; the
reference itself matches the golden to about `1.2e-7`.

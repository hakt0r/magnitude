# MiniCPM-o 5.5 audio encoder golden fixtures

Copied verbatim from `/home/anx/Code/jsrex/minicpm-ref/oracle/golden_audio.npz`
(float32 arrays, little-endian row-major) and the `filters` GGUF metadata key of
`/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/huggingface/hub/models--openbmb--MiniCPM-o-5_5-gguf/snapshots/409762fc4236f3ed9b1e32bbcd68522a6ca4817f/audio/MiniCPM-o-5_5-audio-F16.gguf`
(`filters.f32`, shaped `[80, 201]`, identical to the sibling artifacts fixture).

Each `.f32` file is little-endian float32 row-major:

| file | shape | contents |
| --- | --- | --- |
| `filters.f32` | `[80, 201]` | Whisper mel filterbank |
| `pcm_1s.f32`, `mel_1s.f32` | `[16000]`, `[80, 100]` | 1 s 440 Hz sine and offline mel |
| `conv_1s.f32`, `hidden_1s.f32`, `projected_1s.f32`, `embeddings_1s.f32` | `[50, 1024]`, `[50, 1024]`, `[50, 2048]`, `[10, 2048]` | offline 1 s stages |
| `pcm_zero.f32`, `mel_zero.f32`, `embeddings_zero.f32` | `[16000]`, `[80, 100]`, `[10, 2048]` | silence sanity vector |
| `pcm_stream.f32` | `[48480]` | 3.03 s three-unit stream |
| `unit{0,1,2}_mel.f32` | `[80, 102]`, `[80, 104]`, `[80, 104]` | streaming mel emitted per unit |
| `unit{i}_conv.f32`, `unit{i}_hidden.f32` | `[50, 1024]` | per-unit frontend and post-norm stages |
| `unit{i}_projected.f32`, `unit{i}_embeddings.f32` | `[50, 2048]`, `[10, 2048]` | per-unit projector outputs |
| `stream_embeddings.f32` | `[30, 2048]` | concatenated three-unit embeddings |

The oracle README recommends `max_abs <= 1e-3` for mel/encoder stages and
`rel_l2 <= 5e-4` for embeddings; the reference implementation matches the
golden to about `1.2e-7` for mel and similar f32 error for encoder stages.

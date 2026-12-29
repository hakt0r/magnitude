# Golden fixtures

Copied from `/home/anx/Code/jsrex/minicpm-ref/tts/golden/` (CPU PyTorch oracle
`token2wav_ref.py`, deterministic default-voice path):

- `token2wav_default_voice.json`: metadata (tokens, seeds, expected shapes).
- `token2wav_default_voice_mel.npy`: float32 channel-major mel `[1, 80, 26]`.
- `token2wav_default_voice.npy`: float32 24 kHz waveform, 12,480 samples.
- `token2wav_default_voice.wav`: 16-bit PCM copy of the same waveform.

Origin (`make_golden.py`): prompt cache `prompt_cache.gguf` (default voice,
5 Euler steps) + fixed tokens `[4218, 4218, 4218, 100, 200, ..., 1000]` (13
tokens), flow noise `torch.randn` seed 0, HiFT noise table `torch.rand` seed
123, single final chunk (`last_chunk=True`), full causal HiFT vocoder
(`finalize=True`).

The integration test that uses these files is skipped unless
`MINICPM_O_TOKEN2WAV_DIR` points at the directory containing the five GGUF
components (`encoder.gguf`, `flow_matching.gguf`, `flow_extra.gguf`,
`causal_hift.gguf`, `prompt_cache.gguf`).

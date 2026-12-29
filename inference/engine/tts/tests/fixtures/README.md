# Golden fixtures

Copied byte-for-byte from the sibling oracle directory `minicpm-ref/tts/golden/`
(CPU PyTorch `tts_ref.py` + `token2wav_ref.py`, deterministic `tts_chain` path):

- `tts_chain.json` (sha256 `793f89de…81fea1`): metadata (text ids, audio tokens,
  seeds, shapes, stats).
- `tts_chain_hidden.npy` (sha256 `6cfe8e5c…fc1567`): float32 synthetic LLM hidden
  `[4, 2048]` (torch.randn seed 2026 × 0.5).
- `tts_chain_mel.npy` (sha256 `1f233e5f…ffb6fe`): float32 channel-major mel
  `[1, 80, 20]`.
- `tts_chain.npy` (sha256 `68efb8e0…7bdce8`): float32 24 kHz waveform, 9600
  samples.

Origin (`make_golden.py`): condition from text ids `[10, 20, 30, 40]` +
synthetic hidden (end_of_turn, append_text_eos), greedy 10-token TTS
generation -> tokens `[3704, 6486, 6486, 4299, 2112, 60, 2193, 5109, 5835, 5832]`,
then `prompt_cache.gguf` default voice (5 Euler steps, flow noise seed 0),
HiFT noise table seed 456, single final chunk (`last_chunk=True`), full causal
HiFT vocoder (`finalize=True`).

The golden test is skipped unless `MINICPM_O_TTS_DIR` points at the directory
containing `MiniCPM-o-5_5-tts-F16.gguf` (and optionally
`MiniCPM-o-5_5-projector-F16.gguf`), or `MINICPM_O_TTS_GGUF` is set. The
waveform check additionally requires `MINICPM_O_TOKEN2WAV_DIR` pointing at the
five token2wav GGUF files.

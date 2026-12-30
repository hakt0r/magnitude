# MiniCPM-o 5.5 Full-Duplex Audio — Protocol & Component Spec

Authoritative implementation spec for MiniCPM-o 5.5 full-duplex (FC) audio in Magnitude.
Everything below is derived from the reference Python in `jsrex/minicpm-ref/` and the
GGUF snapshot `/run/media/anx/a5dbde64-96a7-438a-bc5f-276e1e6741ee/ai/huggingface/hub/models--openbmb--MiniCPM-o-5_5-gguf/snapshots/409762fc4236f3ed9b1e32bbcd68522a6ca4817f/`.
Citations use `file:Lstart-Lend`; anything not provable from those files is marked
**[unverified]**.

Scope: `FcDuplex` (slot protocol with function calling), audio-only input mode. Video/omni
is out of scope except where its slots share the same FSM.

## Ownership boundaries

| Concern | Owner (reference) | Magnitude surface |
| --- | --- | --- |
| Token IDs, system prefill plan, FSM, constraints, tool XML | `fc_protocol.py` | session protocol layer |
| Unit loop + LM generate + audio encode wiring | `cap_fc_duplex.py` (`FcDuplex`) | duplex session runtime |
| LLM, Whisper encoder, TTS, token2wav loading | `modeling_minicpmo.py` | model loader / model crates |
| Streaming mel extraction | `processing_minicpmo.py` (`StreamingMelProcessorExact`) | audio front-end |

---

## 1. Component inventory and shapes

The Q4_K_M GGUF is **LLM + tokenizer only** (733 tensors, 39 KV; see `inspect_gguf.py`).
Audio, TTS, vision and token2wav are separate GGUF files loaded alongside it.

| Component | File | GGUF proof (KV / tensors) | Shapes |
| --- | --- | --- | --- |
| LLM (Qwen3.5 MoE) | `MiniCPM-o-5_5-Q4_K_M.gguf` | `general.architecture=qwen35moe`; `block_count=40`, `embedding_length=2048`, `attention.head_count=16`, `head_count_kv=2`, `expert_count=256`, `expert_used_count=8`, `key_length=value_length=256`, `feed_forward_length=512`, `expert_feed_forward_length=512`, `ssm.conv_kernel=4`, `ssm.state_size=128`, `ssm.group_count=16`, `ssm.time_step_rank=32`, `ssm.inner_size=4096`, `full_attention_interval=4`, `rope.freq_base=1e7`, `rope.dimension_count=64`; tensors `token_embd.weight [2048,248168]`, `output.weight [2048,248168]`, `blk.*` (linear-attention blocks have `ssm_*`, full-attention blocks every 4th have `attn_q/k/v/norm`, all have `ffn_*_exps` 256 experts + shared expert) | 40 layers, layer_types repeat `[LA,LA,LA,FA]` (`config.json:L38-L79`), vocab 248168 (`config.json:L105`), `tie_word_embeddings=false` (`config.json:L103`), canvas M-RoPE `mrope_section=[11,11,10]` (`config.json:L92-L102`), RoPE head_dim 256, partial_rotary 0.25 |
| Tokenizer | same GGUF | `tokenizer.ggml.model=gpt2`, `pre=qwen35`, `tokens` length **248168**, `merges` 247587, `bos=248045`, `eos=248046`, `unknown=248077`, `padding=248044`, `chat_template` | GPT-2 BPE, 248168 tokens; all 47 protocol tokens are `token_type` 3 or 4 |
| Whisper audio encoder | `audio/MiniCPM-o-5_5-audio-F16.gguf` | `general.architecture=whisper`, `d_model=1024`, `encoder_layers=24`, `encoder_attention_heads=16`, `encoder_ffn_dim=4096`, `audio_pool_step=5`, `n_mel=80`, `n_fft=201`, `filters [6][16080]` (=80×201); tensors `encoder.conv1 [3,80,1024]`, `conv2 [3,1024,1024]`, `encoder.positional_embedding [1024,1500]`, `encoder.blocks.{0..23}.*`, `audio_projector.linear1 [1024,2048]`, `linear2 [2048,2048]` (+biases) | conv1 stride 1, conv2 stride 2, GELU (`modeling_minicpmo.py:L1803-L1806`); projector is `MultiModalProjector` = Linear(1024→2048)+ReLU+Linear(2048→2048) (`modeling_minicpmo.py:L160-L165,L1932-L1942`); `audio_avg_pooler = AvgPool1d(5, stride=5)` has no weights. Encoder output is 1024-dim, projected to 2048. |
| TTS LLM | `tts/MiniCPM-o-5_5-tts-F16.gguf` | `general.architecture=llama`, `llama.block_count=20`, `embedding_length=768`, `feed_forward_length=3072`, `attention.head_count=12`, `head_count_kv=12`, `context_length=4096`, `key_length=value_length=64`, `rope.freq_base=1e4`; tensors `blk.{0..19}.{attn_*,ffn_*}`; `token_embd.weight [768,32000]` (llama vocab placeholder), `emb_text.weight [768,248144]`, `emb_code.0.weight [768,6562]`, `head_code.0.weight [768,6562]`, `projector_semantic.*` and `projector_spk.*` (`linear1 [2048,768]`, `linear2 [768,768]`, biases), `projector_semantic_norm/spk_norm [768]` | 20L/768, 12 heads, ffn 3072; `num_vq=1`; `condition_type=tokens_and_hidden_merge`, `use_llm_tokens=true`, `llm_dim=2048`, `normalize_projected_hidden=l2_norm`, `num_spk_embs=0`, `disable_spk_emb=true` (`config.json:L171-L218`); 6562 code ids (0..6560 codec + eos 6561) |
| TTS projector (standalone) | `tts/MiniCPM-o-5_5-projector-F16.gguf` | `general.architecture=minicpmo-projector`; `linear1.weight [2048,768]`, `linear2.weight [768,768]`, biases | Duplicates one MLP projector already inside the TTS GGUF (`projector_semantic`); **load from the TTS GGUF tensors; treat this file as an alternate export [unverified which projector it mirrors]** |
| token2wav encoder | `token2wav-gguf/encoder.gguf` | `general.architecture=upsample_encoder_v2`; `embed.out.* [512,512]`, `after_norm [512]`, `pre_lookahead_layer.conv1/2 [4/3,512,512]`, conformer `encoders.*` (512 dim, 8 heads, ffn 2048) | Upsampling conformer encoder (512-dim, 3 conv upsample stages). Role (codec-token → mel) is inferred from the architecture name and stepaudio2 pipeline; token2wav source is not in the reference set **[inferred]** |
| token2wav flow matching | `token2wav-gguf/flow_matching.gguf` | `general.architecture=flow_matching`; `estimator.t_embedder.* [512]`, `estimator.in_proj [320,512]`, `estimator.blocks.*` (attn 512, q/k_norm 64, mlp 512→2048, conv k=3, `adaLN_modulation [512,4608]`) | DiT/flow estimator, 512 dim, 12+ blocks; condition dim 320, time+mel input |
| token2wav flow extras | `token2wav-gguf/flow_extra.gguf` | `general.architecture=flow_extra`; `input_embedding.weight [512,6561]`, `spk_embed_affine_layer [192,80]`+bias, `encoder_proj [512,80]`+bias | Codec-id embedding table = **6561 ids** (matches 0..6560 real audio tokens; eos 6561 is never embedded); speaker/encoder projections to 80 mel bins |
| token2wav vocoder | `token2wav-gguf/causal_hift.gguf` | `general.architecture=causal_hift`, `nsf_alpha=0.1`, `nsf_sigma=0.003`, `nsf_voiced_threshold=10.0`, `lrelu_slope=0.1`, `audio_limit=0.99`; `conv_pre [5,80,512]`, `ups.* [16/11/7,512→256→128→64]`, `source_downs/resblocks`, `m_source.l_linear [9,1]` | Causal HiFT vocoder, mel 80 → 24 kHz PCM |
| token2wav prompt cache | `token2wav-gguf/prompt_cache.gguf` | `general.architecture=t2w_prompt_cache`; tensors `prompt_cache.spk_cb [192,1]`, `conformer_cnn_cache [512,6,1]`, `conformer_att_cache [128,302,8,10]`, `estimator_cnn_cache [1024,2,80,2]`, `estimator_att_cache [128,302,640,2]` | Precomputed default-voice prompt cache (5 tensors, 302 prompt frames). No timestep metadata in any token2wav GGUF. |
| Vision (not used in audio mode) | `vision/MiniCPM-o-5_5-vision-F16.gguf` | `general.architecture=clip`; 459 tensors, patch 14, image 448, dim 1152, 27 layers | Present in snapshot; audio mode rejects frames (`cap_fc_duplex.py:L1117-L1118`) |

Notes:
- The main GGUF has no audio/TTS/vision weights. Load all required sub-GGUFs explicitly.
- `config.json` agrees with the GGUF metadata (`text_model_type=qwen3_5_moe_text`, `audio_config` Whisper-medium, `tts_config` llama 20L/768, `duplex_slot_protocol=true`).
- Embedding resize: the FC path may grow the LLM embedding table to `max_special_id+1` (`cap_fc_duplex.py:L630-L636,L1055`); for the 5.5 checkpoint `vocab_size=248168` already covers 248167.

---

## 2. Protocol special tokens

Every `SpecialTokenKey` in `fc_protocol.py:L50-L99` resolves to a unique fixed ID via the
naming rules in `_special_token_entry` (`fc_protocol.py:L120-L136`) applied to the tokenizer's
added-token display table, with four display renames (`fc_protocol.py:L102-L108`):

| ID | Raw tokenizer string | Display name used by protocol |
| --- | --- | --- |
| 248077 | `<unk>` | `<\|image_placeholder\|>` |
| 248096 | `<\|audio\|>` | `<\|audio_placeholder\|>` |
| 248114 | `<\|chunk_eos\|>` | `<\|spoken_slot_eos\|>` |
| 248143 | `<\|turn_eos\|>` | `<\|spoken_turn_eos\|>` |

Full machine-readable map: `jsrex/minicpm-ref/protocol_tokens.json` (47 keys, `missing: []`),
regenerated by `token_dump.py` from `tokenizer.ggml.tokens`. Verified: 47 unique IDs, each
present in GGUF `tokens[]` at that index with `token_type` 3 (control) or 4 (added non-control).

### 2.1 Token table (all 47 keys)

| Semantic key | ID | Display name | Raw token |
| --- | ---: | --- | --- |
| `im_start` | 248045 | `<\|im_start\|>` | same |
| `im_end` | 248046 | `<\|im_end\|>` | same |
| `audio_start` | 248070 | `<\|audio_start\|>` | same |
| `audio_end` | 248071 | `<\|audio_end\|>` | same |
| `unit_start` | 248094 | `<unit>` | same |
| `unit_end` | 248095 | `</unit>` | same |
| `user_video_slot_start` | 248144 | `<user_video_slot>` | same |
| `user_video_slot_end` | 248145 | `</user_video_slot>` | same |
| `image_start` | 248078 | `<image>` | same |
| `image_placeholder` | 248077 | `<\|image_placeholder\|>` | `<unk>` |
| `image_end` | 248079 | `</image>` | same |
| `slice_start` | 248088 | `<slice>` | same |
| `slice_end` | 248089 | `</slice>` | same |
| `user_audio_slot_start` | 248146 | `<user_audio_slot>` | same |
| `audio_placeholder` | 248096 | `<\|audio_placeholder\|>` | `<\|audio\|>` |
| `user_audio_slot_end` | 248147 | `</user_audio_slot>` | same |
| `input_event_slot_start` | 248148 | `<input_event_slot>` | same |
| `input_event_slot_end` | 248149 | `</input_event_slot>` | same |
| `tool_response_start` | 248066 | `<tool_response>` | same |
| `tool_response_end` | 248067 | `</tool_response>` | same |
| `tool_response_event_start` | 248150 | `<tool_response_event>` | same |
| `tool_response_event_end` | 248151 | `</tool_response_event>` | same |
| `standalone_event_start` | 248157 | `<standalone_event>` | same |
| `standalone_event_end` | 248158 | `</standalone_event>` | same |
| `tool_call_id_start` | 248152 | `<tool_call_id>` | same |
| `tool_call_id_end` | 248153 | `</tool_call_id>` | same |
| `tool_started` | 248154 | `<\|tool_started\|>` | same |
| `event_budget_reached` | 248155 | `<\|event_budget_reached\|>` | same |
| `tool_response_streaming` | 248156 | `<\|tool_response_streaming\|>` | same |
| `ai_spoken_slot_start` | 248159 | `<ai_spoken_slot>` | same |
| `ai_spoken_slot_end` | 248160 | `</ai_spoken_slot>` | same |
| `listen` | 248102 | `<\|listen\|>` | same |
| `speak` | 248103 | `<\|speak\|>` | same |
| `spoken_slot_eos` | 248114 | `<\|spoken_slot_eos\|>` | `<\|chunk_eos\|>` |
| `spoken_turn_eos` | 248143 | `<\|spoken_turn_eos\|>` | `<\|turn_eos\|>` |
| `tts_pad` | 248117 | `<\|tts_pad\|>` | same |
| `ai_non_spoken_slot_start` | 248161 | `<ai_non_spoken_slot>` | same |
| `ai_non_spoken_slot_end` | 248162 | `</ai_non_spoken_slot>` | same |
| `no_action` | 248163 | `<\|no_action\|>` | same |
| `think_start` | 248068 | `<think>` | same |
| `think_end` | 248069 | `</think>` | same |
| `tool_call_start` | 248058 | `<tool_call>` | same |
| `tool_call_end` | 248059 | `</tool_call>` | same |
| `non_spoken_eos` | 248164 | `<\|non_spoken_eos\|>` | same |
| `non_spoken_budget_reached` | 248165 | `<\|non_spoken_budget_reached\|>` | same |
| `non_spoken_hold` | 248166 | `<\|non_spoken_hold\|>` | same |
| `non_spoken_abort` | 248167 | `<\|non_spoken_abort\|>` | same |

Cross-check: `special_tokens_map.json` agrees on `<unk>`=unk, `<|im_start|>`=bos, `<|im_end|>`=eos,
`<|endoftext|>`=pad, and the `<unit>/</unit>`, `<|audio|>`, `<|listen|>`, `<|speak|>`,
`<|chunk_eos|>`, `<|tts_pad|>`, timbre list. The GGUF additionally exposes control tokens not
mapped to protocol keys (248044 `<|endoftext|>`, 248100 `<|tts_bos|>`, 248101 `<|tts_eos|>`,
248072..248076, 248097..248099, 248104..248142, etc.).

Traps:
- **248077 is both `tokenizer.ggml.unknown_token_id` and `image_placeholder`.** In the protocol it
  is a control token (`image_placeholder`), never a fallback unknown.
- Ordinary payload encoding must never emit any added/control token ID; `OrdinaryTokenizer` rejects
  such literals (`fc_protocol.py:L310-L336,L374-L385`).
- Token 248114 is `<|chunk_eos|>` in the raw tokenizer but `spoken_slot_eos` in FC.

---

## 3. Model input sequence (audio mode, no video)

### 3.1 System prefill

Built by `build_fc_system_prefill_plan` (`fc_protocol.py:L1611-L1690`) and materialized once
(`fc_protocol.py:L1693-L1718`, wired in `cap_fc_duplex.py:L1075-L1087`):

```
<|im_start|>  "system\n"  <segments...>  <tools block...>  <|im_end|>
```

- Exact token order: `IM_START` (248045), ordinary-encoded `"system\n"`, then each segment in order:
  - `SystemTextSegment`: ordinary-encoded text;
  - `SystemAudioSegment`: `AUDIO_START` (248070), audio embeddings (encoded non-streaming via
    `encode_audio_chunk`, `cap_fc_duplex.py:L715-L720`), `AUDIO_END` (248071).
- If `system.tools` is non-empty: append ordinary-encoded `preamble`, `definitions`, `guidelines`
  from the tool serializer (`fc_protocol.py:L1679-L1683`; see §6).
- Terminates with `IM_END` (248046). Note: **no trailing newline** after `im_end` and no
  `im_start|assistant` wrapper; the FC timeline starts directly with the first unit.
- `prepare()` resets streaming state, clears LLM/audio KV caches, warms token2wav if audio is
  requested (`cap_fc_duplex.py:L1054-L1074`).

Default system prefixes are in `cap_fc_duplex.py:L994-L997` (zh/en, with/without video); they are
plain text and optional.

### 3.2 Per-unit input and output frame

One unit = ~1 second. `streaming_prefill` (`cap_fc_duplex.py:L1098-L1155`) then
`streaming_spoken_generate` (`L1157-L1399`), `streaming_non_spoken_generate` zero or more times
(`L1416-L1547`), `finalize_unit` (`L1549-L1564`). Example loop: model README L560-L600; stage loop:
`README.md` L432.

```mermaid
flowchart TD
    A[UNIT_START 248094] --> B{audio present?}
    B -- yes --> C[USER_AUDIO_SLOT_START 248146]
    C --> D["N x AUDIO_PLACEHOLDER 248096 (N=10 per 1s)"]
    D --> E[USER_AUDIO_SLOT_END 248147]
    B -- no --> F{events?}
    E --> F
    F -- yes --> G["INPUT_EVENT_SLOT_START ... INPUT_EVENT_SLOT_END 248148/248149"]
    F -- no --> H
    G --> H[AI_SPOKEN_SLOT_START 248159]
    H --> I["MODEL: listen | speak ... | tts_pad"]
    I --> J[AI_SPOKEN_SLOT_END 248160]
    J --> K[AI_NON_SPOKEN_SLOT_START 248161]
    K --> L["MODEL: no_action | think span | tool_call span(s) | non_spoken_eos"]
    L --> M[AI_NON_SPOKEN_SLOT_END 248162]
    M --> N[UNIT_END 248095]
```

Framework-fed tokens vs model-generated tokens are fixed by the FSM (`_FRAME_NEXT`,
`fc_protocol.py:L1156-L1165`): every boundary token above is emitted by the framework, never
sampled by the model under constrained decoding.

Concrete token sequence for one listen unit (from `fsm_sim.py`, 22 tokens; unit prefill tokens
shown after system):
`248045, 248046, 248094, 248146, 248096×10, 248147, 248159, 248102, 248160, 248161, 248163, 248162, 248095`.

Implementation details:
- `streaming_prefill` requires 16000 Hz for audio (`cap_fc_duplex.py:L1112-L1115`); audio mode
  rejects `frame_list` (`L1117-L1118`).
- Audio placeholder ids are appended to `output_ids` for trace/render only; audio embeddings are
  fed straight to the decoder (`cap_fc_duplex.py:L658-L676,L678-L690`). `n_audio` tokens are the
  actual encoder count (expected 10; warns if not, `L666-L671`).
- `streaming_prefill` ends by feeding `AI_SPOKEN_SLOT_START` with `return_logits=True`, yielding
  `self._spoken_logits` (`L1152-L1153`). Tools/events are fed before that token (`L1150-L1151`).
- `finalize_unit`: if the non-spoken slot is still open it emits
  `NON_SPOKEN_BUDGET_REACHED` + `AI_NON_SPOKEN_SLOT_END`; if the spoken slot is still open it
  closes it; then `UNIT_END` and advances the unit index (`L1549-L1564`).

---

## 4. Protocol FSM (`fc_protocol.py`)

### 4.1 Phases and frame transitions

`Phase` enum `L1129-L1140`, `SpokenStep` `L1143-L1148`, `_State` `L1215-L1226`,
`_FRAME_NEXT` `L1156-L1165`, `_advance_frame` `L1379-L1401`:

| Current phase | Framework symbol | Next phase |
| --- | --- | --- |
| `BEFORE_SYSTEM` | `Abstract.SYSTEM_PREFILL` | `BETWEEN_UNITS` |
| `BETWEEN_UNITS` | `UNIT_START` (248094) | `UNIT_OPEN` (unit_index++) |
| `UNIT_OPEN` | `Abstract.UNIT_PREFILL` | `PREFILLED` |
| `PREFILLED` | `AI_SPOKEN_SLOT_START` (248159) | `SPOKEN` (spoken=FIRST, records `turn_open_at_slot_start`) |
| `SPOKEN_DONE` | `AI_SPOKEN_SLOT_END` (248160) | `SPOKEN_CLOSED` |
| `SPOKEN_CLOSED` | `AI_NON_SPOKEN_SLOT_START` (248161) | `NON_SPOKEN` (new slot local, inherits `wrapper`) |
| `NON_SPOKEN_DONE` | `AI_NON_SPOKEN_SLOT_END` (248162) | `NON_SPOKEN_CLOSED` |
| `NON_SPOKEN_CLOSED` | `UNIT_END` (248095) | `BETWEEN_UNITS` |
| `BETWEEN_UNITS` | `Abstract.SESSION_END` (not from `options()`) | `ENDED` |

`Abstract` symbols (`fc_protocol.py:L1102-L1108`): `ORDINARY`, `SYSTEM_PREFILL`, `UNIT_PREFILL`,
`SESSION_END`. Session end is legal only in `BETWEEN_UNITS` with no open wrapper and
`unit_index >= 0` (`L1246-L1247,L1323-L1332`).

Actor rules: framework symbols are forced; model steps only occur in `SPOKEN`/`NON_SPOKEN`
(`options()` `L1235-L1244`). A token not in the allowed pool raises `ProtocolViolation` with a
code from `_classify` (`L1445-L1476`: `framework_token_by_model`, `model_token_by_framework`,
`special_without_semantic_key`, `listen_during_open_turn`, `tts_pad_without_open_turn`,
`tts_pad_without_speak`, `tts_pad_at_turn_start`, `ordinary_before_opener`,
`stream_opened_before_close`, `aggregate_kind_changed`, `end_without_stream`, `not_allowed`).

### 4.2 Spoken slot rules

Model option sets (`_spoken_model_options`, `L1348-L1363`), state changes (`_advance_spoken`,
`L1403-L1417`). Config default `tts_pad_protocol="revised"` (`FsmConfig`, `L1168-L1172`).

| State | revised model options | legacy model options |
| --- | --- | --- |
| `SpokenStep.FIRST`, no open turn | `{LISTEN, SPEAK}` | `{LISTEN, SPEAK}` |
| `SpokenStep.FIRST`, turn open | `{SPEAK}` only | `{SPEAK, TTS_PAD}` |
| `SPEAK_NO_TEXT` (`turn_open_at_slot_start=False`) | `{ORDINARY, SPOKEN_TURN_EOS}` | `{ORDINARY, SPOKEN_TURN_EOS}` |
| `SPEAK_NO_TEXT` (`turn_open_at_slot_start=True`) | `{ORDINARY, SPOKEN_TURN_EOS, TTS_PAD}` | `{ORDINARY, SPOKEN_TURN_EOS}` |
| `SPEAK_TEXT` | `{ORDINARY, SPOKEN_TURN_EOS, SPOKEN_SLOT_EOS}` | same |
| `AFTER_TURN_EOS` | `{SPOKEN_SLOT_EOS}` | same |
| `AFTER_PAD` (revised only) | `{SPOKEN_SLOT_EOS}` | n/a (legacy TTS_PAD ends slot) |

Transitions:
- `LISTEN` → `SPOKEN_DONE` (slot closes by framework); turn stays closed.
- `SPEAK` → `turn_open=True`, step `SPEAK_NO_TEXT`.
- `ORDINARY` → step `SPEAK_TEXT`.
- `SPOKEN_TURN_EOS` → `turn_open=False`, step `AFTER_TURN_EOS`; must be followed by
  `SPOKEN_SLOT_EOS`.
- `SPOKEN_SLOT_EOS` → `SPOKEN_DONE` (turn state preserved).
- `TTS_PAD`: in legacy allowed only at FIRST with an open turn and immediately `SPOKEN_DONE`
  (acts as terminator); in revised allowed only at `SPEAK_NO_TEXT` when
  `turn_open_at_slot_start=True`, and moves to `AFTER_PAD`, so `TTS_PAD` and `SPOKEN_TURN_EOS`
  never share a slot (`state_label`, `L1272-L1294`).
- `LISTEN` during an open turn is illegal (`L1454-L1456`).

Runtime behavior (`cap_fc_duplex.py:L1157-L1399`):
- Terminators `terms`: `SPOKEN_SLOT_EOS` → `"spoken_slot_eos"`, `SPOKEN_TURN_EOS` →
  `"spoken_turn_eos"`, `LISTEN` → `"listen"`; legacy adds `TTS_PAD` → `"tts_pad"` (`L1245-L1251`).
- `AI_SPOKEN_SLOT_END` observed during generation ends the loop with reason
  `"ai_spoken_slot_end"` and is *not* re-emitted by `_close_spoken_slot` unless a terminator flag
  applies (`L1328-L1330,L1401-L1407`). The FSM treats this token as framework-only, so under
  constrained decoding the model can never select it; under `raise_protocol_error` the runtime
  accepts it (a quirk — see §9).
- If `max_tokens` is reached without a terminator (`reached_max`): runtime appends
  `SPOKEN_SLOT_EOS` then `AI_SPOKEN_SLOT_END` (`L1356-L1364,L1401-L1407`). If `turn_eos` was set,
  `SPOKEN_SLOT_EOS` is also appended before closing (`L1364`).
- `_spoken_turn_open` is mutated at the runtime level on SPEAK/SPOKEN_TURN_EOS (`L1333-L1336`) and
  mirrors FSM `turn_open`.

First-step listen/speak decision (`L1226-L1312`):
1. `force_listen`: if this is one of the first `force_listen_count` calls and no turn is open →
   emit `LISTEN`, decision `"forced_listen"`.
2. `ls_decision_mode="binary"`: compute `p_speak = softmax([logit_listen, logit_speak])[1]`
   (`L1255-L1257`). If turn is open: revised → locked `SPEAK` (`binary_locked_speak`); legacy →
   compare `logit_speak` vs `logit_tts_pad`, emit the larger (`binary_locked_speak` /
   `binary_tts_pad`). If turn closed: `SPEAK` iff `p_speak > speak_threshold`
   (`binary_speak` / `binary_listen`) (`L1265-L1277`).
3. Otherwise (`legacy` decision mode): if constrained decoding produced a forced token use it
   (`forced_speak`/`forced_other`, `L1278-L1281`); else apply `listen_prob_scale` (adds
   `log(scale)` to the listen logit) and `listen_top_k` (force listen if fewer than `k` logits are
   above the listen logit) only when the turn is closed, then sample (`L1282-L1304`). Decision
   labels: `sampled_listen`/`sampled_speak`/`sampled_tts_pad`/`sampled_other`.
4. Steps `index > 0` always sample (or take the constrained forced token); text repetition penalty
   applies only to ordinary text (`L1313-L1327`).
- `speak_threshold` validation: `(0,1)`; `listen_prob_scale > 0`; `listen_top_k >= 1`;
  `force_listen_count >= 0` (`cap_fc_duplex.py:L112-L145`). Defaults of `LSDecisionConfig`
  (threshold/log_prob/mode) live in `utils.py` which is **not** in the reference file set
  **[unverified]**; `FcDuplex` defaults are `ls_decision_mode=None`, `speak_threshold=None`,
  `ls_log_prob=None`, `listen_prob_scale=1.0`, `listen_top_k=None`, `force_listen_count=0`
  (`cap_fc_duplex.py:L279-L284,L294-L307`).

### 4.3 Non-spoken slot rules

Model options (`_non_spoken_model_options`, `L1365-L1377`), transitions (`_advance_non_spoken`,
`L1419-L1443`). `_SlotLocal` tracks `first`, `cur` (`"think"`/`"tool_call"`), `closed`, `n_decode`
(`L1208-L1212`).

| Condition | Model options |
| --- | --- |
| Wrapper open (`cur="tool_call"`, `wrapper_payload=0`) | `{ORDINARY}` only (must write payload before closing) |
| Wrapper open (any other) | `{ORDINARY, closer}` (`THINK_END` or `TOOL_CALL_END`) |
| First step, `eos_owed` | `{NON_SPOKEN_EOS}` + openers (if `allow_multi_wrapper_per_slot`) |
| First step, no open stream, no `eos_owed` | `{NO_ACTION, THINK_START, TOOL_CALL_START}` |
| After a wrapper closed | `{NON_SPOKEN_EOS}` + openers (if multi-wrapper allowed) |
| Non-first, wrapper open | `{ORDINARY, closer}` |

- `FsmConfig.allow_multi_wrapper_per_slot=True` (`L1170`): openers (`THINK_START`,
  `TOOL_CALL_START`) are allowed after a wrapper closes; with `False` only one wrapper kind per
  slot and `aggregate_kind_changed` violation (`L1472-L1473`).
- `ORDINARY` outside a wrapper is illegal (`ordinary_before_opener`, `L1468-L1469`).
- `NO_ACTION` or `NON_SPOKEN_EOS` resets wrapper/eos_owed and moves to `NON_SPOKEN_DONE`.
- Opener sets `cur`, resets `wrapper_payload=0`, `eos_owed=False`.
- `THINK_END`/`TOOL_CALL_END` closes matching wrapper, sets `wrapper=None`, `eos_owed=False`,
  increments `closed`.
- `ORDINARY` increments `wrapper_payload`.
- `NON_SPOKEN_BUDGET_REACHED` (framework option when `n_decode >= 1`, `L1242`): carries
  `wrapper = ns.cur` across the unit boundary; if no wrapper was open, sets `eos_owed=True` and
  `wrapper_payload=0`, then `NON_SPOKEN_DONE` (`L1422-L1428`). On the next unit, the slot local is
  initialized with `cur=s.wrapper` (`L1396`), so an unfinished think/tool_call continues across
  units; an `eos_owed` unit must emit `NON_SPOKEN_EOS` (or open a new wrapper) first.

Runtime behavior (`cap_fc_duplex.py:L1416-L1547`):
- `streaming_non_spoken_generate` opens the slot on first call by feeding
  `AI_NON_SPOKEN_SLOT_START` once (`L1409-L1414`).
- Natural terminators during decode: `NON_SPOKEN_EOS` → `"eos"`, `NO_ACTION` → `"no_action"`,
  `NON_SPOKEN_ABORT` → `"abort"` (`L1465-L1469`). `AI_NON_SPOKEN_SLOT_END` observed from the model
  terminates with `"eos"` (`L1495-L1497`).
- Spans: when mode is None and `THINK_START`/`TOOL_CALL_START` is sampled, enter `"think"` or
  `"tool_call"` (`L1501-L1508`). Ordinary tokens accumulate in `_think_buf` or `_tool_call_buf`;
  `THINK_END` appends `{"type":"think","text":...}`; `TOOL_CALL_END` appends
  `{"type":"tool_call","wire":...,"tool_call":_safe_deserialize_tool_call(wire)}` (`L1509-L1527`).
- `close_reason` path (`L1431-L1445`): `eos`→`NON_SPOKEN_EOS`, `no_action`→`NO_ACTION`,
  `budget_reached`→`NON_SPOKEN_BUDGET_REACHED`, `hold`→`NON_SPOKEN_HOLD`,
  `abort`→`NON_SPOKEN_ABORT`; feeds that token and immediately closes the slot.
- If the loop ends without a terminator, `terminated=False`; the caller must call again with
  `close_reason="budget_reached"` (README L510-L515). `finalize_unit` does this automatically for
  an open slot (`L1553-L1554`).
- Non-spoken generation passes `decode_mode` (fallback `non_spoken_decode_mode` → `decode_mode`)
  and applies repetition penalty only inside `"think"` (`L1447-L1494`).
- **FSM gap:** `non_spoken_hold`/`non_spoken_abort` exist as special tokens and runtime
  `close_reason`s, but they are not in `_non_spoken_model_options`/frame options and
  `_advance_non_spoken` does not handle them (`L1365-L1377,L1419-L1443`). Feeding them through a
  live `ProtocolFsm`/symbolizer would raise `ProtocolViolation`. See §9.

### 4.4 Budgets and close behavior

| Setting | Value | Source |
| --- | --- | --- |
| `max_spoken_tokens` (FC / no-FC) | 24 / 20 | model README L244; `cap_fc_duplex.py:L1159` default `max_tokens=24`; README scenario L566 |
| Non-spoken budget | 45 when listened, 25 when speaking | README L510, L574; `cap_fc_duplex.py:L1419` signature default is only `1` (caller supplies) |
| Spoken over budget | runtime appends `SPOKEN_SLOT_EOS` then `AI_SPOKEN_SLOT_END` | `cap_fc_duplex.py:L1356-L1364,L1401-L1407` |
| Non-spoken over budget | `NON_SPOKEN_BUDGET_REACHED` then `AI_NON_SPOKEN_SLOT_END` | `cap_fc_duplex.py:L1431-L1445,L1534-L1537,L1553-L1554` |
| Spoken / non-spoken defaults | `decode_mode=greedy`, `decoding_policy=raise_protocol_error`, `tts_pad_protocol=revised` | README L244; `cap_fc_duplex.py:L295-L318` |
| Sampling (when enabled) | temperature 0.7, top_k 100, top_p 0.8, repetition penalty 1.05, window 512 | `cap_fc_duplex.py:L294-L307` |

### 4.5 Decoding policies

- `raise_protocol_error`: `_constrained_for` returns `None`, no logit masking
  (`cap_fc_duplex.py:L722-L738`). The FSM is not advanced inline by the sampler; protocol
  validation is expected from `ProtocolFsm.advance`/`IncrementalSymbolizer.sync`
  (`fc_protocol.py:L1321-L1346,L1515-L1546`), which raise `ProtocolViolation` with a code and
  state snapshot.
- `constrained_decoding`: `_ConstrainedDecoding.step` (`cap_fc_duplex.py:L204-L231`):
  - syncs the real `ProtocolFsm` over `output_ids` (framework tokens included); a violation in the
    sequence raises `ConstrainedDecodingError("desync", ...)` (`L209-L219`).
  - if `StepOptions.forced` is a model symbol, returns that token id and leaves logits untouched
    (`L221-L224`).
  - if there are no model options, raises `ConstrainedDecodingError("no_model_option", ...)`
    (`L225-L229`).
  - otherwise masks logits additive: allowed ordinary ids keep 0.0 (`_ordinary`, `L174-L186`), each
    allowed special gets 0.0, everything else `-inf` (`_mask`, `L188-L202`).
- The `tts_pad_protocol` cannot change mid-session under constrained decoding (raises,
  `cap_fc_duplex.py:L729-L737`).

### 4.6 `tts_pad_protocol` legacy vs revised

| Behavior | `revised` (default) | `legacy` |
| --- | --- | --- |
| FIRST with open turn | only `SPEAK` | `SPEAK` or `TTS_PAD` |
| `TTS_PAD` placement | only `SPEAK_NO_TEXT` when `turn_open_at_slot_start` | FIRST with open turn; ends the slot |
| After `TTS_PAD` | `AFTER_PAD` → only `SPOKEN_SLOT_EOS` | slot already done |
| `TTS_PAD` terminator | not a terminator (`terms` excludes it) | terminator (`"tts_pad"`) |
| Violations | `tts_pad_without_speak`, `tts_pad_at_turn_start` | `tts_pad_without_open_turn` |
| TTS condition special-casing | `SPOKEN_TURN_EOS` still triggers TTS condition when `append_text_eos` | legacy disables `append_text_eos` (`cap_fc_duplex.py:L148-L149,L951-L957`) |

---

## 5. Audio input pipeline

Format: 16 kHz mono float32 PCM (`AUDIO_SAMPLE_RATE=16000`, `fc_protocol.py:L47`;
`streaming_prefill` enforces it, `cap_fc_duplex.py:L1112-L1115`).

### 5.1 Streaming mel (`StreamingMelProcessorExact`, `processing_minicpmo.py:L780-L1018`)

Constants used by FC (`cap_fc_duplex.py:L289-L292,L645-L656`; also `cap_duplex` L132-L135):

| Parameter | Value | Effect |
| --- | --- | --- |
| `chunk_ms` | 1000 | `chunk_samples=16000`, `chunk_frames=100` (hop 160) (`processing_minicpmo.py:L813-L814`) |
| `first_chunk_ms` | 1035 | raw 16560 samples, aligned down to hop 160 → **16480 samples = 1030 ms** (`L816-L819`) |
| `cnn_redundancy_ms` | 20 | 320 samples → **2 frames** redundancy before+after each core chunk (`L822-L825`) |
| sample rate / n_fft / hop / n_mels | 16000 / 400 / 160 / 80 | `L795-L798`; audio GGUF `n_fft=201` is the 201-bin mel filter width (`filters [80,201]`) |
| sliding window | trigger 30 s, stride 10 s, keep ≥1 s | `cap_fc_duplex.py:L651-L653`; `processing_minicpmo.py:L879-L922` |

Algorithm (`processing_minicpmo.py:L924-L993`):
- Append the chunk to a persistent buffer; extract the *entire* mel from the buffer with the
  same `MiniCPMAAudioProcessor` as offline (`_extract_full`, `L850-L868`).
- Log-norm floor: buffer < 5 s → fixed `log_floor_db=-10`; ≥ 5 s → dynamic `dynamic_range_db=8`
  (`L856-L861`); mel = `(max(log10(mel), floor)+4)/4` (`MiniCPMAAudioProcessor`, `L700-L773`).
- Only "stable" frames are eligible: `stable_T = floor((L - n_fft/2)/hop) + 1` (`L870-L877`).
- Each chunk has a core window `[last_emitted, last_emitted + chunk_frames)` in global frames;
  the tick fires when stable frames cover `core_end + cnn_redundancy_frames`
  (`L941-L948`). It emits `[core_start - 2, core_end + 2)` = normally **104 mel frames** per 1 s
  unit (first/last edges clipped), then advances `last_emitted` by `chunk_frames` only
  (`L946-L957`). Buffers left over are returned by `flush()` (`L979-L993`).
- This "recompute full buffer each chunk" is exact w.r.t. offline mel (by design, `L780-L788`).

### 5.2 Encoder and audio tokens

- Encoder: Whisper-medium (`MiniCPMWhisperEncoder`) + `MultiModalProjector` + `AvgPool1d(5,5)`
  (`config.json:L142,L146-L170`; `modeling_minicpmo.py:L160-L165,L1686-L1942`).
- Input to encoder: `[1, 80, F]` mel frames. Conv1 stride 1, conv2 stride 2 GELU → length
  `(F-1)//2 + 1`; pool 5 → `(enc_len - 5)//5 + 1` output embeddings (`modeling_minicpmo.py:L479-L487,L1803-L1806,L681-L683`).
  For 104 mel frames: conv2 gives 52 positions; streaming extra-context removal drops 1 prefix +
  1 suffix convolution frame → 50 encoder positions → **10 pooled token embeddings** of 2048-dim.
  This is why an audio unit carries **10 `AUDIO_PLACEHOLDER` tokens** (`cap_fc_duplex.py:L666-L672`).
- Streaming KV cache (`get_audio_embedding_streaming`, `modeling_minicpmo.py:L587-L702`):
  - `self.audio_past_key_values` persists across units within a session and is reset in
    `prepare()`/`reset_session()` (`cap_fc_duplex.py:L897-L898,L1057`).
  - Attention mask is all zeros `[1,1,current_seq,past+current]` — current positions attend
    bidirectionally to all cached past and current positions (`L633-L655`).
  - Positional embeddings are sliced by cached length; if `cache_len + new_len >= 1500`
    (the 1500 positional table) the cache is reset (`L624-L631,L1831-L1856`).
  - Projection then average pooling, then trim to computed output lengths
    (`L677-L698`).
  - `use_extra_context=True` with `prefix_extra_frames`/`suffix_extra_frames` removes convolution
    edge frames after conv2 (`L1814-L1828`); older online path sets prefix 0/2, suffix 2
    (`processing_minicpmo.py:L1492-L1496`).
- `whisper_encoder_mode` ∈ `{"legacy","streaming_fix"}` (`cap_fc_duplex.py:L81,L1105-L1111`);
  FC default is `"streaming_fix"` (`L287,L892`), which routes `_feed_audio` through
  `_feed_audio_streaming` (`L681-L682`) and the streaming mel + KV-cache path. `legacy` uses
  offline `encode_audio_chunk` (`L683-L690`).
- System audio segments are encoded offline via `encode_audio_chunk` (`cap_fc_duplex.py:L715-L720`).
- Embedded audio replaces placeholder embeddings at `audio_bounds` in the non-FC forward path
  (`modeling_minicpmo.py:L794-L853`); the FC decoder feeds encoder embeddings directly while
  appending placeholder ids to the trace (`cap_fc_duplex.py:L672-L673`).

---

## 6. Tool calling in FC mode

### 6.1 System tools block (FC serializer — differs from `chat_template.jinja`)

`tool_format` defaults to `"minicpm4_xml"` (`cap_fc_duplex.py:L308`); serializer is
`ToolSerializerMiniCPM4Xml` (`fc_protocol.py:L916-L1011`):

- `preamble` (`L919`): `"You are provided with function signatures within <tools></tools> XML tags:\n"`
- `definitions` (`L920,L816-L824`): `"<tools>\n"` + JSON array of OpenAI tool definitions
  (`model_dump(exclude_none=True)`, compact `ensure_ascii=False`, `allow_nan=False`) + `"\n</tools>\n"`
- `guidelines` (`L921-L930`): `"\nTool usage guidelines:\n..."` describing
  `<function name="..."><param name="...">...</param></function>` and CDATA for multi-line/<& values.
- Appended as ordinary tokens in the order preamble, definitions, guidelines after system
  segments and before `IM_END` (`fc_protocol.py:L1679-L1685`).
- Tool definitions are validated as OpenAI schema, all properties must declare `type` or
  `anyOf`/`oneOf`, local `$ref` only, no circular refs (`fc_protocol.py:L517-L674`).

**Do not confuse formats.** `chat_template.jinja` (simplex path) writes `# Tools ... <tools>` and
`<function=name>\n<parameter=name>` (`chat_template.jinja:L32-L47,L92-L116`). The FC runtime uses
the serializer above, whose tool-call wire format is attribute-style XML (next section).

### 6.2 Tool-call wire format (model output in non-spoken slot)

Emitted between `TOOL_CALL_START` (248058) and `TOOL_CALL_END` (248059):

```xml
<function name="get_weather"><param name="city">Paris</param></function>
```

- Serialization (`fc_protocol.py:L939-L958`): `<function name={quoteattr(name)}>`, then one
  `<param name={quoteattr(pname)}>body</param>` per argument, then `</function>`.
  - Values: strings verbatim, other JSON via `json.dumps(ensure_ascii=False, allow_nan=False)`
    (`L960-L964`).
  - Body encoding (`L906-L913`): if `\r` or `]]>` → XML-escape and `\r`→`&#13;`; if `<`, `&`, or
    newline → CDATA; else raw. XML-illegal control chars are rejected (`L895-L903,L943-L953`).
- Deserialization (`L966-L1011`): parse with ElementTree; root must be `<function name="...">`;
  name must match the selected definition; child elements must be `<param name="...">` with names
  in the definition's `properties`; values are cast by declared JSON Schema (`cast_by_schema`,
  `L689-L803`: supports `$ref`, `anyOf`/`oneOf`, null/string/boolean/integer/number/array/object);
  required/constraints validated with jsonschema (`L643-L657`).
- `_safe_deserialize_tool_call` (`cap_fc_duplex.py:L584-L628`) returns
  `{"wire": str, "name": str|None, "arguments": dict|None, "error": str|None}`. It discovers the
  definition by regex `name="..."` (or JSON `"name"`), errors if unknown name, if multiple
  definitions and no name, or if no definitions; exceptions are captured as strings, never raised.

### 6.3 Event / tool-result input slot

Tool results and standalone events are fed inside each unit before the spoken slot
(`cap_fc_duplex.py:L1150-L1151`) by `_event_ids` (`L547-L582`):

```
INPUT_EVENT_SLOT_START (248148)
  per item:
    standalone:  STANDALONE_EVENT_START, text, STANDALONE_EVENT_END
    tool event:  TOOL_RESPONSE_EVENT_START,
                 TOOL_CALL_ID_START, <call_id>, TOOL_CALL_ID_END,
                 (started: TOOL_STARTED, TOOL_RESPONSE_EVENT_END)
                 (else:    TOOL_RESPONSE_START, <content>, TOOL_RESPONSE_END, TOOL_RESPONSE_EVENT_END)
INPUT_EVENT_SLOT_END (248149)
```

- Accepted wire fields per event: dict with `type`/`event` (default `"tool_response"`),
  `call_id`/`id`/`tool_call_id` (required), `content`/`response`; or a `(call_id, raw)` tuple
  (`L557-L563`). `type == "standalone_event"` uses `content` (`L552-L556`).
- `type` in `("tool_started","started")` emits the `TOOL_STARTED` variant (`L571-L575`).
- Content normalization (`normalize_tool_response_content`, `fc_protocol.py:L677-L686`):
  `None`→`"null"`, `str` verbatim, `dict`/`list`→JSON.
- Result wire (`decode_output_ids`, `cap_fc_duplex.py:L1566-L1712`): per-unit `spoken_text`,
  `is_listen`, `non_spoken_terminator` (`eos`/`no_action`/`budget_reached`/`hold`/`abort`),
  `raw_non_spoken`; global `think_text`, `tool_calls` (from `_safe_deserialize_tool_call`),
  `output_ids`, `output_render` (special tokens rendered by display name, `L517-L529`).
- `streaming_non_spoken_generate` returns `closed_spans` (think/tool_call spans as they close)
  plus `token_ids`, `terminated`, `close_reason`, `text`; `finalize_unit` returns `closed_spans`
  merged from the unit info (`cap_fc_duplex.py:L1538-L1564`).

---

## 7. TTS and audio output pipeline

### 7.1 When speech is produced

- `generate_audio` toggles TTS (`cap_fc_duplex.py:L405-L406,L959-L991,L1064-L1074`). When true, a
  `tts_prompt_audio_path` reference WAV (16 kHz mono) is required (`L970-L971,L1072-L1073`).
- During `streaming_spoken_generate`, tuples `(tid, hidden, turn_eos)` are appended to `tts_results`
  when (`L1347-L1352`):
  - `is_speaking` and `tid` is not a special token (text tokens after a `SPEAK`), or
  - `tid == TTS_PAD`, or
  - `tid == SPOKEN_TURN_EOS` (unless legacy TTS-condition flag).
  `is_speaking` is sticky once `SPEAK` is seen; `turn_eos` is sticky once `SPOKEN_TURN_EOS` is
  seen (`L1333-L1339`).
- `_spoken_audio` returns empty if `not generate_audio or (not results and not end_of_turn)`
  (`L968-L969`); it calls `synthesize_tts_unit(..., max_new_token=26)` (`L981-L991`), using
  `build_tts_condition(..., append_text_eos=not legacy)` (`L951-L957`).
- `synthesize_tts_unit` itself is in `utils.py` (not in reference set) **[unverified exact
  per-unit chunking]**. The non-streaming analog plus config pins the TTS input layout:
  `[merged_text_embeds | text_eos_embed | audio_bos_embed]` (`modeling_minicpmo.py:L1401-L1403`).
  Speaker embedding channel is disabled for 5.5 (`num_spk_embs=0`, `disable_spk_emb=true`,
  `config.json:L198-L199`; `modeling_minicpmo.py:L1325-L1345`).

### 7.2 TTS LM

- Architecture: Llama 20 layers, 768 hidden, 12 heads, ffn 3072, `num_vq=1` (`config.json:L171-L218`,
  `tts/*-tts-F16.gguf` metadata).
- Condition (`condition_type="tokens_and_hidden_merge"`, `use_llm_tokens=true`):
  `emb_text[llm_tokens] + projector_semantic(llm_hidden)` with L2 normalization
  (`normalize_projected_hidden=l2_norm`), then `text_eos_token_id=248101`, then
  `audio_bos_token_id=248100` (`config.json:L176-L207`; `modeling_minicpmo.py:L1347-L1403,L1302-L1310`).
  `emb_text` covers 248144 text tokens (`emb_text.weight [768,248144]`), so the two control ids are
  valid embeddings.
- Generation: at `t=0` the Llama backbone consumes the whole condition embeds and predicts the
  first audio token; for `t>0` it consumes `emb_code[0](prev_token)` at position
  `condition_len + t - 1` (`modeling_minicpmo.py:L2144-L2177`). `head_code` projects 768→6562.
  Per step one token is sampled (multinomial; sampling params: temperature 0.8, repetition
  penalty 1.05 in FC defaults `cap_fc_duplex.py:L310-L311`), EOS = `num_audio_tokens - 1 = 6561`
  (`modeling_minicpmo.py:L1412-L1416`). `max_new_token=26` per unit (`cap_fc_duplex.py:L988`).
- Audio code range: `num_audio_tokens=6562`, so valid sampled ids are 0..6561 with 6561 = EOS and
  0..6560 the real codec vocabulary (confirmed by `flow_extra.input_embedding [512,6561]`).
  `emb_code`/`head_code` both have 6562 rows including the EOS slot.

### 7.3 token2wav (codec tokens → 24 kHz PCM)

Reference pipeline (`modeling_minicpmo.py:L321-L342,L1435-L1463,L1469-L1520`; `config.json:L207-L218`):

1. **Encoder** (`encoder.gguf`, `upsample_encoder_v2`): codec token embeddings → conformer encoder →
   80-bin mel features; includes a `pre_lookahead_layer` conv (`conv1` kernel 4 / `conv2` kernel 3;
   cf. `s3_stream_prelook_size=3`, `config.json:L217` — lookahead semantics **[inferred]**).
   Produces causal mel frames for flow matching.
2. **Flow matching** (`flow_matching.gguf`, `flow_extra.gguf`): DiT/estimator predicts mel from
   codec tokens + speaker/prompt conditioning. `flow_extra` supplies the 6561-entry codec
   embedding table and `spk_embed_affine_layer`/`encoder_proj` to 80 mel dims. The prompt
   reference WAV is embedded through `spk_cb`/prompt caches.
3. **Prompt cache / voice**: `set_stream_cache(prompt_wav_path)` returns `flow_cache_base` and
   `hift_cache_base` which are cloned into `token2wav_cache` (`modeling_minicpmo.py:L1469-L1492`);
   the shipped default lives in `prompt_cache.gguf` (5 tensors: `spk_cb`, `conformer_cnn_cache`,
   `conformer_att_cache`, `estimator_cnn_cache`, `estimator_att_cache`; 302 prompt frames). The
   FC runtime warms this cache per session before units (`cap_fc_duplex.py:L941-L949,L1071-L1074`).
4. **Vocoder** (`causal_hift.gguf`, `arch=causal_hift`): causal HiFT upsamples 80-bin mel to
   **24 kHz** PCM. `audio_limit=0.99`, `nsf_*` source parameters are in the GGUF KV.
   Model README L260 states output audio is 24 kHz float32.

Knobs in `FcDuplex` (`cap_fc_duplex.py:L265-L316,L911-L922`):

| Knob | FC default | Meaning |
| --- | --- | --- |
| `t2w_silence_prefix` | 3 | Prepends N× silence codec token 4218 at each turn start (`cap_duplex.py:L80-L81`; 4218 = s3tokenizer silence, 0.04 s/token) |
| `t2w_mel_flat_prefix` | True | Flatten the first mel frames of each turn to flat silence mel |
| `t2w_mel_flat_frames` | 2 | Number of frames flattened (0 = whole prefix) |
| `t2w_seam_notch_half_ms` | 30.0 | Raised-cosine dip centered on the silence-prefix/first-token junction; 0 disables |
| `first_flush_min` / `short_turn_pad_to` / `left_pad_non_final_to_1s` / `flush_empty_final_chunk` | None / 0 / False / False | FC flush policy differ from `MiniCPMODuplex` (`cap_duplex.py:L315-L326`); documented rationale in `cap_duplex.py:L104-L123` |
| `n_timesteps` | not set by FC (`None`) | Reference defaults: 10 (`config.json:L216` `s3_stream_n_timesteps=10`; `cap_duplex.py:L131`; `init_tts` default 10 `modeling_minicpmo.py:L321`) |

**Unverified / risk:** the task brief mentions a "5 DiT steps" streaming-vocoder constraint. No
`5` timestep constant exists in the reference files; `prompt_cache.gguf` has 5 *tensors* (not
steps). Reference uses 10 flow timesteps. Verify against the upstream token2wav model card /
llama.cpp-omni before hardcoding; keep `n_timesteps` configurable with default 10 until confirmed.

Prompt-cache tensor shapes (`prompt_cache.gguf`): `spk_cb [192,1]`,
`conformer_cnn_cache [512,6,1]`, `conformer_att_cache [128,302,8,10]`,
`estimator_cnn_cache [1024,2,80,2]`, `estimator_att_cache [128,302,640,2]`.

---

## 8. Implementation stages for Magnitude

Stage 1 — Audio input + LLM token path:
- Load LLM GGUF (qwen35moe: 40 layers, hybrid linear/full attention, 256-expert MoE top-8,
  canvas M-RoPE optional) + tokenizer; build the 47-entry protocol token table and reject
  control-token literals in ordinary payloads.
- Implement system prefill plan (segments + optional system audio + tools block) and unit prefill
  frame (`UNIT_START`, audio slot + N placeholders, event slot, `AI_SPOKEN_SLOT_START`).
- Load audio GGUF: Whisper-medium encoder + `audio_projector` + AvgPool1d(5); implement
  `StreamingMelProcessorExact` (1 s chunks, 1035 ms first, 20 ms redundancy, exact re-extraction,
  log-norm switch at 5 s, 30 s/10 s sliding window) and streaming encoder KV cache resetting at
  1500 positions; verify 10 embeddings per 1 s unit.
- Realtime session socket: `session.init` / `input.append` unit loop (audio required in FC audio
  mode), streaming events (`response.unit.started`/`committed`, etc.).

Stage 2 — Duplex FC FSM + constrained decoding:
- Port `fc_protocol.py` FSM (all phases/steps), symbolizer, `StepOptions.forced`, violation codes,
  `tts_pad_protocol` revised/legacy.
- Implement spoken generation with the first-step decision rules (forced_listen, binary threshold,
  legacy sampling with listen_prob_scale/top_k, constrained forced tokens), terminators, max-token
  runtime `SPOKEN_SLOT_EOS` append.
- Implement non-spoken generation with wrappers (think/tool_call), sticky wrapper across units on
  budget cut, `eos_owed`, close_reason map (`eos`/`no_action`/`budget_reached`/`hold`/`abort`),
  budgets 45/25 and 24/20 defaults.
- Implement both decoding policies: `constrained_decoding` logit masking (ordinary mask + special
  IDs) and `raise_protocol_error` validation via the FSM; surface `ProtocolViolation` codes.

Stage 3 — TTS + token2wav output:
- Load TTS GGUF (20L/768 Llama, `emb_text`, `emb_code`, `head_code`, `projector_semantic`, norms)
  and standalone projector only if needed (prefer TTS-internal tensors).
- Build TTS condition from spoken `(token, hidden, turn_eos)` tuples: token + projected/L2-normalized
  hidden, append `text_eos` (248101) and `audio_bos` (248100); sample 6562-vocab codec tokens with
  EOS 6561, max 26 per unit.
- Implement token2wav: `encoder.gguf` (upsample conformer + lookahead), `flow_matching.gguf` /
  `flow_extra.gguf` (codec embedding 6561, speaker/encoder projection), `causal_hift.gguf`
  (24 kHz vocoder), and voice prompt cache from ref WAV or `prompt_cache.gguf`; implement turn-start
  silence prefix (3×4218), mel flat prefix (2 frames), seam notch (±30 ms), and streaming flush.
- Emit `response.spoken.delta` audio (float32, 24 kHz) when `generate_audio` is enabled.

Stage 4 — FC tools + wiring:
- Implement `ToolSerializerMiniCPM4Xml` system block, attribute-style `<function name=...>` tool
  call serialization/deserialization with schema-guided casting and `_safe_deserialize_tool_call`.
- Implement input event slot encoding (`tool_response_event`, `tool_call_id`, `tool_started`,
  `standalone_event`) and tool-result streaming (`tool_response_streaming`, `event_budget_reached`
  tokens exist in the vocab; their runtime wiring is outside the reference files **[unverified]**).
- End-to-end tool call spans → client → `input.tool_result`/`input.tool_result.delta` → event slot
  in the next unit; validate against the README scenarios (audio-only and omni).
- Optionally add non-FC duplex (`cap_duplex.py`) and video/omni mode after audio FC is solid.

---

## 9. Ambiguities, gaps, and risks

1. **`utils.py` is not in the reference set.** `encode_audio_streaming`, `encode_audio_chunk`,
   `build_tts_condition`, `synthesize_tts_unit`, `LSDecisionConfig`, `T2WFlushPolicy`,
   `init_tts_sampling_objects`, `DuplexTokenTable.verify_sdk_alignment` are imported by
   `cap_fc_duplex.py` but unavailable. Defaults/thresholds from `LSDecisionConfig` and the exact
   token2wav flush codec path are inferred from config/modeling analogies and marked unverified.
2. **Tool-call XML formats differ.** FC (`fc_protocol.py`) uses `<function name="x"><param name="y">`
   and its own tools system block; `chat_template.jinja` (simplex) uses `<function=x><parameter=y>`
   and a `# Tools` block. The brief's `<function=...><parameter=...>` description matches the chat
   template, not FC. Authoritative FC behavior is `fc_protocol.py`; verify persisted training format
   against a BF16 reference run.
3. **`5 DiT steps` not evidenced.** Reference timesteps are 10; `prompt_cache.gguf` has 5 cache
   tensors. Confirm before fixing at 5.
4. **`non_spoken_hold` / `non_spoken_abort` FSM gap.** They are tokens and close reasons, but not
   in FSM option sets or `_advance_non_spoken`; under `constrained_decoding` / symbolizer sync they
   would be rejected. Decide whether Magnitude treats them as out-of-FSM framework controls
   (recommended: bypass symbolizer when injecting `close_reason`) or extends the FSM.
5. **`AI_SPOKEN_SLOT_END` from the model.** `streaming_spoken_generate` accepts it as a runtime
   terminator (`cap_fc_duplex.py:L1328-L1330`) although the FSM forbids model emission and the
   close path can append a duplicate close token. Under constrained decoding it is masked out;
   under `raise_protocol_error` the runtime tolerates it. Port the same tolerance or reject.
6. **`tokenizer.ggml.unknown_token_id = 248077` collides with `image_placeholder`.** Treat 248077
   as `image_placeholder` in the protocol table; do not use it as an unk fallback.
7. **`max_tokens` defaults are caller-side.** `streaming_non_spoken_generate` defaults to
   `max_tokens=1`; the server/reference examples pass 45 (listen) / 25 (speak). The doc adopts the
   server defaults (README L244/L510/L574) as the session policy.
8. **Standalone TTS projector GGUF duplicates TTS-internal projectors.** Its exact role
   (`projector_semantic` vs `projector_spk`) is not labelled; load projectors from the TTS GGUF
   where names are explicit.
9. **Audio redundancy constant discrepancy.** `modeling_minicpmo.py:L184` sets
   `CNN_REDUNDANCY_MS=0`, while `cap_fc_duplex.py:L292` and `cap_duplex.py:L134` use 20 ms and pass
   it via `set_streaming_mode`. Use 20 ms for FC.
10. **`tts_pad_protocol` initialization quirk.** `FcDuplex._reset_streaming_state` sets
    `_tts_pad_protocol="legacy"` initially (`cap_fc_duplex.py:L890`), but
    `streaming_spoken_generate` defaults to `"revised"` and overwrites it before constrained setup
    (`L1224-L1225`). Effective default call is revised; set explicitly per session.

---

## 10. Verification artifacts

Scratch files (not engine code) in `jsrex/minicpm-ref/`:
- `inspect_gguf.py` — streaming GGUF metadata/tensor-header reader (no tensor data read).
- `token_dump.py` — extracts `tokenizer.ggml.tokens`/`token_type`, resolves all `SpecialTokenKey`
  via `_special_token_entry` naming + `_CONTROL_DISPLAY_RENAMES`, writes `protocol_tokens.json`.
- `protocol_tokens.json` — 47 resolved `(token_id, display_name, raw_token, token_type)` entries,
  `missing: []`.
- `gguf_inventory.py` — summarizes every sub-GGUF (audio, tts, projector, vision, token2wav).
- `inspect_tensors.py` — regex-filter tensor directory listing.
- `fsm_sim.py` — loads `protocol_tokens.json`, instantiates the real
  `fc_protocol.ProtocolFsm`/`IncrementalSymbolizer`, and asserts allowed options over synthetic
  listen / speak+tool_call / two-unit `tts_pad` sequences. Output checked: 47 unique IDs; listen
  unit = 22 tokens; spoken FIRST allowed `{listen, speak}`, open-turn FIRST allowed `{speak}`;
  non-spoken FIRST allowed `{no_action, think_start, tool_call_start}`; `tts_pad` revised path
  `SPEAK → tts_pad → spoken_slot_eos` with `AFTER_PAD` allowing only `spoken_slot_eos`.

GGUF ID checks: every ID in §2 was matched to `tokens[id]` in the Q4_K_M GGUF (e.g.
`248094 == "<unit>"`, `248096 == "<|audio|>"` renamed, `248077 == "<unk>"` renamed,
`248114 == "<|chunk_eos|>"` renamed, `248143 == "<|turn_eos|>"` renamed), and cross-checked
against `special_tokens_map.json` and GGUF `tokenizer.ggml.{bos,eos,unknown,padding}_token_id`.

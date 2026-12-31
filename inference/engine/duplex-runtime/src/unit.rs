use std::time::Instant;

use magnitude_duplex::{
    decide_first_step, ClosedSpan, InputEvent, SpecialTokenKey, TtsPadProtocol,
    AUDIO_PLACEHOLDERS_PER_UNIT,
};
use magnitude_executor::{Demand, TtsConditionToken};

use crate::error::{Error, Result};
use crate::session::DuplexRuntime;

#[derive(Clone, Copy, Debug, Default)]
pub struct UnitTimings {
    pub audio_ms: f64,
    pub llm_ms: f64,
    pub tts_ms: f64,
    pub token2wav_ms: f64,
    pub t2w_encoder_ms: f64,
    pub t2w_flow_ms: f64,
    pub t2w_hift_ms: f64,
    pub total_ms: f64,
}

pub struct UnitResult {
    pub unit_index: usize,
    pub is_listen: bool,
    pub is_speaking: bool,
    pub p_speak: Option<f32>,
    pub ls_decision: Option<String>,
    pub spoken_text: String,
    pub spoken_terminator: Option<String>,
    pub spoken_token_ids: Vec<u32>,
    pub non_spoken_token_ids: Vec<u32>,
    pub non_spoken_terminator: Option<String>,
    pub think_text: String,
    pub tool_calls: Vec<magnitude_duplex::SafeToolCall>,
    pub spans: Vec<ClosedSpan>,
    pub spoken_entries: Vec<SpokenEntry>,
    pub audio: Vec<f32>,
    pub audio_tokens: usize,
    pub position_after: usize,
    pub timings: UnitTimings,
}

pub struct SpokenEntry {
    pub token: u32,
    pub hidden: Option<Vec<f32>>,
}

impl DuplexRuntime {
    pub(crate) fn encode_audio(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let front = self.audio.as_mut().ok_or_else(|| {
            Error::unsupported("audio input requires the model's engine audio component")
        })?;
        let prepared = front.prepare(samples)?;
        let rows = self.domain.encode_audio(prepared)?;
        let expected = AUDIO_PLACEHOLDERS_PER_UNIT * self.domain.hidden();
        if rows.len() != expected {
            return Err(Error::domain(format!(
                "the audio encoder returned {} values, expected {expected}",
                rows.len()
            )));
        }
        Ok(rows)
    }
    /// Process one ~1 s unit. `pcm` is the unit's 16 kHz mono sample chunk;
    /// `None` runs a text-only/listen unit with no user audio slot.
    pub fn process_unit(
        &mut self,
        pcm: Option<&[f32]>,
        events: Vec<InputEvent>,
    ) -> Result<UnitResult> {
        let unit_started = Instant::now();
        let audio_started = Instant::now();
        let audio_rows = match pcm {
            Some(samples) => Some(self.encode_audio(samples)?),
            None => None,
        };
        let audio_ms = elapsed_ms(audio_started);
        let llm_started = Instant::now();
        let layout = self
            .protocol
            .begin_unit(&self.vocab, audio_rows.is_some(), &events)?;
        let conditioning = match (&audio_rows, layout.audio_start) {
            (Some(rows), Some(start)) => Some((rows.as_slice(), start)),
            (Some(_), None) => {
                return Err(Error::protocol("the audio unit layout has no audio slot"))
            }
            _ => None,
        };
        let prefill =
            self.feed_prefill(&layout.tokens, conditioning, Demand::LOGITS, Vec::new())?;
        let logits = prefill
            .logits
            .as_deref()
            .ok_or_else(|| Error::domain("the unit prefill returned no logits"))?;
        let logits = crate::session::last_logit_row(logits, self.domain.vocabulary());

        let listen_id = self.vocab.protocol().token_id(SpecialTokenKey::Listen)?;
        let speak_id = self.vocab.protocol().token_id(SpecialTokenKey::Speak)?;
        let slot_eos_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::SpokenSlotEos)?;
        let turn_eos_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::SpokenTurnEos)?;
        let tts_pad_id = self.vocab.protocol().token_id(SpecialTokenKey::TtsPad)?;
        let spoken_end_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::AiSpokenSlotEnd)?;
        let non_spoken_start_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::AiNonSpokenSlotStart)?;
        let non_spoken_end_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::AiNonSpokenSlotEnd)?;
        let unit_end_id = self.vocab.protocol().token_id(SpecialTokenKey::UnitEnd)?;
        let budget_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::NonSpokenBudgetReached)?;

        let turn_open_at_start = self.protocol.turn_open();
        let legacy = self.config.fsm_config.tts_pad_protocol == TtsPadProtocol::Legacy;
        let forced_symbol = self.protocol.forced_symbol();
        let first_mask = self.protocol.allowed_mask()?;
        let vocabulary = self.domain.vocabulary();
        let call_index = self.protocol.next_spoken_call();
        let decision = {
            let vocab = self.vocab.protocol();
            let mut sample = |step_logits: &[f32]| {
                crate::session::greedy_masked(step_logits, &first_mask, vocabulary)
            };
            decide_first_step(
                &self.config.listen_speak,
                vocab,
                call_index,
                turn_open_at_start,
                self.config.fsm_config.tts_pad_protocol,
                logits,
                forced_symbol,
                &mut sample,
            )?
        };
        let p_speak = decision.p_speak;
        let ls_decision = Some(decision.decision.as_str().to_owned());
        let mut tid = decision.token_id;

        let mut spoken_ids = Vec::new();
        let mut entries: Vec<SpokenEntry> = Vec::new();
        let mut pending_entry: Option<usize> = None;
        let mut is_listen = false;
        let mut is_speaking = false;
        let mut turn_eos = false;
        let mut generated = 0usize;
        let mut reached_max = false;
        let spoken_reason: Option<String> = loop {
            generated += 1;
            spoken_ids.push(tid);
            is_listen |= tid == listen_id;
            is_speaking |= tid == speak_id;
            turn_eos |= tid == turn_eos_id;
            let is_special = !self.vocab.protocol().is_ordinary(tid);
            let include = (is_speaking && !is_special) || tid == tts_pad_id || tid == turn_eos_id;
            if include {
                entries.push(SpokenEntry {
                    token: tid,
                    hidden: None,
                });
                pending_entry = Some(entries.len() - 1);
            }
            self.protocol.advance_token(tid)?;
            let mut terminator =
                spoken_terminator(tid, listen_id, slot_eos_id, turn_eos_id, tts_pad_id, legacy);
            if terminator.is_none() && generated >= self.config.max_spoken_tokens {
                reached_max = true;
                terminator = Some("reached_max");
            }
            if let Some(reason) = terminator {
                break Some(reason.to_owned());
            }
            let mask = self.protocol.allowed_mask()?;
            let step = self.select_step(&[tid], mask, true, false)?;
            assign_hidden(step.features, 0, &mut entries, pending_entry)?;
            pending_entry = None;
            tid = step
                .selected
                .ok_or_else(|| Error::protocol("the spoken step selected no token"))?;
        };

        let mut close_feed = vec![tid];
        if turn_eos || reached_max {
            self.protocol
                .advance_framework(SpecialTokenKey::SpokenSlotEos)?;
            close_feed.push(slot_eos_id);
        }
        self.protocol
            .advance_framework(SpecialTokenKey::AiSpokenSlotEnd)?;
        close_feed.push(spoken_end_id);
        self.protocol
            .advance_framework(SpecialTokenKey::AiNonSpokenSlotStart)?;
        close_feed.push(non_spoken_start_id);
        let mask = self.protocol.allowed_mask()?;
        let transition = self.select_step(&close_feed, mask, true, false)?;
        assign_hidden(transition.features, 0, &mut entries, pending_entry)?;
        let mut ns_tid = transition
            .selected
            .ok_or_else(|| Error::protocol("the non-spoken step selected no token"))?;

        let budget = if is_listen {
            self.config.non_spoken_budget_listen
        } else {
            self.config.non_spoken_budget_speak
        };
        let no_action_id = self.vocab.protocol().token_id(SpecialTokenKey::NoAction)?;
        let ns_eos_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::NonSpokenEos)?;
        let abort_id = self
            .vocab
            .protocol()
            .token_id(SpecialTokenKey::NonSpokenAbort)?;
        let mut ns_tokens = Vec::new();
        let mut ns_generated = 0usize;
        let mut ns_reason: Option<String> = None;
        let mut budget_hit = false;
        loop {
            if ns_tid == non_spoken_end_id {
                return Err(Error::protocol(
                    "the model emitted a framework-only non-spoken slot end",
                ));
            }
            ns_generated += 1;
            ns_tokens.push(ns_tid);
            self.spans.observe(ns_tid, self.vocab.protocol());
            self.protocol.advance_token(ns_tid)?;
            let natural = if ns_tid == no_action_id {
                Some("no_action")
            } else if ns_tid == ns_eos_id {
                Some("eos")
            } else if ns_tid == abort_id {
                Some("abort")
            } else {
                None
            };
            if let Some(reason) = natural {
                ns_reason = Some(reason.to_owned());
                break;
            }
            if ns_generated >= budget {
                budget_hit = true;
                break;
            }
            let mask = self.protocol.allowed_mask()?;
            let step = self.select_step(&[ns_tid], mask, false, false)?;
            ns_tid = step
                .selected
                .ok_or_else(|| Error::protocol("the non-spoken step selected no token"))?;
        }
        let mut final_feed = vec![ns_tid];
        if budget_hit {
            self.protocol.advance_framework_actor(
                SpecialTokenKey::NonSpokenBudgetReached,
                magnitude_duplex::Actor::Framework,
            )?;
            ns_tokens.push(budget_id);
            ns_reason = Some("budget_reached".to_owned());
            final_feed.push(budget_id);
        }
        self.protocol
            .advance_framework(SpecialTokenKey::AiNonSpokenSlotEnd)?;
        final_feed.push(non_spoken_end_id);
        self.protocol.advance_framework(SpecialTokenKey::UnitEnd)?;
        final_feed.push(unit_end_id);
        self.feed_plain(&final_feed)?;

        let llm_ms = elapsed_ms(llm_started);
        let mut audio = Vec::new();
        let mut audio_tokens = 0usize;
        let mut tts_ms = 0.0f64;
        let mut token2wav_ms = 0.0f64;
        let mut t2w_encoder_ms = 0.0f64;
        let mut t2w_flow_ms = 0.0f64;
        let mut t2w_hift_ms = 0.0f64;
        if self.config.generate_audio && (!entries.is_empty() || turn_eos) {
            let condition: Vec<TtsConditionToken<'_>> = entries
                .iter()
                .map(|entry| TtsConditionToken {
                    token: entry.token,
                    hidden: entry.hidden.as_deref(),
                })
                .collect();
            let tts_started = Instant::now();
            let chunk = self.domain.run_tts_chunk(&condition, turn_eos)?;
            tts_ms = elapsed_ms(tts_started);
            audio_tokens = chunk.audio_tokens.len();
            let wav_started = Instant::now();
            let (pcm, t2w) = self
                .domain
                .push_audio_tokens_profiled(&chunk.audio_tokens, turn_eos)?;
            audio = pcm;
            token2wav_ms = elapsed_ms(wav_started);
            t2w_encoder_ms = t2w.encoder_ms;
            t2w_flow_ms = t2w.flow_ms;
            t2w_hift_ms = t2w.hift_ms;
        }

        let spans = {
            let tools = self.protocol.tools().to_vec();
            let serializer = self.protocol.serializer();
            let vocab = &self.vocab;
            let mut decode = |tokens: &[u32]| vocab.decode(tokens);
            self.spans.resolve(&tools, serializer, &mut decode)
        };
        let think_text = spans
            .iter()
            .filter_map(|span| match span {
                ClosedSpan::Think { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        let tool_calls = spans
            .iter()
            .filter_map(|span| match span {
                ClosedSpan::ToolCall { tool_call, .. } => Some(tool_call.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        let text_ids: Vec<u32> = spoken_ids
            .iter()
            .copied()
            .filter(|id| self.vocab.protocol().is_ordinary(*id))
            .collect();
        let spoken_text = self.vocab.decode(&text_ids).map_err(Error::tokenizer)?;
        let non_spoken_terminator = ns_reason;
        let timings = UnitTimings {
            audio_ms,
            llm_ms,
            tts_ms,
            token2wav_ms,
            t2w_encoder_ms,
            t2w_flow_ms,
            t2w_hift_ms,
            total_ms: elapsed_ms(unit_started),
        };
        let unit_index = self.unit_index;
        self.unit_index += 1;
        Ok(UnitResult {
            unit_index,
            is_listen,
            is_speaking,
            p_speak,
            ls_decision,
            spoken_text,
            spoken_terminator: spoken_reason,
            spoken_token_ids: spoken_ids,
            non_spoken_token_ids: ns_tokens,
            non_spoken_terminator,
            think_text,
            tool_calls,
            spans,
            spoken_entries: entries,
            audio,
            audio_tokens,
            position_after: self.domain.position(),
            timings,
        })
    }
}

fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn assign_hidden(
    features: Option<Vec<Vec<f32>>>,
    row: usize,
    entries: &mut [SpokenEntry],
    pending: Option<usize>,
) -> Result<()> {
    let Some(index) = pending else {
        return Ok(());
    };
    let rows =
        features.ok_or_else(|| Error::domain("a spoken token forward captured no features"))?;
    let hidden = rows
        .get(row)
        .cloned()
        .ok_or_else(|| Error::domain("the feature output lacks the spoken token row"))?;
    entries[index].hidden = Some(hidden);
    Ok(())
}

fn spoken_terminator(
    token: u32,
    listen: u32,
    slot_eos: u32,
    turn_eos: u32,
    tts_pad: u32,
    legacy: bool,
) -> Option<&'static str> {
    if token == slot_eos {
        Some("spoken_slot_eos")
    } else if token == turn_eos {
        Some("spoken_turn_eos")
    } else if token == listen {
        Some("listen")
    } else if legacy && token == tts_pad {
        Some("tts_pad")
    } else {
        None
    }
}

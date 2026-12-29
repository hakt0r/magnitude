//! Human-readable FSM state labels (exact `fc_protocol.ProtocolFsm.state_label`).
use crate::fsm::{FsmConfig, FsmState, Phase, SpokenStep, TtsPadProtocol};

pub fn state_label(config: &FsmConfig, s: &FsmState) -> String {
    if s.phase == Phase::Spoken {
        return spoken_label(config, s);
    }
    if s.phase == Phase::NonSpoken {
        return non_spoken_label(config, s);
    }
    let label = match s.phase {
        Phase::BeforeSystem => "Session start: framework prefills system",
        Phase::BetweenUnits => "between units: framework opens the next unit (or ends the Session)",
        Phase::UnitOpen => "framework prefills this unit's user_video / user_audio / input_event",
        Phase::Prefilled => "framework opens the spoken slot",
        Phase::SpokenDone => "framework closes the spoken slot",
        Phase::SpokenClosed => "framework opens the non-spoken slot",
        Phase::NonSpokenDone => "framework closes the non-spoken slot",
        Phase::NonSpokenClosed => "framework closes the unit",
        Phase::Ended => "Session ended",
        Phase::Spoken | Phase::NonSpoken => "",
    };
    label.to_owned()
}

fn spoken_label(config: &FsmConfig, s: &FsmState) -> String {
    let legacy = config.tts_pad_protocol == TtsPadProtocol::Legacy;
    match s.spoken {
        SpokenStep::First => {
            if s.turn_open {
                if legacy {
                    return "spoken first step · turn open and unfinished: keep speaking (speak), or no new text in this unit (tts_pad); listen is not allowed".to_owned();
                }
                return "spoken first step · turn open and unfinished: only speak is allowed (pad must follow speak); listen is not allowed".to_owned();
            }
            "spoken first step · no open turn: choose either listen or speak".to_owned()
        }
        SpokenStep::SpeakNoText => {
            if !legacy && s.turn_open_at_slot_start {
                return "just emitted speak, no text yet: write text / no new text in this unit (tts_pad) / end this turn; do not close the slot empty".to_owned();
            }
            if !legacy {
                return "just emitted speak, no text yet: write text, or end this turn directly; **this unit is the first slot of the turn, tts_pad is not allowed** (opening a turn without any speech)".to_owned();
            }
            "just emitted speak, no text yet: write text, or end this turn directly (spoken_turn_eos); do not close the slot empty".to_owned()
        }
        SpokenStep::SpeakText => {
            "speak body in progress: write more text / end this turn / end only this unit's slot (turn continues in the next unit)".to_owned()
        }
        SpokenStep::AfterPad => {
            "just emitted tts_pad: only spoken_slot_eos is allowed (pad and turn_eos never share a slot)".to_owned()
        }
        SpokenStep::AfterTurnEos => {
            "just emitted spoken_turn_eos: only spoken_slot_eos is allowed".to_owned()
        }
    }
}

fn non_spoken_label(config: &FsmConfig, s: &FsmState) -> String {
    let ns = &s.ns;
    if let Some(cur) = ns.cur {
        let how = if ns.first && s.wrapper.is_some() {
            "continued from the previous unit"
        } else {
            "open"
        };
        return format!(
            "non-spoken · {how} {} in progress: write text or close it; no new stream, no no_action / eos",
            cur.as_str()
        );
    }
    if ns.first && s.eos_owed {
        let suffix = if config.allow_multi_wrapper_per_slot {
            ", or open the next wrapper"
        } else {
            ""
        };
        return format!(
            "non-spoken first step · previous unit owes an EOS (wrapper closed right before the budget cut it off): emit non_spoken_eos{suffix}"
        );
    }
    if ns.first {
        return "non-spoken first step · no open stream: no_action / open think / open tool_call; plain text is not allowed directly".to_owned();
    }
    let suffix = if config.allow_multi_wrapper_per_slot {
        ", or open another wrapper"
    } else {
        ""
    };
    format!("non-spoken · wrapper just closed: end this slot (non_spoken_eos){suffix}")
}

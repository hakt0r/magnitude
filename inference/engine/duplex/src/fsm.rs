//! FSM implementation: phases, frames, spoken and non-spoken slots.
use crate::labels::state_label;
use crate::tokens::SpecialTokenKey;
use std::collections::BTreeSet;

pub use crate::fsm_types::*;

impl ProtocolFsm {
    pub fn new(config: FsmConfig) -> Self {
        Self {
            config,
            state: FsmState {
                phase: Phase::BeforeSystem,
                unit_index: -1,
                turn_open: false,
                wrapper: None,
                wrapper_payload: 0,
                eos_owed: false,
                spoken: SpokenStep::First,
                turn_open_at_slot_start: false,
                ns: SlotLocal::default(),
            },
        }
    }

    pub fn config(&self) -> &FsmConfig {
        &self.config
    }

    pub fn phase(&self) -> Phase {
        self.state.phase
    }

    pub fn options(&self) -> StepOptions {
        let s = &self.state;
        if let Some(symbol) = frame_next(s.phase) {
            return StepOptions {
                track: Track::Frame,
                model: BTreeSet::new(),
                framework: BTreeSet::from([symbol]),
            };
        }
        if s.phase == Phase::Spoken {
            return StepOptions {
                track: Track::Spoken,
                model: self.spoken_model_options(),
                framework: BTreeSet::new(),
            };
        }
        if s.phase == Phase::NonSpoken {
            let budget = if s.ns.n_decode >= 1 {
                BTreeSet::from([Symbol::Special(SpecialTokenKey::NonSpokenBudgetReached)])
            } else {
                BTreeSet::new()
            };
            return StepOptions {
                track: Track::NonSpoken,
                model: self.non_spoken_model_options(),
                framework: budget,
            };
        }
        StepOptions {
            track: Track::Frame,
            model: BTreeSet::new(),
            framework: BTreeSet::new(),
        }
    }

    pub fn can_end_session(&self) -> bool {
        self.state.phase == Phase::BetweenUnits
            && self.state.wrapper.is_none()
            && self.state.unit_index >= 0
    }

    pub fn snapshot(&self) -> FsmSnapshot {
        let s = &self.state;
        FsmSnapshot {
            phase: s.phase,
            unit_index: s.unit_index,
            turn_open: s.turn_open,
            wrapper: s.wrapper,
            wrapper_payload: s.wrapper_payload,
            eos_owed: s.eos_owed,
            tts_pad_protocol: self.config.tts_pad_protocol,
            turn_open_at_slot_start: s.turn_open_at_slot_start,
            spoken_step: s.spoken,
            slot: s.ns.clone(),
            label: self.state_label(),
        }
    }

    pub fn state_label(&self) -> String {
        state_label(&self.config, &self.state)
    }

    pub fn advance(
        &mut self,
        symbol: Symbol,
        actor: Option<Actor>,
    ) -> Result<(), ProtocolViolation> {
        let opts = self.options();
        if symbol == Symbol::Abstract(Abstract::SessionEnd) {
            if !self.can_end_session() {
                return Err(self.violation(
                    ViolationCode::SessionEndNotAllowed,
                    symbol,
                    &opts,
                    Some("cannot end the Session here (not between units, or a wrapper is still open)".to_owned()),
                ));
            }
            self.state.phase = Phase::Ended;
            return Ok(());
        }
        if !opts.contains(symbol, actor) {
            let code = self.classify(symbol, &opts, actor);
            return Err(self.violation(code, symbol, &opts, None));
        }
        match self.state.phase {
            Phase::BeforeSystem
            | Phase::BetweenUnits
            | Phase::UnitOpen
            | Phase::Prefilled
            | Phase::SpokenDone
            | Phase::SpokenClosed
            | Phase::NonSpokenDone
            | Phase::NonSpokenClosed => self.advance_frame(symbol),
            Phase::Spoken => self.advance_spoken(symbol),
            Phase::NonSpoken => self.advance_non_spoken(symbol),
            Phase::Ended => {}
        }
        Ok(())
    }

    pub fn feed(
        &mut self,
        symbols: impl IntoIterator<Item = Symbol>,
    ) -> Result<(), ProtocolViolation> {
        for symbol in symbols {
            self.advance(symbol, None)?;
        }
        Ok(())
    }

    fn spoken_model_options(&self) -> BTreeSet<Symbol> {
        let s = &self.state;
        let legacy = self.config.tts_pad_protocol == TtsPadProtocol::Legacy;
        let special = |key| Symbol::Special(key);
        if s.spoken == SpokenStep::First {
            if legacy {
                if s.turn_open {
                    return BTreeSet::from([
                        special(SpecialTokenKey::Speak),
                        special(SpecialTokenKey::TtsPad),
                    ]);
                }
                return BTreeSet::from([
                    special(SpecialTokenKey::Listen),
                    special(SpecialTokenKey::Speak),
                ]);
            }
            if s.turn_open {
                return BTreeSet::from([special(SpecialTokenKey::Speak)]);
            }
            return BTreeSet::from([
                special(SpecialTokenKey::Listen),
                special(SpecialTokenKey::Speak),
            ]);
        }
        if s.spoken == SpokenStep::SpeakNoText {
            let mut base = BTreeSet::from([
                Symbol::Abstract(Abstract::Ordinary),
                special(SpecialTokenKey::SpokenTurnEos),
            ]);
            if !legacy && s.turn_open_at_slot_start {
                base.insert(special(SpecialTokenKey::TtsPad));
            }
            return base;
        }
        if s.spoken == SpokenStep::SpeakText {
            return BTreeSet::from([
                Symbol::Abstract(Abstract::Ordinary),
                special(SpecialTokenKey::SpokenTurnEos),
                special(SpecialTokenKey::SpokenSlotEos),
            ]);
        }
        BTreeSet::from([special(SpecialTokenKey::SpokenSlotEos)])
    }

    fn non_spoken_model_options(&self) -> BTreeSet<Symbol> {
        let s = &self.state;
        let ns = &s.ns;
        let special = |key| Symbol::Special(key);
        let openers = |allow: bool| {
            if allow {
                BTreeSet::from([
                    special(SpecialTokenKey::ThinkStart),
                    special(SpecialTokenKey::ToolCallStart),
                ])
            } else {
                BTreeSet::new()
            }
        };
        if let Some(cur) = ns.cur {
            let mut options = BTreeSet::from([Symbol::Abstract(Abstract::Ordinary)]);
            if !(cur == WrapperKind::ToolCall && s.wrapper_payload == 0) {
                options.insert(special(cur.closer()));
            }
            return options;
        }
        if ns.first {
            if s.eos_owed {
                let mut options = openers(self.config.allow_multi_wrapper_per_slot);
                options.insert(special(SpecialTokenKey::NonSpokenEos));
                return options;
            }
            return BTreeSet::from([
                special(SpecialTokenKey::NoAction),
                special(SpecialTokenKey::ThinkStart),
                special(SpecialTokenKey::ToolCallStart),
            ]);
        }
        let mut options = openers(self.config.allow_multi_wrapper_per_slot);
        options.insert(special(SpecialTokenKey::NonSpokenEos));
        options
    }

    fn advance_frame(&mut self, symbol: Symbol) {
        let s = &mut self.state;
        match symbol {
            Symbol::Abstract(Abstract::SystemPrefill) => s.phase = Phase::BetweenUnits,
            Symbol::Special(SpecialTokenKey::UnitStart) => {
                s.unit_index += 1;
                s.phase = Phase::UnitOpen;
            }
            Symbol::Abstract(Abstract::UnitPrefill) => s.phase = Phase::Prefilled,
            Symbol::Special(SpecialTokenKey::AiSpokenSlotStart) => {
                s.spoken = SpokenStep::First;
                s.turn_open_at_slot_start = s.turn_open;
                s.phase = Phase::Spoken;
            }
            Symbol::Special(SpecialTokenKey::AiSpokenSlotEnd) => s.phase = Phase::SpokenClosed,
            Symbol::Special(SpecialTokenKey::AiNonSpokenSlotStart) => {
                s.ns = SlotLocal {
                    cur: s.wrapper,
                    ..SlotLocal::default()
                };
                s.phase = Phase::NonSpoken;
            }
            Symbol::Special(SpecialTokenKey::AiNonSpokenSlotEnd) => {
                s.phase = Phase::NonSpokenClosed
            }
            Symbol::Special(SpecialTokenKey::UnitEnd) => s.phase = Phase::BetweenUnits,
            _ => {}
        }
    }

    fn advance_spoken(&mut self, symbol: Symbol) {
        let s = &mut self.state;
        let legacy = self.config.tts_pad_protocol == TtsPadProtocol::Legacy;
        if symbol == Symbol::Special(SpecialTokenKey::TtsPad) && !legacy {
            s.spoken = SpokenStep::AfterPad;
        } else if matches!(
            symbol,
            Symbol::Special(
                SpecialTokenKey::Listen | SpecialTokenKey::TtsPad | SpecialTokenKey::SpokenSlotEos
            )
        ) {
            s.phase = Phase::SpokenDone;
        } else if symbol == Symbol::Special(SpecialTokenKey::Speak) {
            s.turn_open = true;
            s.spoken = SpokenStep::SpeakNoText;
        } else if symbol == Symbol::Abstract(Abstract::Ordinary) {
            s.spoken = SpokenStep::SpeakText;
        } else if symbol == Symbol::Special(SpecialTokenKey::SpokenTurnEos) {
            s.turn_open = false;
            s.spoken = SpokenStep::AfterTurnEos;
        }
    }

    fn advance_non_spoken(&mut self, symbol: Symbol) {
        let s = &mut self.state;
        if symbol == Symbol::Special(SpecialTokenKey::NonSpokenBudgetReached) {
            s.wrapper = s.ns.cur;
            s.eos_owed = s.ns.cur.is_none();
            if s.ns.cur.is_none() {
                s.wrapper_payload = 0;
            }
            s.phase = Phase::NonSpokenDone;
            return;
        }
        s.ns.first = false;
        s.ns.n_decode += 1;
        if matches!(
            symbol,
            Symbol::Special(SpecialTokenKey::NoAction | SpecialTokenKey::NonSpokenEos)
        ) {
            s.wrapper = None;
            s.wrapper_payload = 0;
            s.eos_owed = false;
            s.phase = Phase::NonSpokenDone;
        } else if let Some(kind) = opener_kind(symbol) {
            s.ns.cur = Some(kind);
            s.wrapper_payload = 0;
            s.eos_owed = false;
        } else if matches!(
            symbol,
            Symbol::Special(SpecialTokenKey::ThinkEnd | SpecialTokenKey::ToolCallEnd)
        ) {
            s.ns.cur = None;
            s.ns.closed += 1;
            s.wrapper = None;
            s.wrapper_payload = 0;
            s.eos_owed = false;
        } else if symbol == Symbol::Abstract(Abstract::Ordinary) {
            s.wrapper_payload += 1;
        }
    }
}

//! Violation classification for the protocol FSM.
use crate::fsm_types::*;
use crate::tokens::SpecialTokenKey;

impl ProtocolFsm {
    pub(crate) fn classify(
        &self,
        symbol: Symbol,
        opts: &StepOptions,
        actor: Option<Actor>,
    ) -> ViolationCode {
        let s = &self.state;
        if actor == Some(Actor::Model) && opts.framework.contains(&symbol) {
            return ViolationCode::FrameworkTokenByModel;
        }
        if actor == Some(Actor::Framework) && opts.model.contains(&symbol) {
            return ViolationCode::ModelTokenByFramework;
        }
        if matches!(symbol, Symbol::Unknown(_)) {
            return ViolationCode::SpecialWithoutSemanticKey;
        }
        if s.phase == Phase::Spoken {
            if symbol == Symbol::Special(SpecialTokenKey::Listen) && s.turn_open {
                return ViolationCode::ListenDuringOpenTurn;
            }
            if symbol == Symbol::Special(SpecialTokenKey::TtsPad) {
                if self.config.tts_pad_protocol == TtsPadProtocol::Legacy {
                    if !s.turn_open {
                        return ViolationCode::TtsPadWithoutOpenTurn;
                    }
                } else {
                    if s.spoken == SpokenStep::First {
                        return ViolationCode::TtsPadWithoutSpeak;
                    }
                    if !s.turn_open_at_slot_start {
                        return ViolationCode::TtsPadAtTurnStart;
                    }
                }
            }
        }
        if s.phase == Phase::NonSpoken {
            let ns = &s.ns;
            if symbol == Symbol::Abstract(Abstract::Ordinary) && ns.cur.is_none() {
                return ViolationCode::OrdinaryBeforeOpener;
            }
            if opener_kind(symbol).is_some() && ns.cur.is_some() {
                return ViolationCode::StreamOpenedBeforeClose;
            }
            if opener_kind(symbol).is_some()
                && ns.closed > 0
                && !self.config.allow_multi_wrapper_per_slot
            {
                return ViolationCode::AggregateKindChanged;
            }
            if matches!(
                symbol,
                Symbol::Special(SpecialTokenKey::ThinkEnd | SpecialTokenKey::ToolCallEnd)
            ) {
                let matches_open = ns
                    .cur
                    .is_some_and(|cur| symbol == Symbol::Special(cur.closer()));
                if !matches_open {
                    return ViolationCode::EndWithoutStream;
                }
            }
        }
        ViolationCode::NotAllowed
    }

    pub(crate) fn violation(
        &self,
        code: ViolationCode,
        symbol: Symbol,
        opts: &StepOptions,
        message: Option<String>,
    ) -> ProtocolViolation {
        let message = message.unwrap_or_else(|| {
            let allowed: Vec<String> = opts.all().into_iter().map(Symbol::name).collect();
            format!(
                "{}: {} -- got {}, allowed: {:?}",
                code.as_str(),
                self.state_label(),
                symbol.name(),
                allowed
            )
        });
        ProtocolViolation {
            code,
            symbol,
            options: opts.clone(),
            state: self.snapshot(),
            message,
        }
    }
}

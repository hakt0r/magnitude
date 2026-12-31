mod common;

use common::{
    close_non_spoken_and_unit, close_spoken_and_open_non_spoken, key, open_unit_to_spoken, ordinary,
};
use magnitude_duplex::{
    Abstract, Actor, FsmConfig, NonSpokenCloseReason, Phase, ProtocolFsm, ProtocolViolation,
    SpecialTokenKey, Symbol, Track, TtsPadProtocol, ViolationCode, WrapperKind,
    NON_SPOKEN_BUDGET_LISTEN, NON_SPOKEN_BUDGET_SPEAK, SPOKEN_BUDGET_FC, SPOKEN_BUDGET_NO_FC,
};

#[test]
fn revised_and_legacy_tts_pad_rules_differ() {
    let mut revised = ProtocolFsm::new(FsmConfig::default());
    open_unit_to_spoken(&mut revised);
    revised.advance(key(SpecialTokenKey::Speak), None).unwrap();
    revised.advance(ordinary(), None).unwrap();
    revised
        .advance(key(SpecialTokenKey::SpokenSlotEos), None)
        .unwrap();
    close_spoken_and_open_non_spoken(&mut revised);
    revised
        .advance(key(SpecialTokenKey::NoAction), None)
        .unwrap();
    close_non_spoken_and_unit(&mut revised);
    open_unit_to_spoken(&mut revised);
    assert_eq!(
        revised.options().model,
        std::collections::BTreeSet::from([key(SpecialTokenKey::Speak)])
    );
    let err = revised
        .advance(key(SpecialTokenKey::TtsPad), None)
        .unwrap_err();
    assert_eq!(err.code, ViolationCode::TtsPadWithoutSpeak);

    let mut legacy = ProtocolFsm::new(FsmConfig {
        tts_pad_protocol: TtsPadProtocol::Legacy,
        ..FsmConfig::default()
    });
    open_unit_to_spoken(&mut legacy);
    legacy.advance(key(SpecialTokenKey::Speak), None).unwrap();
    legacy.advance(ordinary(), None).unwrap();
    legacy
        .advance(key(SpecialTokenKey::SpokenSlotEos), None)
        .unwrap();
    close_spoken_and_open_non_spoken(&mut legacy);
    legacy
        .advance(key(SpecialTokenKey::NoAction), None)
        .unwrap();
    close_non_spoken_and_unit(&mut legacy);
    open_unit_to_spoken(&mut legacy);
    assert_eq!(
        legacy.options().model,
        std::collections::BTreeSet::from([
            key(SpecialTokenKey::Speak),
            key(SpecialTokenKey::TtsPad)
        ])
    );
    legacy.advance(key(SpecialTokenKey::TtsPad), None).unwrap();
    assert_eq!(legacy.phase(), Phase::SpokenDone);
}

#[test]
fn tts_pad_violations_follow_protocol() {
    let mut revised = ProtocolFsm::new(FsmConfig::default());
    open_unit_to_spoken(&mut revised);
    assert_eq!(
        revised
            .advance(key(SpecialTokenKey::TtsPad), None)
            .unwrap_err()
            .code,
        ViolationCode::TtsPadWithoutSpeak
    );
    revised.advance(key(SpecialTokenKey::Speak), None).unwrap();
    assert_eq!(
        revised
            .advance(key(SpecialTokenKey::TtsPad), None)
            .unwrap_err()
            .code,
        ViolationCode::TtsPadAtTurnStart
    );

    let mut legacy = ProtocolFsm::new(FsmConfig {
        tts_pad_protocol: TtsPadProtocol::Legacy,
        ..FsmConfig::default()
    });
    open_unit_to_spoken(&mut legacy);
    assert_eq!(
        legacy
            .advance(key(SpecialTokenKey::TtsPad), None)
            .unwrap_err()
            .code,
        ViolationCode::TtsPadWithoutOpenTurn
    );
}

#[test]
fn non_spoken_budget_carries_wrapper_and_eos_owed() {
    let mut fsm = ProtocolFsm::new(FsmConfig::default());
    open_unit_to_spoken(&mut fsm);
    fsm.advance(key(SpecialTokenKey::Listen), None).unwrap();
    close_spoken_and_open_non_spoken(&mut fsm);
    assert!(!fsm
        .options()
        .framework
        .contains(&key(SpecialTokenKey::NonSpokenBudgetReached)));
    fsm.advance(key(SpecialTokenKey::ToolCallStart), None)
        .unwrap();
    assert!(fsm
        .options()
        .framework
        .contains(&key(SpecialTokenKey::NonSpokenBudgetReached)));
    fsm.advance(ordinary(), None).unwrap();
    fsm.advance(
        key(SpecialTokenKey::NonSpokenBudgetReached),
        Some(Actor::Framework),
    )
    .unwrap();
    assert_eq!(fsm.phase(), Phase::NonSpokenDone);
    let snapshot = fsm.snapshot();
    assert_eq!(snapshot.wrapper, Some(WrapperKind::ToolCall));
    assert!(!snapshot.eos_owed);
    close_non_spoken_and_unit(&mut fsm);
    open_unit_to_spoken(&mut fsm);
    fsm.advance(key(SpecialTokenKey::Listen), None).unwrap();
    close_spoken_and_open_non_spoken(&mut fsm);
    assert_eq!(fsm.snapshot().slot.cur, Some(WrapperKind::ToolCall));
    let options = fsm.options().model;
    assert!(options.contains(&key(SpecialTokenKey::ToolCallEnd)));
    assert!(options.contains(&ordinary()));
}

#[test]
fn non_spoken_budget_after_close_owes_eos() {
    let mut fsm = ProtocolFsm::new(FsmConfig::default());
    open_unit_to_spoken(&mut fsm);
    fsm.advance(key(SpecialTokenKey::Listen), None).unwrap();
    close_spoken_and_open_non_spoken(&mut fsm);
    fsm.advance(key(SpecialTokenKey::ThinkStart), None).unwrap();
    fsm.advance(ordinary(), None).unwrap();
    fsm.advance(key(SpecialTokenKey::ThinkEnd), None).unwrap();
    fsm.advance(
        key(SpecialTokenKey::NonSpokenBudgetReached),
        Some(Actor::Framework),
    )
    .unwrap();
    assert!(fsm.snapshot().eos_owed);
    assert_eq!(fsm.snapshot().wrapper, None);
    close_non_spoken_and_unit(&mut fsm);
    open_unit_to_spoken(&mut fsm);
    fsm.advance(key(SpecialTokenKey::Listen), None).unwrap();
    close_spoken_and_open_non_spoken(&mut fsm);
    let options = fsm.options().model;
    assert!(options.contains(&key(SpecialTokenKey::NonSpokenEos)));
    assert!(options.contains(&key(SpecialTokenKey::ThinkStart)));
    assert!(!options.contains(&key(SpecialTokenKey::NoAction)));
}

#[test]
fn budgets_close_reasons_and_forced_options() {
    assert_eq!(SPOKEN_BUDGET_FC, 24);
    assert_eq!(SPOKEN_BUDGET_NO_FC, 20);
    assert_eq!(NON_SPOKEN_BUDGET_LISTEN, 45);
    assert_eq!(NON_SPOKEN_BUDGET_SPEAK, 25);
    for (reason, parsed) in [
        ("eos", NonSpokenCloseReason::Eos),
        ("no_action", NonSpokenCloseReason::NoAction),
        ("budget_reached", NonSpokenCloseReason::BudgetReached),
        ("hold", NonSpokenCloseReason::Hold),
        ("abort", NonSpokenCloseReason::Abort),
    ] {
        assert_eq!(NonSpokenCloseReason::parse(reason), Some(parsed));
        assert_eq!(parsed.as_str(), reason);
    }
    let mut fsm = ProtocolFsm::new(FsmConfig::default());
    assert_eq!(fsm.options().track, Track::Frame);
    assert_eq!(
        fsm.options().forced(),
        Some((Symbol::Abstract(Abstract::SystemPrefill), Actor::Framework))
    );
    let error = fsm
        .advance(
            Symbol::Abstract(Abstract::SystemPrefill),
            Some(Actor::Model),
        )
        .unwrap_err();
    assert_eq!(error.code, ViolationCode::FrameworkTokenByModel);
    fsm.advance(Symbol::Abstract(Abstract::SystemPrefill), None)
        .unwrap();
    assert_eq!(
        fsm.advance(Symbol::Abstract(Abstract::SessionEnd), None)
            .unwrap_err()
            .code,
        ViolationCode::SessionEndNotAllowed
    );
    assert!(!fsm.can_end_session());
}

#[test]
fn framework_and_model_token_violations_are_classified() {
    let mut fsm = ProtocolFsm::new(FsmConfig::default());
    open_unit_to_spoken(&mut fsm);
    let err: ProtocolViolation = fsm
        .advance(key(SpecialTokenKey::Listen), Some(Actor::Framework))
        .unwrap_err();
    assert_eq!(err.code, ViolationCode::ModelTokenByFramework);
    fsm.advance(key(SpecialTokenKey::Speak), None).unwrap();
    assert_eq!(
        fsm.advance(key(SpecialTokenKey::Listen), None)
            .unwrap_err()
            .code,
        ViolationCode::ListenDuringOpenTurn
    );
    fsm.advance(ordinary(), None).unwrap();
    fsm.advance(key(SpecialTokenKey::SpokenSlotEos), None)
        .unwrap();
    assert_eq!(fsm.phase(), Phase::SpokenDone);
    close_spoken_and_open_non_spoken(&mut fsm);
    assert_eq!(
        fsm.advance(ordinary(), None).unwrap_err().code,
        ViolationCode::OrdinaryBeforeOpener
    );
    fsm.advance(key(SpecialTokenKey::ThinkStart), None).unwrap();
    assert_eq!(
        fsm.advance(key(SpecialTokenKey::ToolCallStart), None)
            .unwrap_err()
            .code,
        ViolationCode::StreamOpenedBeforeClose
    );
    assert_eq!(
        fsm.advance(key(SpecialTokenKey::ToolCallEnd), None)
            .unwrap_err()
            .code,
        ViolationCode::EndWithoutStream
    );
}

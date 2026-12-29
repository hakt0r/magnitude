mod common;

use common::synthetic_vocab;
use magnitude_duplex::{
    Abstract, FsmConfig, ProtocolConstraint, ProtocolFsm, SpecialTokenKey, Symbol,
};
use magnitude_generation::{Constraint, TokenId};

const VOCABULARY: usize = 200;

fn is_allowed(mask: &[u32], token_id: u32) -> bool {
    mask.get(token_id as usize / 32)
        .is_some_and(|word| word & (1 << (token_id % 32)) != 0)
}

fn fsm_through_spoken(vocab: &magnitude_duplex::ProtocolVocab) -> ProtocolFsm {
    let mut fsm = ProtocolFsm::new(FsmConfig::default());
    fsm.advance(Symbol::Abstract(Abstract::SystemPrefill), None)
        .unwrap();
    fsm.advance(Symbol::Special(SpecialTokenKey::UnitStart).into(), None)
        .unwrap();
    fsm.advance(Symbol::Abstract(Abstract::UnitPrefill), None)
        .unwrap();
    fsm.advance(Symbol::Special(SpecialTokenKey::AiSpokenSlotStart), None)
        .unwrap();
    let _ = vocab;
    fsm
}

fn advance(fsm: &mut ProtocolFsm, key: SpecialTokenKey) {
    fsm.advance(Symbol::Special(key), None).unwrap();
}

#[test]
fn constraint_masks_and_forces_protocol_symbols() {
    let vocab = synthetic_vocab();
    let fsm = fsm_through_spoken(&vocab);
    let listen = vocab.token_id(SpecialTokenKey::Listen).unwrap();
    let speak = vocab.token_id(SpecialTokenKey::Speak).unwrap();
    let constraint = ProtocolConstraint::from_fsm(vocab.clone(), fsm, VOCABULARY, 0);
    let mask = constraint.mask().unwrap();
    assert!(is_allowed(&mask, listen));
    assert!(is_allowed(&mask, speak));
    assert!(!is_allowed(&mask, 5));
    assert!(constraint.forced(4).unwrap().is_empty());

    let staged = constraint.stage(&[TokenId(listen)]).unwrap();
    assert_eq!(staged.position(), 1);
    assert_eq!(constraint.position(), 0);
    let mask = staged.mask().unwrap();
    assert!(!is_allowed(&mask, listen));
    assert!(!is_allowed(&mask, 5));
    assert_eq!(
        staged.forced(4).unwrap(),
        vec![TokenId(
            vocab.token_id(SpecialTokenKey::AiSpokenSlotEnd).unwrap()
        )]
    );
    let independent = constraint.fork();
    assert_eq!(independent.position(), 0);
    assert!(constraint.stage(&[TokenId(5)]).is_err());
    assert!(staged.stage(&[TokenId(listen)]).is_err());
}

#[test]
fn constrained_state_only_offers_ordinary_wrapper_payload() {
    let vocab = synthetic_vocab();
    let mut fsm = fsm_through_spoken(&vocab);
    advance(&mut fsm, SpecialTokenKey::Listen);
    advance(&mut fsm, SpecialTokenKey::AiSpokenSlotEnd);
    advance(&mut fsm, SpecialTokenKey::AiNonSpokenSlotStart);
    advance(&mut fsm, SpecialTokenKey::ToolCallStart);
    let constraint = ProtocolConstraint::from_fsm(vocab.clone(), fsm, VOCABULARY, 0);
    let mask = constraint.mask().unwrap();
    assert!(is_allowed(&mask, 1));
    assert!(!is_allowed(
        &mask,
        vocab.token_id(SpecialTokenKey::ToolCallEnd).unwrap()
    ));
    assert!(!is_allowed(
        &mask,
        vocab.token_id(SpecialTokenKey::NoAction).unwrap()
    ));
    assert!(constraint.forced(4).unwrap().is_empty());
    let staged = constraint.stage(&[TokenId(1)]).unwrap();
    assert!(is_allowed(
        &staged.mask().unwrap(),
        vocab.token_id(SpecialTokenKey::ToolCallEnd).unwrap()
    ));
}

#[test]
fn constrained_forced_model_symbol_is_returned_and_masked() {
    let vocab = synthetic_vocab();
    let mut fsm = ProtocolFsm::new(FsmConfig::default());
    fsm.advance(Symbol::Abstract(Abstract::SystemPrefill), None)
        .unwrap();
    fsm.advance(Symbol::Special(SpecialTokenKey::UnitStart).into(), None)
        .unwrap();
    fsm.advance(Symbol::Abstract(Abstract::UnitPrefill), None)
        .unwrap();
    fsm.advance(
        Symbol::Special(SpecialTokenKey::AiSpokenSlotStart).into(),
        None,
    )
    .unwrap();
    advance(&mut fsm, SpecialTokenKey::Speak);
    fsm.advance(Symbol::Abstract(Abstract::Ordinary), None)
        .unwrap();
    advance(&mut fsm, SpecialTokenKey::SpokenSlotEos);
    advance(&mut fsm, SpecialTokenKey::AiSpokenSlotEnd);
    advance(&mut fsm, SpecialTokenKey::AiNonSpokenSlotStart);
    advance(&mut fsm, SpecialTokenKey::NoAction);
    advance(&mut fsm, SpecialTokenKey::AiNonSpokenSlotEnd);
    advance(&mut fsm, SpecialTokenKey::UnitEnd);
    advance(&mut fsm, SpecialTokenKey::UnitStart);
    fsm.advance(Symbol::Abstract(Abstract::UnitPrefill), None)
        .unwrap();
    advance(&mut fsm, SpecialTokenKey::AiSpokenSlotStart);
    let constraint = ProtocolConstraint::from_fsm(vocab.clone(), fsm, VOCABULARY, 0);
    let speak = vocab.token_id(SpecialTokenKey::Speak).unwrap();
    assert_eq!(constraint.fsm().phase(), magnitude_duplex::Phase::Spoken);
    assert_eq!(
        constraint.options().forced(),
        Some((
            Symbol::Special(SpecialTokenKey::Speak),
            magnitude_duplex::Actor::Model
        ))
    );
    assert_eq!(constraint.forced(8).unwrap(), vec![TokenId(speak)]);
    let mask = constraint.mask().unwrap();
    assert!(is_allowed(&mask, speak));
    assert!(!is_allowed(
        &mask,
        vocab.token_id(SpecialTokenKey::Listen).unwrap()
    ));
}

mod common;

use common::{real_vocab, sid};
use magnitude_duplex::{
    Abstract, FsmConfig, IncrementalSymbolizer, Phase, ProtocolFsm, ProtocolVocab, SpecialTokenKey,
    Symbol,
};

struct UnitSteps {
    spoken: Vec<Symbol>,
    non_spoken: Vec<Symbol>,
}

fn key(token: SpecialTokenKey) -> Symbol {
    Symbol::Special(token)
}

fn ordinary() -> Symbol {
    Symbol::Abstract(Abstract::Ordinary)
}

fn symbol_name(symbol: Symbol) -> String {
    symbol.name()
}

fn run_units(units: &[UnitSteps]) -> (Vec<u32>, Vec<(String, Symbol)>, ProtocolVocab) {
    let vocab = real_vocab();
    let fsm = ProtocolFsm::new(FsmConfig::default());
    let mut symbolizer = IncrementalSymbolizer::new(vocab.clone(), fsm).unwrap();
    let mut ids = vec![
        sid(&vocab, SpecialTokenKey::ImStart),
        sid(&vocab, SpecialTokenKey::ImEnd),
    ];
    let mut trace = Vec::new();
    for steps in units {
        ids.push(sid(&vocab, SpecialTokenKey::UnitStart));
        ids.push(sid(&vocab, SpecialTokenKey::UserAudioSlotStart));
        let placeholder = sid(&vocab, SpecialTokenKey::AudioPlaceholder);
        ids.extend(std::iter::repeat_n(placeholder, 10));
        ids.push(sid(&vocab, SpecialTokenKey::UserAudioSlotEnd));
        ids.push(sid(&vocab, SpecialTokenKey::AiSpokenSlotStart));
        symbolizer.sync(&ids).unwrap();
        for choice in &steps.spoken {
            model_choice(&mut symbolizer, &vocab, &mut ids, &mut trace, *choice);
        }
        ids.push(sid(&vocab, SpecialTokenKey::AiSpokenSlotEnd));
        ids.push(sid(&vocab, SpecialTokenKey::AiNonSpokenSlotStart));
        symbolizer.sync(&ids).unwrap();
        assert_eq!(
            symbolizer.fsm().options().model,
            std::collections::BTreeSet::from([
                key(SpecialTokenKey::NoAction),
                key(SpecialTokenKey::ThinkStart),
                key(SpecialTokenKey::ToolCallStart)
            ])
        );
        for choice in &steps.non_spoken {
            model_choice(&mut symbolizer, &vocab, &mut ids, &mut trace, *choice);
        }
        ids.push(sid(&vocab, SpecialTokenKey::AiNonSpokenSlotEnd));
        ids.push(sid(&vocab, SpecialTokenKey::UnitEnd));
    }
    symbolizer.sync(&ids).unwrap();
    assert_eq!(symbolizer.fsm().phase(), Phase::BetweenUnits);
    (ids, trace, vocab)
}

fn model_choice(
    symbolizer: &mut IncrementalSymbolizer,
    vocab: &ProtocolVocab,
    ids: &mut Vec<u32>,
    trace: &mut Vec<(String, Symbol)>,
    choice: Symbol,
) {
    symbolizer.sync(ids).unwrap();
    let allowed = symbolizer.fsm().options();
    assert!(
        allowed.model.contains(&choice),
        "{} not allowed; model={:?}",
        symbol_name(choice),
        allowed.model
    );
    trace.push((symbolizer.fsm().state_label(), choice));
    let token_id = match choice {
        Symbol::Special(token) => sid(vocab, token),
        Symbol::Abstract(Abstract::Ordinary) => 1234,
        other => panic!("unexpected symbol {}", other.name()),
    };
    ids.push(token_id);
}

#[test]
fn listen_unit_matches_reference_sequence() {
    let steps = [UnitSteps {
        spoken: vec![key(SpecialTokenKey::Listen)],
        non_spoken: vec![key(SpecialTokenKey::NoAction)],
    }];
    let (ids, trace, vocab) = run_units(&steps);
    let expected = vec![
        sid(&vocab, SpecialTokenKey::ImStart),
        sid(&vocab, SpecialTokenKey::ImEnd),
        sid(&vocab, SpecialTokenKey::UnitStart),
        sid(&vocab, SpecialTokenKey::UserAudioSlotStart),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::AudioPlaceholder),
        sid(&vocab, SpecialTokenKey::UserAudioSlotEnd),
        sid(&vocab, SpecialTokenKey::AiSpokenSlotStart),
        sid(&vocab, SpecialTokenKey::Listen),
        sid(&vocab, SpecialTokenKey::AiSpokenSlotEnd),
        sid(&vocab, SpecialTokenKey::AiNonSpokenSlotStart),
        sid(&vocab, SpecialTokenKey::NoAction),
        sid(&vocab, SpecialTokenKey::AiNonSpokenSlotEnd),
        sid(&vocab, SpecialTokenKey::UnitEnd),
    ];
    assert_eq!(ids, expected);
    assert_eq!(ids.len(), 22);
    assert_eq!(
        trace.iter().map(|(_, symbol)| *symbol).collect::<Vec<_>>(),
        vec![key(SpecialTokenKey::Listen), key(SpecialTokenKey::NoAction)]
    );
    assert_eq!(
        trace[0].0,
        "spoken first step · no open turn: choose either listen or speak"
    );
    assert_eq!(
        trace[1].0,
        "non-spoken first step · no open stream: no_action / open think / open tool_call; plain text is not allowed directly"
    );
}

#[test]
fn speak_and_tool_call_unit_matches_reference() {
    let steps = [UnitSteps {
        spoken: vec![
            key(SpecialTokenKey::Speak),
            ordinary(),
            key(SpecialTokenKey::SpokenTurnEos),
            key(SpecialTokenKey::SpokenSlotEos),
        ],
        non_spoken: vec![
            key(SpecialTokenKey::ToolCallStart),
            ordinary(),
            key(SpecialTokenKey::ToolCallEnd),
            key(SpecialTokenKey::NonSpokenEos),
        ],
    }];
    let (_, trace, _) = run_units(&steps);
    assert_eq!(
        trace.iter().map(|(_, symbol)| *symbol).collect::<Vec<_>>(),
        vec![
            key(SpecialTokenKey::Speak),
            ordinary(),
            key(SpecialTokenKey::SpokenTurnEos),
            key(SpecialTokenKey::SpokenSlotEos),
            key(SpecialTokenKey::ToolCallStart),
            ordinary(),
            key(SpecialTokenKey::ToolCallEnd),
            key(SpecialTokenKey::NonSpokenEos),
        ]
    );
}

#[test]
fn two_unit_revised_tts_pad_flow_matches_reference() {
    let steps = [
        UnitSteps {
            spoken: vec![
                key(SpecialTokenKey::Speak),
                ordinary(),
                key(SpecialTokenKey::SpokenSlotEos),
            ],
            non_spoken: vec![key(SpecialTokenKey::NoAction)],
        },
        UnitSteps {
            spoken: vec![
                key(SpecialTokenKey::Speak),
                key(SpecialTokenKey::TtsPad),
                key(SpecialTokenKey::SpokenSlotEos),
            ],
            non_spoken: vec![key(SpecialTokenKey::NoAction)],
        },
    ];
    let (_, trace, _) = run_units(&steps);
    let labels_and_symbols: Vec<Symbol> = trace.iter().map(|(_, symbol)| *symbol).collect();
    assert_eq!(
        labels_and_symbols,
        vec![
            key(SpecialTokenKey::Speak),
            ordinary(),
            key(SpecialTokenKey::SpokenSlotEos),
            key(SpecialTokenKey::NoAction),
            key(SpecialTokenKey::Speak),
            key(SpecialTokenKey::TtsPad),
            key(SpecialTokenKey::SpokenSlotEos),
            key(SpecialTokenKey::NoAction),
        ]
    );
    let tts_pad_label = trace
        .iter()
        .find(|(_, symbol)| *symbol == key(SpecialTokenKey::TtsPad))
        .map(|(label, _)| label.as_str())
        .unwrap();
    assert!(tts_pad_label.starts_with("just emitted speak, no text yet"));
}

//! `magnitude_generation::Constraint` over the protocol FSM.
use crate::fsm::{Abstract, Actor, FsmConfig, ProtocolFsm, StepOptions, Symbol};
use crate::tokens::ProtocolVocab;
use magnitude_generation::{Constraint, TokenId};
use std::sync::Arc;

#[derive(Clone)]
pub struct ProtocolConstraint {
    vocab: ProtocolVocab,
    fsm: ProtocolFsm,
    vocabulary: usize,
    ordinary: Arc<[u32]>,
    position: usize,
}

impl ProtocolConstraint {
    pub fn new(vocab: ProtocolVocab, config: FsmConfig, vocabulary: usize) -> Self {
        let ordinary = vocab.ordinary_bitset(vocabulary);
        Self {
            vocab,
            fsm: ProtocolFsm::new(config),
            vocabulary,
            ordinary,
            position: 0,
        }
    }

    /// Resume from an FSM already advanced over the prompt / framework tokens.
    /// `position` is the accepted generated-token count the generation expects.
    pub fn from_fsm(
        vocab: ProtocolVocab,
        fsm: ProtocolFsm,
        vocabulary: usize,
        position: usize,
    ) -> Self {
        let ordinary = vocab.ordinary_bitset(vocabulary);
        Self {
            vocab,
            fsm,
            vocabulary,
            ordinary,
            position,
        }
    }

    pub fn vocab(&self) -> &ProtocolVocab {
        &self.vocab
    }

    pub fn fsm(&self) -> &ProtocolFsm {
        &self.fsm
    }

    pub fn fsm_mut(&mut self) -> &mut ProtocolFsm {
        &mut self.fsm
    }

    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    pub fn options(&self) -> StepOptions {
        self.fsm.options()
    }

    pub fn forced_symbol(&self) -> Option<(Symbol, Actor)> {
        self.fsm.options().forced()
    }

    /// Allowed model symbols as a packed bitset. Framework-only steps yield an
    /// empty mask; their token is supplied by `forced()` when it is concrete.
    pub fn allowed_mask(&self) -> Result<Arc<[u32]>, String> {
        let opts = self.fsm.options();
        let ordinary_allowed = opts.model.contains(&Symbol::Abstract(Abstract::Ordinary));
        let mut words = if ordinary_allowed {
            self.ordinary.to_vec()
        } else {
            vec![0u32; self.vocabulary.div_ceil(32)]
        };
        for symbol in &opts.model {
            let Symbol::Special(key) = symbol else {
                continue;
            };
            let id = self.vocab.token_id(*key).map_err(|e| e.to_string())?;
            let index = id as usize;
            if index < self.vocabulary {
                words[index / 32] |= 1u32 << (index % 32);
            }
        }
        Ok(words.into())
    }

    fn forced_token(&self, limit: usize) -> Result<Vec<TokenId>, String> {
        if limit == 0 {
            return Err("forced-token allowance must be positive".into());
        }
        let Some((symbol, _actor)) = self.fsm.options().forced() else {
            return Ok(Vec::new());
        };
        let Symbol::Special(key) = symbol else {
            return Ok(Vec::new());
        };
        let id = self.vocab.token_id(key).map_err(|e| e.to_string())?;
        if id as usize >= self.vocabulary {
            return Err(format!(
                "protocol special token {} ({}) is outside vocabulary {}",
                key.as_str(),
                id,
                self.vocabulary
            ));
        }
        Ok(vec![TokenId(id)])
    }
}

impl Constraint for ProtocolConstraint {
    fn position(&self) -> usize {
        self.position
    }

    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }

    fn stage(&self, tokens: &[TokenId]) -> Result<Box<dyn Constraint>, String> {
        let mut next = self.clone();
        for token in tokens {
            let symbol = next.vocab.symbol_of(token.0);
            next.fsm
                .advance(symbol, None)
                .map_err(|violation| violation.to_string())?;
            next.position += 1;
        }
        Ok(Box::new(next))
    }

    fn forced(&self, limit: usize) -> Result<Vec<TokenId>, String> {
        self.forced_token(limit)
    }

    fn mask(&self) -> Result<Arc<[u32]>, String> {
        self.allowed_mask()
    }
}

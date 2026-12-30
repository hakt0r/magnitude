use std::collections::BTreeSet;

use magnitude_executor::{
    CompletionWake, DomainError, ExecutorDomain, NativeFamily, PrefixValuation, ProgramFamily,
    RequestId, StateBindings,
};
use magnitude_scheduler::{
    owner::{between_flights, relieve, BetweenFlights, MemoryHost},
    publication::RequestError,
};

/// The between-flight memory step for a domain the runtime drives directly.
/// A request is never evicted here: the session owns its one unbroken
/// sequence.
pub struct Unrequested<'a, F: ProgramFamily> {
    pub domain: &'a mut ExecutorDomain<F>,
    pub memory: &'a mut BetweenFlights,
    pub now: u64,
}

impl<F: ProgramFamily> MemoryHost for Unrequested<'_, F> {
    type Family = F;

    fn domain(&mut self) -> &mut ExecutorDomain<F> {
        self.domain
    }

    fn memory(&mut self) -> &mut BetweenFlights {
        self.memory
    }

    fn now(&self) -> u64 {
        self.now
    }

    fn completion(&self) -> CompletionWake {
        CompletionWake::new(|| {})
    }

    fn advance_epoch(&mut self) {}

    fn unload(&mut self) {}

    fn evict_owed_prefixes(&mut self) -> bool {
        false
    }

    fn prefix_value(&self) -> Option<PrefixValuation> {
        None
    }

    fn evictable(&self) -> BTreeSet<RequestId> {
        BTreeSet::new()
    }

    fn preempt(&mut self, sequences: &[RequestId]) -> Result<(), RequestError> {
        Err(RequestError::Input(format!(
            "the duplex session does not preempt its own request {sequences:?}"
        )))
    }
}

pub fn between_steps(
    domain: &mut ExecutorDomain<NativeFamily>,
    memory: &mut BetweenFlights,
    bindings: &mut StateBindings,
    now: u64,
) -> Result<(), String> {
    let mut host = Unrequested {
        domain,
        memory,
        now,
    };
    match between_flights(&mut host, Some(bindings)) {
        Ok(true) => Err("the memory guarantee could not be kept: the model would unload".into()),
        Ok(false) => Ok(()),
        Err(error) => Err(error.to_string()),
    }
}

pub fn with_relief<T>(
    domain: &mut ExecutorDomain<NativeFamily>,
    memory: &mut BetweenFlights,
    bindings: &mut StateBindings,
    now: impl Fn() -> Result<u64, String>,
    mut attempt: impl FnMut(
        &mut ExecutorDomain<NativeFamily>,
        &mut StateBindings,
    ) -> Result<T, DomainError>,
) -> Result<T, String> {
    loop {
        let first = attempt(domain, bindings);
        let at = now()?;
        let mut host = Unrequested {
            domain,
            memory,
            now: at,
        };
        let relieved = relieve(&mut host, bindings, first, false, |host, bindings| {
            Ok(attempt(host.domain(), bindings))
        })
        .map_err(|error| error.to_string())?;
        match relieved.current {
            Ok(value) => return Ok(value),
            Err(DomainError::Capacity(_)) if relieved.pending => {
                between_steps(domain, memory, bindings, at)?;
                std::thread::yield_now();
            }
            Err(error) => return Err(error.to_string()),
        }
    }
}

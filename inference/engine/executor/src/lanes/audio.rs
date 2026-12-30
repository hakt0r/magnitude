//! Sole join of prepared audio controls and their planned device resources.

use crate::{
    InvariantError, NativeGraphOutputLease, NativeGraphWorkspaceLease, PoolClass, ResourceDomainId,
};
use magnitude_batching::ValidatedAudioBatch;

pub struct AudioLaunchInputs {
    batch: ValidatedAudioBatch,
    workspace: NativeGraphWorkspaceLease,
    output: NativeGraphOutputLease,
}

impl AudioLaunchInputs {
    pub fn new(
        batch: ValidatedAudioBatch,
        workspace: NativeGraphWorkspaceLease,
        output: NativeGraphOutputLease,
    ) -> Self {
        Self {
            batch,
            workspace,
            output,
        }
    }
}

pub struct ValidatedAudioLaunch {
    core: AudioLaunchCore,
    workspace: NativeGraphWorkspaceLease,
    output: NativeGraphOutputLease,
}

impl ValidatedAudioLaunch {
    pub fn new(
        inputs: AudioLaunchInputs,
        domain: &ResourceDomainId,
    ) -> Result<Self, (AudioLaunchInputs, InvariantError)> {
        if inputs.workspace.domain() != domain || inputs.output.domain() != domain {
            return Err((
                inputs,
                InvariantError {
                    context: "audio launch",
                    detail: "workspace or output lease differs from audio domain/class".into(),
                },
            ));
        }
        let AudioLaunchInputs {
            batch,
            workspace,
            output,
        } = inputs;
        Ok(Self {
            core: AudioLaunchCore {
                batch,
                domain: domain.clone(),
            },
            workspace,
            output,
        })
    }

    pub fn domain(&self) -> &ResourceDomainId {
        &self.core.domain
    }
    pub fn class(&self) -> PoolClass {
        PoolClass::Audio {
            frames: self.core.batch.class_frames(),
        }
    }
    pub(crate) fn execution_parts_mut(
        &mut self,
    ) -> (
        &AudioLaunchCore,
        &mut NativeGraphWorkspaceLease,
        &mut NativeGraphOutputLease,
    ) {
        (&self.core, &mut self.workspace, &mut self.output)
    }
    pub(crate) fn into_submission_parts(
        self,
    ) -> (
        AudioLaunchCore,
        NativeGraphWorkspaceLease,
        NativeGraphOutputLease,
    ) {
        (self.core, self.workspace, self.output)
    }
}

pub struct AudioLaunchCore {
    batch: ValidatedAudioBatch,
    domain: ResourceDomainId,
}

impl AudioLaunchCore {
    pub fn batch(&self) -> &ValidatedAudioBatch {
        &self.batch
    }
    pub fn into_batch(self) -> ValidatedAudioBatch {
        self.batch
    }
}

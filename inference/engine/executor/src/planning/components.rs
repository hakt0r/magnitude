use magnitude_artifacts::ArtifactIdentity;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArtifactComponentKind {
    Target,
    Projector,
    /// A separate draft model.
    Draft,
    /// The audio encoder component.
    Audio,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArtifactComponent {
    pub kind: ArtifactComponentKind,
    pub identity: ArtifactIdentity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentPlan {
    pub(super) target: ArtifactComponent,
    pub(super) head: Option<ArtifactComponent>,
    pub(super) vision: Option<ArtifactComponent>,
    pub(super) audio: Option<ArtifactComponent>,
}

impl ComponentPlan {
    pub fn target(&self) -> ArtifactComponent {
        self.target
    }

    pub fn head(&self) -> Option<ArtifactComponent> {
        self.head
    }

    pub fn vision(&self) -> Option<ArtifactComponent> {
        self.vision
    }

    pub fn audio(&self) -> Option<ArtifactComponent> {
        self.audio
    }
}

/// `head` enables the definition's drafter: its embedded head or its separate
/// draft, whichever it has (an executed definition carries at most one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentSelection {
    pub head: bool,
    pub vision: bool,
}

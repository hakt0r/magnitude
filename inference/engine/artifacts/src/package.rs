use crate::{
    ArtifactIdentity, Error, PackageIdentity, SplitError, TemplatePayload, TokenizerPayload,
    gguf::{self, Directory, FileHeaders, GgufArtifact, HeaderSource, TensorDescriptor},
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// One file of a package component.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentFile {
    pub path: PathBuf,
    pub size: u64,
}

/// Device-free description of one opened package component.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawComponentManifest")]
pub struct ComponentManifest {
    /// The component's files in shard order: one for an unsplit GGUF, the
    /// first naming the component. Never empty.
    pub files: Vec<ComponentFile>,
    pub identity: ArtifactIdentity,
    /// The component directory's tensors (see [`gguf::Directory`]).
    pub tensors: Vec<TensorDescriptor>,
}

/// Deserialization requires at least one file.
#[derive(Deserialize)]
struct RawComponentManifest {
    files: Vec<ComponentFile>,
    identity: ArtifactIdentity,
    tensors: Vec<TensorDescriptor>,
}

impl TryFrom<RawComponentManifest> for ComponentManifest {
    type Error = String;
    fn try_from(raw: RawComponentManifest) -> Result<Self, String> {
        if raw.files.is_empty() {
            return Err("a package component has at least one file".into());
        }
        Ok(Self {
            files: raw.files,
            identity: raw.identity,
            tensors: raw.tensors,
        })
    }
}

impl ComponentManifest {
    /// The path that names the component: its file, or a split GGUF's first
    /// shard.
    pub fn path(&self) -> &Path {
        &self.files[0].path
    }
}

/// The five token2wav GGUF paths a package carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token2WavPaths {
    pub encoder: PathBuf,
    pub flow: PathBuf,
    pub extra: PathBuf,
    pub hift: PathBuf,
    pub prompt: PathBuf,
}

impl Token2WavPaths {
    /// The standard file names in one token2wav directory.
    pub fn from_directory(directory: impl AsRef<Path>) -> Self {
        let directory = directory.as_ref();
        Self {
            encoder: directory.join("encoder.gguf"),
            flow: directory.join("flow_matching.gguf"),
            extra: directory.join("flow_extra.gguf"),
            hift: directory.join("causal_hift.gguf"),
            prompt: directory.join("prompt_cache.gguf"),
        }
    }

    /// The five paths in role order.
    pub fn paths(&self) -> [&Path; 5] {
        [
            self.encoder.as_path(),
            self.flow.as_path(),
            self.extra.as_path(),
            self.hift.as_path(),
            self.prompt.as_path(),
        ]
    }
}

/// Device-free description of the package's five token2wav GGUFs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Token2WavManifest {
    pub encoder: ComponentManifest,
    pub flow: ComponentManifest,
    pub extra: ComponentManifest,
    pub hift: ComponentManifest,
    pub prompt: ComponentManifest,
}

impl Token2WavManifest {
    fn paths(&self) -> Token2WavPaths {
        Token2WavPaths {
            encoder: self.encoder.path().to_path_buf(),
            flow: self.flow.path().to_path_buf(),
            extra: self.extra.path().to_path_buf(),
            hift: self.hift.path().to_path_buf(),
            prompt: self.prompt.path().to_path_buf(),
        }
    }
}

/// The five opened token2wav artifacts of a package.
#[derive(Debug)]
pub struct Token2WavComponents {
    encoder: GgufArtifact,
    flow: GgufArtifact,
    extra: GgufArtifact,
    hift: GgufArtifact,
    prompt: GgufArtifact,
}

impl Token2WavComponents {
    pub fn encoder(&self) -> &GgufArtifact {
        &self.encoder
    }

    pub fn flow(&self) -> &GgufArtifact {
        &self.flow
    }

    pub fn extra(&self) -> &GgufArtifact {
        &self.extra
    }

    pub fn hift(&self) -> &GgufArtifact {
        &self.hift
    }

    pub fn prompt(&self) -> &GgufArtifact {
        &self.prompt
    }

    pub fn directories(&self) -> Token2WavDirectories<'_> {
        Token2WavDirectories {
            encoder: self.encoder.directory(),
            flow: self.flow.directory(),
            extra: self.extra.directory(),
            hift: self.hift.directory(),
            prompt: self.prompt.directory(),
        }
    }
}

/// The five token2wav component headers.
#[derive(Clone, Copy, Debug)]
pub struct Token2WavDirectories<'a> {
    pub encoder: &'a Directory,
    pub flow: &'a Directory,
    pub extra: &'a Directory,
    pub hift: &'a Directory,
    pub prompt: &'a Directory,
}

/// Description of the package admitted by the host. The opened package itself
/// is shared with the numerical worker so all reads use the admitted files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageManifest {
    pub identity: PackageIdentity,
    pub target: ComponentManifest,
    pub projector: Option<ComponentManifest>,
    /// A separate draft model, carrying its own component identity.
    pub draft: Option<ComponentManifest>,
    /// The optional audio encoder component.
    #[serde(default)]
    pub audio: Option<ComponentManifest>,
    /// The optional TTS decoder component.
    #[serde(default)]
    pub tts: Option<ComponentManifest>,
    /// The optional token2wav synthesis component.
    #[serde(default)]
    pub token2wav: Option<Token2WavManifest>,
}

/// Validated package metadata when tensor payloads have not been downloaded.
/// It cannot be used as an import source: the open `Package` remains the
/// authority for payload-backed execution.
#[derive(Debug)]
pub struct PackageHeaders {
    target: HeaderComponent,
    projector: Option<HeaderComponent>,
    draft: Option<(HeaderComponent, ArtifactIdentity)>,
    audio: Option<HeaderComponent>,
    audio_identity: Option<ArtifactIdentity>,
    tts: Option<HeaderComponent>,
    tts_identity: Option<ArtifactIdentity>,
    token2wav: Option<HeaderToken2Wav>,
    identity: PackageIdentity,
}

/// One token2wav component's five headers and identities.
#[derive(Debug)]
struct HeaderToken2Wav {
    encoder: HeaderComponent,
    flow: HeaderComponent,
    extra: HeaderComponent,
    hift: HeaderComponent,
    prompt: HeaderComponent,
    identities: [ArtifactIdentity; 5],
}

impl HeaderToken2Wav {
    fn inspect(paths: &Token2WavPaths, headers: &dyn HeaderSource) -> Result<Self, Error> {
        Ok(Self {
            encoder: HeaderComponent::inspect(&paths.encoder, headers)?,
            flow: HeaderComponent::inspect(&paths.flow, headers)?,
            extra: HeaderComponent::inspect(&paths.extra, headers)?,
            hift: HeaderComponent::inspect(&paths.hift, headers)?,
            prompt: HeaderComponent::inspect(&paths.prompt, headers)?,
            identities: [
                ArtifactIdentity::for_open(),
                ArtifactIdentity::for_open(),
                ArtifactIdentity::for_open(),
                ArtifactIdentity::for_open(),
                ArtifactIdentity::for_open(),
            ],
        })
    }

    fn directories(&self) -> Token2WavDirectories<'_> {
        Token2WavDirectories {
            encoder: &self.encoder.directory,
            flow: &self.flow.directory,
            extra: &self.extra.directory,
            hift: &self.hift.directory,
            prompt: &self.prompt.directory,
        }
    }

    fn manifest(&self) -> Token2WavManifest {
        Token2WavManifest {
            encoder: self.encoder.manifest(self.identities[0]),
            flow: self.flow.manifest(self.identities[1]),
            extra: self.extra.manifest(self.identities[2]),
            hift: self.hift.manifest(self.identities[3]),
            prompt: self.prompt.manifest(self.identities[4]),
        }
    }

    fn into_manifest(self) -> Token2WavManifest {
        Token2WavManifest {
            encoder: self.encoder.into_manifest(self.identities[0]),
            flow: self.flow.into_manifest(self.identities[1]),
            extra: self.extra.into_manifest(self.identities[2]),
            hift: self.hift.into_manifest(self.identities[3]),
            prompt: self.prompt.into_manifest(self.identities[4]),
        }
    }
}

/// One component's headers and its files' logical sizes.
#[derive(Debug)]
struct HeaderComponent {
    directory: Directory,
    files: Vec<ComponentFile>,
}

impl HeaderComponent {
    fn inspect(path: &Path, headers: &dyn HeaderSource) -> Result<Self, Error> {
        Self::inspect_shards(&[path.to_path_buf()], headers)
    }

    fn inspect_shards(paths: &[PathBuf], headers: &dyn HeaderSource) -> Result<Self, Error> {
        let (directory, files) = gguf::inspect_component_headers(paths, headers)?;
        Ok(Self {
            directory,
            files: files
                .into_iter()
                .map(|(path, size)| ComponentFile { path, size })
                .collect(),
        })
    }

    fn manifest(&self, identity: ArtifactIdentity) -> ComponentManifest {
        ComponentManifest {
            files: self.files.clone(),
            identity,
            tensors: self.directory.tensors.clone(),
        }
    }

    fn into_manifest(self, identity: ArtifactIdentity) -> ComponentManifest {
        ComponentManifest {
            files: self.files,
            identity,
            tensors: self.directory.tensors,
        }
    }
}

impl PackageHeaders {
    /// Inspect a target's headers (every shard when `target` is the first
    /// shard of a split GGUF) and an optional explicit projector header.
    /// No tensor payload is read or required to exist.
    pub fn open(target: impl AsRef<Path>, projector: Option<&Path>) -> Result<Self, Error> {
        Self::open_with_audio(target, projector, None)
    }

    /// Inspect a target, projector and optional audio component headers.
    pub fn open_with_audio(
        target: impl AsRef<Path>,
        projector: Option<&Path>,
        audio: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::open_audio_from(target, projector, audio, &FileHeaders)
    }

    pub fn open_audio_from(
        target: impl AsRef<Path>,
        projector: Option<&Path>,
        audio: Option<&Path>,
        headers: &dyn HeaderSource,
    ) -> Result<Self, Error> {
        Self::open_shards_from_audio(&[target.as_ref().to_path_buf()], projector, audio, headers)
    }

    /// [`Self::open`] with headers from `headers`.
    pub fn open_from(
        target: impl AsRef<Path>,
        projector: Option<&Path>,
        headers: &dyn HeaderSource,
    ) -> Result<Self, Error> {
        Self::open_shards_from_audio(&[target.as_ref().to_path_buf()], projector, None, headers)
    }

    /// Inspect a target's headers from its explicit shard paths (in shard
    /// order) and an optional explicit projector header. No tensor payload is
    /// read or required to exist.
    pub fn open_shards(target_shards: &[PathBuf], projector: Option<&Path>) -> Result<Self, Error> {
        Self::open_shards_from(target_shards, projector, &FileHeaders)
    }

    /// [`Self::open_shards`] with headers from `headers`.
    pub fn open_shards_from(
        target_shards: &[PathBuf],
        projector: Option<&Path>,
        headers: &dyn HeaderSource,
    ) -> Result<Self, Error> {
        Self::open_shards_from_audio(target_shards, projector, None, headers)
    }

    pub fn open_shards_from_audio(
        target_shards: &[PathBuf],
        projector: Option<&Path>,
        audio: Option<&Path>,
        headers: &dyn HeaderSource,
    ) -> Result<Self, Error> {
        Self::open_shards_from_components(target_shards, projector, audio, None, None, headers)
    }

    /// Inspect a target's headers and its optional audio, TTS and token2wav
    /// components.
    pub fn open_shards_from_components(
        target_shards: &[PathBuf],
        projector: Option<&Path>,
        audio: Option<&Path>,
        tts: Option<&Path>,
        token2wav: Option<&Token2WavPaths>,
        headers: &dyn HeaderSource,
    ) -> Result<Self, Error> {
        require_distinct_files(
            target_shards.iter().map(PathBuf::as_path),
            projector,
            headers,
            DISTINCT_PROJECTOR,
        )?;
        let target = HeaderComponent::inspect_shards(target_shards, headers)?;
        require_distinct_files(
            target.files.iter().map(|file| file.path.as_path()),
            projector,
            headers,
            DISTINCT_PROJECTOR,
        )?;
        let projector = projector
            .map(|projector| HeaderComponent::inspect(projector, headers))
            .transpose()?;
        if let Some(audio) = audio {
            let others = target
                .files
                .iter()
                .chain(projector.iter().flat_map(|projector| &projector.files))
                .map(|file| file.path.as_path());
            require_distinct_files(others, [audio], headers, DISTINCT_AUDIO)?;
        }
        let audio = audio
            .map(|audio| HeaderComponent::inspect(audio, headers))
            .transpose()?;
        if let Some(tts) = tts {
            let others = target
                .files
                .iter()
                .chain(projector.iter().flat_map(|projector| &projector.files))
                .chain(audio.iter().flat_map(|audio| &audio.files))
                .map(|file| file.path.as_path());
            require_distinct_files(others, [tts], headers, DISTINCT_TTS)?;
        }
        let tts = tts
            .map(|tts| HeaderComponent::inspect(tts, headers))
            .transpose()?;
        if let Some(paths) = token2wav {
            let mut preceding: Vec<&Path> = Vec::with_capacity(5);
            for path in paths.paths() {
                let others = target
                    .files
                    .iter()
                    .chain(projector.iter().flat_map(|projector| &projector.files))
                    .chain(audio.iter().flat_map(|audio| &audio.files))
                    .chain(tts.iter().flat_map(|tts| &tts.files))
                    .map(|file| file.path.as_path())
                    .chain(preceding.iter().copied());
                require_distinct_files(others, [path], headers, DISTINCT_TOKEN2WAV)?;
                preceding.push(path);
            }
        }
        let token2wav = token2wav
            .map(|paths| HeaderToken2Wav::inspect(paths, headers))
            .transpose()?;
        let identity = PackageIdentity {
            target: ArtifactIdentity::for_open(),
            projector: projector.as_ref().map(|_| ArtifactIdentity::for_open()),
        };
        let audio_identity = Self::audio_identity_for(&audio);
        let tts_identity = Self::tts_identity_for(&tts);
        Ok(Self {
            target,
            projector,
            draft: None,
            audio,
            audio_identity,
            tts,
            tts_identity,
            token2wav,
            identity,
        })
    }

    fn audio_identity_for(audio: &Option<HeaderComponent>) -> Option<ArtifactIdentity> {
        audio.as_ref().map(|_| ArtifactIdentity::for_open())
    }

    fn tts_identity_for(tts: &Option<HeaderComponent>) -> Option<ArtifactIdentity> {
        tts.as_ref().map(|_| ArtifactIdentity::for_open())
    }

    /// Inspect one component's headers from disk without attaching it to a
    /// package yet, so a caller can overlap draft inspection with target
    /// inspection and attach the result via [`Self::add_preopened_draft`].
    pub fn inspect_component(path: &Path) -> Result<(Directory, Vec<ComponentFile>), Error> {
        let component = HeaderComponent::inspect(path, &FileHeaders)?;
        Ok((component.directory, component.files))
    }

    /// Add a separate draft model's header as a component of the package.
    /// On failure the package keeps its target and projector.
    pub fn add_draft(&mut self, draft: &Path) -> Result<(), Error> {
        self.add_draft_from(draft, &FileHeaders)
    }

    /// [`Self::add_draft`] with the draft's header from `headers`.
    pub fn add_draft_from(
        &mut self,
        draft: &Path,
        headers: &dyn HeaderSource,
    ) -> Result<(), Error> {
        let component = HeaderComponent::inspect(draft, headers)?;
        self.add_preopened_draft_with(draft, component.directory, component.files, headers)
    }

    /// Attach a previously inspected draft component ([`Self::inspect_component`])
    /// to this package after verifying it is distinct from the target and
    /// projector.
    pub fn add_preopened_draft(
        &mut self,
        draft: &Path,
        directory: Directory,
        files: Vec<ComponentFile>,
    ) -> Result<(), Error> {
        self.add_preopened_draft_with(draft, directory, files, &FileHeaders)
    }

    fn add_preopened_draft_with(
        &mut self,
        draft: &Path,
        directory: Directory,
        files: Vec<ComponentFile>,
        headers: &dyn HeaderSource,
    ) -> Result<(), Error> {
        let others = self
            .target
            .files
            .iter()
            .chain(self.projector.iter().flat_map(|projector| &projector.files))
            .map(|file| file.path.as_path());
        require_distinct_files(others, [draft], headers, DISTINCT_DRAFT)?;
        self.draft = Some((
            HeaderComponent { directory, files },
            ArtifactIdentity::for_open(),
        ));
        Ok(())
    }

    pub fn target(&self) -> &Directory {
        &self.target.directory
    }

    pub fn projector(&self) -> Option<&Directory> {
        self.projector
            .as_ref()
            .map(|projector| &projector.directory)
    }

    pub fn draft(&self) -> Option<&Directory> {
        self.draft.as_ref().map(|(draft, _)| &draft.directory)
    }

    pub fn audio(&self) -> Option<&Directory> {
        self.audio.as_ref().map(|audio| &audio.directory)
    }

    pub fn tts(&self) -> Option<&Directory> {
        self.tts.as_ref().map(|tts| &tts.directory)
    }

    pub fn token2wav(&self) -> Option<Token2WavDirectories<'_>> {
        self.token2wav.as_ref().map(HeaderToken2Wav::directories)
    }

    pub fn identity(&self) -> PackageIdentity {
        self.identity
    }

    /// The manifest a payload-backed open of the same files would admit:
    /// planning reads only component files, identities and tensor
    /// directories, so header-only material plans exactly as a load does.
    pub fn manifest(&self) -> PackageManifest {
        PackageManifest {
            identity: self.identity,
            target: self.target.manifest(self.identity.target),
            projector: self
                .projector
                .as_ref()
                .zip(self.identity.projector)
                .map(|(projector, identity)| projector.manifest(identity)),
            draft: self
                .draft
                .as_ref()
                .map(|(draft, identity)| draft.manifest(*identity)),
            audio: self
                .audio
                .as_ref()
                .zip(self.audio_identity)
                .map(|(audio, identity)| audio.manifest(identity)),
            tts: self
                .tts
                .as_ref()
                .zip(self.tts_identity)
                .map(|(tts, identity)| tts.manifest(identity)),
            token2wav: self.token2wav.as_ref().map(HeaderToken2Wav::manifest),
        }
    }

    /// Consume these headers into a [`PackageManifest`] without cloning the
    /// component tensor directories.
    pub fn into_manifest(self) -> PackageManifest {
        PackageManifest {
            identity: self.identity,
            target: self.target.into_manifest(self.identity.target),
            projector: self
                .projector
                .zip(self.identity.projector)
                .map(|(projector, identity)| projector.into_manifest(identity)),
            draft: self
                .draft
                .map(|(draft, identity)| draft.into_manifest(identity)),
            audio: self
                .audio
                .zip(self.audio_identity)
                .map(|(audio, identity)| audio.into_manifest(identity)),
            tts: self
                .tts
                .zip(self.tts_identity)
                .map(|(tts, identity)| tts.into_manifest(identity)),
            token2wav: self.token2wav.map(HeaderToken2Wav::into_manifest),
        }
    }
}

/// A target GGUF and its optional projector and draft components.
///
/// The package establishes component ownership and identity only. A model-family
/// adapter decides whether the metadata describes a supported target/projector.
#[derive(Debug)]
pub struct Package {
    target: GgufArtifact,
    /// The model store: the directory the target's file lies in, its links
    /// followed ([`model_store`]), resolved as the package opens.
    store: PathBuf,
    projector: Option<GgufArtifact>,
    draft: Option<GgufArtifact>,
    audio: Option<GgufArtifact>,
    tts: Option<GgufArtifact>,
    token2wav: Option<Token2WavComponents>,
    identity: PackageIdentity,
    tokenizer: TokenizerPayload,
    templates: TemplatePayload,
}

impl Package {
    /// Opens a target and discovers an unambiguous `mmproj-*.gguf` sibling.
    pub fn open(target: impl AsRef<Path>) -> Result<Self, Error> {
        let target = target.as_ref();
        let projector = discover_projector(target)?;
        Self::open_paths(target, projector.as_deref())
    }

    /// Opens a target without attempting projector discovery.
    pub fn open_without_projector(target: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_paths(target.as_ref(), None)
    }

    /// Opens a target with an explicitly configured projector component.
    pub fn open_with_projector(
        target: impl AsRef<Path>,
        projector: impl AsRef<Path>,
    ) -> Result<Self, Error> {
        Self::open_paths(target.as_ref(), Some(projector.as_ref()))
    }

    /// Opens a target from its explicit shard paths (in shard order) with an
    /// optional explicit projector component.
    pub fn open_target_shards(
        target_shards: &[PathBuf],
        projector: Option<&Path>,
    ) -> Result<Self, Error> {
        require_distinct_files(
            target_shards.iter().map(PathBuf::as_path),
            projector,
            &FileHeaders,
            DISTINCT_PROJECTOR,
        )?;
        let target = GgufArtifact::open_shards(target_shards)?;
        let projector = projector.map(GgufArtifact::open).transpose()?;
        require_distinct_files(
            target.sources().map(|source| source.path()),
            projector
                .iter()
                .flat_map(GgufArtifact::sources)
                .map(|source| source.path()),
            &FileHeaders,
            DISTINCT_PROJECTOR,
        )?;
        let identity = PackageIdentity {
            target: target.identity(),
            projector: projector.as_ref().map(GgufArtifact::identity),
        };
        let first = target
            .sources()
            .next()
            .expect("open_shards returns at least one shard")
            .path();
        let store = model_store(first)?;
        let tokenizer = TokenizerPayload::from_directory(target.directory());
        let templates = TemplatePayload::from_directory(
            target.directory(),
            &component_files(&target)[0].path.display().to_string(),
        )?;
        Ok(Self {
            target,
            store,
            projector,
            draft: None,
            audio: None,
            tts: None,
            token2wav: None,
            identity,
            tokenizer,
            templates,
        })
    }

    /// Opens a target from its explicit shard paths (in shard order) and
    /// discovers an unambiguous `mmproj-*.gguf` sibling beside the first shard.
    pub fn open_target_shards_discovering_projector(
        target_shards: &[PathBuf],
    ) -> Result<Self, Error> {
        let first = target_shards.first().ok_or(SplitError::Empty)?;
        let projector = discover_projector(first)?;
        Self::open_target_shards(target_shards, projector.as_deref())
    }

    /// Opens exactly the package a host admitted, in another process: each
    /// component must still have the admitted size and tensor directory, and
    /// the opened package carries the host's identities so both sides name
    /// the same package.
    pub fn open_manifest(manifest: &PackageManifest) -> Result<Self, Error> {
        Self::open_manifest_with(manifest, None)
    }

    /// [`Self::open_manifest`] with an optional explicit audio component
    /// path. A manifest that already names its audio component keeps it; an
    /// explicit path attaches one to a manifest opened without it.
    pub fn open_manifest_with(
        manifest: &PackageManifest,
        audio: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::open_manifest_with_tts(manifest, audio, None)
    }

    pub fn open_manifest_with_tts(
        manifest: &PackageManifest,
        audio: Option<&Path>,
        tts: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::open_manifest_with_token2wav(manifest, audio, tts, None)
    }

    /// [`Self::open_manifest`] with optional explicit audio, TTS and token2wav
    /// components. A manifest that already names a component keeps it.
    pub fn open_manifest_with_token2wav(
        manifest: &PackageManifest,
        audio: Option<&Path>,
        tts: Option<&Path>,
        token2wav: Option<&Token2WavPaths>,
    ) -> Result<Self, Error> {
        let target_shards: Vec<PathBuf> = manifest
            .target
            .files
            .iter()
            .map(|file| file.path.clone())
            .collect();
        let mut package = Self::open_target_shards(
            &target_shards,
            manifest.projector.as_ref().map(ComponentManifest::path),
        )?;
        let admitted = |artifact: &mut GgufArtifact, component: &ComponentManifest| {
            if component_files(artifact) != component.files
                || artifact.directory().tensors != component.tensors
            {
                return Err(Error::Invalid(format!(
                    "{} differs from the admitted package component",
                    component.path().display()
                )));
            }
            artifact.adopt_identity(component.identity);
            Ok(())
        };
        if let Some(draft) = &manifest.draft {
            package = package.with_draft(draft.path())?;
        }
        admitted(&mut package.target, &manifest.target)?;
        if let (Some(artifact), Some(component)) =
            (package.projector.as_mut(), manifest.projector.as_ref())
        {
            admitted(artifact, component)?;
        }
        if let (Some(artifact), Some(component)) = (package.draft.as_mut(), manifest.draft.as_ref())
        {
            admitted(artifact, component)?;
        }
        match (&manifest.audio, audio) {
            (Some(component), _) => {
                package = package.with_audio(component.path())?;
                if let Some(artifact) = package.audio.as_mut() {
                    admitted(artifact, component)?;
                }
            }
            (None, Some(audio)) => package = package.with_audio(audio)?,
            (None, None) => {}
        }
        match (&manifest.tts, tts) {
            (Some(component), _) => {
                package = package.with_tts(component.path())?;
                if let Some(artifact) = package.tts.as_mut() {
                    admitted(artifact, component)?;
                }
            }
            (None, Some(tts)) => package = package.with_tts(tts)?,
            (None, None) => {}
        }
        match (&manifest.token2wav, token2wav) {
            (Some(components), _) => {
                package = package.with_token2wav(&components.paths())?;
                if let Some(artifacts) = package.token2wav.as_mut() {
                    admitted(&mut artifacts.encoder, &components.encoder)?;
                    admitted(&mut artifacts.flow, &components.flow)?;
                    admitted(&mut artifacts.extra, &components.extra)?;
                    admitted(&mut artifacts.hift, &components.hift)?;
                    admitted(&mut artifacts.prompt, &components.prompt)?;
                }
            }
            (None, Some(token2wav)) => package = package.with_token2wav(token2wav)?,
            (None, None) => {}
        }
        package.identity = manifest.identity;
        Ok(package)
    }

    /// Add a separate draft model (a DFlash or DSpark GGUF) as a component
    /// of the package.
    pub fn with_draft(mut self, draft: impl AsRef<Path>) -> Result<Self, Error> {
        let draft = GgufArtifact::open(draft.as_ref())?;
        let others = self
            .target
            .sources()
            .chain(self.projector.iter().flat_map(GgufArtifact::sources))
            .chain(self.audio.iter().flat_map(GgufArtifact::sources))
            .chain(self.tts.iter().flat_map(GgufArtifact::sources))
            .chain(self.token2wav.iter().flat_map(|token2wav| {
                [
                    &token2wav.encoder,
                    &token2wav.flow,
                    &token2wav.extra,
                    &token2wav.hift,
                    &token2wav.prompt,
                ]
                .into_iter()
                .flat_map(GgufArtifact::sources)
            }))
            .map(|source| source.path());
        require_distinct_files(
            others,
            draft.sources().map(|source| source.path()),
            &FileHeaders,
            DISTINCT_DRAFT,
        )?;
        self.draft = Some(draft);
        Ok(self)
    }

    /// Add an audio encoder component to the package.
    pub fn with_audio(mut self, audio: impl AsRef<Path>) -> Result<Self, Error> {
        let audio = GgufArtifact::open(audio.as_ref())?;
        let others = self
            .target
            .sources()
            .chain(self.projector.iter().flat_map(GgufArtifact::sources))
            .chain(self.draft.iter().flat_map(GgufArtifact::sources))
            .chain(self.tts.iter().flat_map(GgufArtifact::sources))
            .chain(self.token2wav.iter().flat_map(|token2wav| {
                [
                    &token2wav.encoder,
                    &token2wav.flow,
                    &token2wav.extra,
                    &token2wav.hift,
                    &token2wav.prompt,
                ]
                .into_iter()
                .flat_map(GgufArtifact::sources)
            }))
            .map(|source| source.path());
        require_distinct_files(
            others,
            audio.sources().map(|source| source.path()),
            &FileHeaders,
            DISTINCT_AUDIO,
        )?;
        self.audio = Some(audio);
        Ok(self)
    }

    /// Add a TTS decoder component to the package.
    pub fn with_tts(mut self, tts: impl AsRef<Path>) -> Result<Self, Error> {
        let tts = GgufArtifact::open(tts.as_ref())?;
        let others = self
            .target
            .sources()
            .chain(self.projector.iter().flat_map(GgufArtifact::sources))
            .chain(self.draft.iter().flat_map(GgufArtifact::sources))
            .chain(self.audio.iter().flat_map(GgufArtifact::sources))
            .chain(self.token2wav.iter().flat_map(|token2wav| {
                [
                    &token2wav.encoder,
                    &token2wav.flow,
                    &token2wav.extra,
                    &token2wav.hift,
                    &token2wav.prompt,
                ]
                .into_iter()
                .flat_map(GgufArtifact::sources)
            }))
            .map(|source| source.path());
        require_distinct_files(
            others,
            tts.sources().map(|source| source.path()),
            &FileHeaders,
            DISTINCT_TTS,
        )?;
        self.tts = Some(tts);
        Ok(self)
    }

    /// Add the five token2wav synthesis artifacts to the package.
    pub fn with_token2wav(mut self, paths: &Token2WavPaths) -> Result<Self, Error> {
        let mut artifacts = Vec::with_capacity(5);
        for path in paths.paths() {
            let artifact = GgufArtifact::open(path)?;
            let others = self
                .target
                .sources()
                .chain(self.projector.iter().flat_map(GgufArtifact::sources))
                .chain(self.draft.iter().flat_map(GgufArtifact::sources))
                .chain(self.audio.iter().flat_map(GgufArtifact::sources))
                .chain(self.tts.iter().flat_map(GgufArtifact::sources))
                .chain(artifacts.iter().flat_map(GgufArtifact::sources))
                .map(|source| source.path());
            require_distinct_files(
                others,
                artifact.sources().map(|source| source.path()),
                &FileHeaders,
                DISTINCT_TOKEN2WAV,
            )?;
            artifacts.push(artifact);
        }
        let [encoder, flow, extra, hift, prompt] = artifacts
            .try_into()
            .map_err(|_| Error::Invalid("a token2wav component needs five artifacts".into()))?;
        self.token2wav = Some(Token2WavComponents {
            encoder,
            flow,
            extra,
            hift,
            prompt,
        });
        Ok(self)
    }

    /// Add the five token2wav artifacts from the standard names in one
    /// directory.
    pub fn with_token2wav_dir(self, directory: impl AsRef<Path>) -> Result<Self, Error> {
        self.with_token2wav(&Token2WavPaths::from_directory(directory))
    }

    fn open_paths(target_path: &Path, projector_path: Option<&Path>) -> Result<Self, Error> {
        Self::open_target_shards(&[target_path.to_path_buf()], projector_path)
    }

    pub fn target(&self) -> &GgufArtifact {
        &self.target
    }

    /// The model store the target was opened from ([`model_store`]).
    pub fn store(&self) -> &Path {
        &self.store
    }

    pub fn projector(&self) -> Option<&GgufArtifact> {
        self.projector.as_ref()
    }

    pub fn draft(&self) -> Option<&GgufArtifact> {
        self.draft.as_ref()
    }

    pub fn audio(&self) -> Option<&GgufArtifact> {
        self.audio.as_ref()
    }

    pub fn tts(&self) -> Option<&GgufArtifact> {
        self.tts.as_ref()
    }

    pub fn token2wav(&self) -> Option<&Token2WavComponents> {
        self.token2wav.as_ref()
    }

    pub fn identity(&self) -> PackageIdentity {
        self.identity
    }

    pub fn tokenizer(&self) -> &TokenizerPayload {
        &self.tokenizer
    }

    pub fn templates(&self) -> &TemplatePayload {
        &self.templates
    }

    pub fn manifest(&self) -> PackageManifest {
        PackageManifest {
            identity: self.identity,
            target: component_manifest(&self.target),
            projector: self.projector.as_ref().map(component_manifest),
            draft: self.draft.as_ref().map(component_manifest),
            audio: self.audio.as_ref().map(component_manifest),
            tts: self.tts.as_ref().map(component_manifest),
            token2wav: self.token2wav.as_ref().map(|token2wav| Token2WavManifest {
                encoder: component_manifest(token2wav.encoder()),
                flow: component_manifest(token2wav.flow()),
                extra: component_manifest(token2wav.extra()),
                hift: component_manifest(token2wav.hift()),
                prompt: component_manifest(token2wav.prompt()),
            }),
        }
    }
}

const DISTINCT_PROJECTOR: &str = "target and projector must be distinct package components";
const DISTINCT_DRAFT: &str = "the draft must be a distinct package component";
const DISTINCT_AUDIO: &str = "the audio component must be a distinct package component";
const DISTINCT_TTS: &str = "the TTS component must be a distinct package component";
const DISTINCT_TOKEN2WAV: &str = "the token2wav components must be distinct package components";

/// Cross-platform underlying-file identity used for every duplicate-component
/// check in this module: `(dev, ino)` on Unix, canonicalized and normalized
/// path on non-Unix, with an absolute-path fallback when metadata or
/// canonicalization is unavailable (e.g. virtual [`HeaderSource`] paths).
#[derive(PartialEq, Eq)]
enum FileIdentity {
    #[cfg(unix)]
    Inode(u64, u64),
    Path(PathBuf),
}

impl FileIdentity {
    fn of(path: &Path) -> Self {
        #[cfg(unix)]
        if let Ok(metadata) = std::fs::metadata(path) {
            use std::os::unix::fs::MetadataExt;
            return Self::Inode(metadata.dev(), metadata.ino());
        }
        #[cfg(not(unix))]
        let resolved = path
            .canonicalize()
            .or_else(|_| std::path::absolute(path))
            .unwrap_or_else(|_| path.to_path_buf());
        #[cfg(unix)]
        let resolved = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        Self::Path(normalize_identity_path(resolved))
    }
}

pub(crate) fn same_disk_file(left: &Path, right: &Path) -> Result<bool, Error> {
    if left == right {
        return Ok(true);
    }
    Ok(FileIdentity::of(left) == FileIdentity::of(right))
}

fn normalize_identity_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(raw) = path.to_str() {
        let stripped = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
            format!(r"\\{unc}")
        } else {
            raw.strip_prefix(r"\\?\").unwrap_or(raw).to_owned()
        };
        return PathBuf::from(stripped.replace('/', r"\").to_lowercase());
    }
    path
}

/// Verify that no file in `left` refers to the same underlying file as any
/// file in `right`, using `headers`'s file-identity check.
fn require_distinct_files<'a>(
    left: impl IntoIterator<Item = &'a Path>,
    right: impl IntoIterator<Item = &'a Path>,
    headers: &dyn HeaderSource,
    message: &'static str,
) -> Result<(), Error> {
    let right: Vec<&Path> = right.into_iter().collect();
    if right.is_empty() {
        return Ok(());
    }
    for path in left {
        for other in &right {
            if headers.same_file(path, other)? {
                return Err(Error::Invalid(message.into()));
            }
        }
    }
    Ok(())
}

fn component_files(artifact: &GgufArtifact) -> Vec<ComponentFile> {
    artifact
        .sources()
        .map(|source| ComponentFile {
            path: source.path().to_path_buf(),
            size: source.size(),
        })
        .collect()
}

fn component_manifest(artifact: &GgufArtifact) -> ComponentManifest {
    ComponentManifest {
        files: component_files(artifact),
        identity: artifact.identity(),
        tensors: artifact.directory().tensors.clone(),
    }
}

/// The model store of `target`: the directory its file lies in, its links
/// followed. A content-addressed snapshot names its files by links into a
/// blob store that may lie in another directory, on another volume, and
/// that store is where its reads are served from: what the measurement job
/// measures a read line of (writing its probe there) and a streamed load
/// prices its reads on.
pub fn model_store(target: &Path) -> Result<PathBuf, Error> {
    let file = target.canonicalize()?;
    file.parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| Error::Invalid(format!("{} has no directory", file.display())))
}

fn discover_projector(target: &Path) -> Result<Option<PathBuf>, Error> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let target_id = FileIdentity::of(target);
    let mut projectors = Vec::new();
    for entry in std::fs::read_dir(parent)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if path.is_file()
            && name.starts_with("mmproj-")
            && name.ends_with(".gguf")
            && FileIdentity::of(&path) != target_id
        {
            projectors.push(path);
        }
    }
    projectors.sort();
    match projectors.len() {
        0 => Ok(None),
        1 => Ok(projectors.pop()),
        _ => Err(Error::AmbiguousProjectors(projectors)),
    }
}

#[cfg(test)]
mod tests {
    use super::{Package, PackageHeaders};
    use crate::gguf::{
        Encoding, Metadata, Scalar, StoredHeader, StoredMetadata, StoredType, Value, ValueType,
    };
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temporary_directory(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "magnitude-package-{tag}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_shard(
        path: &Path,
        split_no: u64,
        split_count: u64,
        split_tensors: Option<u64>,
        name: Option<&str>,
        tensors: &[(&str, Vec<u64>, Encoding)],
        fill: u8,
    ) -> PathBuf {
        let mut metadata = vec![
            StoredMetadata {
                metadata: Metadata {
                    name: "split.no".into(),
                    value: Value::Scalar(Scalar::Unsigned(split_no)),
                },
                stored: StoredType::Scalar(ValueType::U16),
            },
            StoredMetadata {
                metadata: Metadata {
                    name: "split.count".into(),
                    value: Value::Scalar(Scalar::Unsigned(split_count)),
                },
                stored: StoredType::Scalar(ValueType::U16),
            },
        ];
        if let Some(count) = split_tensors {
            metadata.push(StoredMetadata {
                metadata: Metadata {
                    name: "split.tensors.count".into(),
                    value: Value::Scalar(Scalar::Unsigned(count)),
                },
                stored: StoredType::Scalar(ValueType::U32),
            });
        }
        if let Some(name) = name {
            metadata.push(StoredMetadata {
                metadata: Metadata {
                    name: "general.name".into(),
                    value: Value::Scalar(Scalar::String(name.into())),
                },
                stored: StoredType::Scalar(ValueType::String),
            });
        }
        let header = StoredHeader::new(
            3,
            metadata,
            tensors
                .iter()
                .map(|(name, shape, encoding)| ((*name).to_owned(), shape.clone(), *encoding)),
        )
        .unwrap();
        let mut bytes = header.encode().unwrap();
        let alignment = header.alignment().unwrap();
        let data_offset = bytes.len() as u64;
        for tensor in &header.tensors {
            let start = (data_offset + tensor.offset) as usize;
            if bytes.len() < start {
                bytes.resize(start, 0);
            }
            bytes.resize(start + tensor.nbytes as usize, fill);
        }
        let end = (bytes.len() as u64).next_multiple_of(alignment) as usize;
        bytes.resize(end, 0);
        std::fs::write(path, bytes).unwrap();
        path.to_path_buf()
    }

    #[test]
    fn open_shards_and_open_manifest_support_cross_directory_non_standard_splits() {
        let root = temporary_directory("cross-dir-split");
        let sub = root.join("Q4_K_M");
        std::fs::create_dir_all(&sub).unwrap();

        let shard0 = write_shard(
            &sub.join("model-00001-of-00003.gguf"),
            0,
            3,
            Some(2),
            Some("cross-dir-split"),
            &[],
            0,
        );
        let shard1 = write_shard(
            &sub.join("model-00002-of-00003.gguf"),
            1,
            3,
            None,
            None,
            &[("first", vec![2, 256], Encoding::Q4K)],
            0x33,
        );
        let shard2 = write_shard(
            &root.join("shared-non-standard-shard.gguf"),
            2,
            3,
            None,
            None,
            &[("second", vec![3, 32], Encoding::Q8_0)],
            0x44,
        );
        let shards = vec![shard0, shard1, shard2];

        let headers = PackageHeaders::open_shards(&shards, None).unwrap();
        let header_manifest = headers.manifest();
        assert_eq!(header_manifest.target.files.len(), 3);
        assert_eq!(header_manifest.target.tensors.len(), 2);

        let package = Package::open_target_shards(&shards, None).unwrap();
        let manifest = package.manifest();
        assert_eq!(manifest.target.files.len(), 3);
        assert_eq!(manifest.target.files, header_manifest.target.files);
        assert_eq!(manifest.target.tensors, header_manifest.target.tensors);

        let reopened = Package::open_manifest(&manifest).unwrap();
        assert_eq!(reopened.identity(), package.identity());
        assert_eq!(reopened.manifest(), manifest);
        assert_eq!(
            reopened.target().tensor("first").unwrap().read().unwrap(),
            vec![0x33; 288]
        );
        assert_eq!(
            reopened.target().tensor("second").unwrap().read().unwrap(),
            vec![0x44; 102]
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    /// A snapshot's link into a blob store in another directory is stored
    /// where the blob lies, not where the link does.
    #[cfg(unix)]
    #[test]
    fn a_linked_target_is_stored_where_its_file_lies() {
        let root = std::env::temp_dir().join(format!("model-store-{}", std::process::id()));
        let (blobs, snapshot) = (root.join("blobs"), root.join("snapshots/main"));
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(blobs.join("sha256-model"), b"GGUF").unwrap();
        let link = snapshot.join("model.gguf");
        std::os::unix::fs::symlink(blobs.join("sha256-model"), &link).unwrap();
        let stored = super::model_store(&link);
        let expected = blobs.canonicalize().unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(stored.unwrap(), expected);
    }

    #[cfg(unix)]
    #[test]
    fn require_distinct_files_rejects_symlinks_hardlinks_and_virtual_duplicates() {
        let root = temporary_directory("distinct-files");
        let target = root.join("model.gguf");
        let other = root.join("projector.gguf");
        let symlink = root.join("mmproj-link.gguf");
        let hardlink = root.join("mmproj-hard.gguf");
        std::fs::write(&target, b"GGUF").unwrap();
        std::fs::write(&other, b"GGUF").unwrap();
        std::os::unix::fs::symlink(&target, &symlink).unwrap();
        std::fs::hard_link(&target, &hardlink).unwrap();

        assert!(
            super::require_distinct_files(
                [target.as_path()],
                [other.as_path()],
                &super::FileHeaders,
                super::DISTINCT_PROJECTOR,
            )
            .is_ok()
        );
        assert!(
            super::require_distinct_files(
                [target.as_path()],
                [symlink.as_path()],
                &super::FileHeaders,
                super::DISTINCT_PROJECTOR,
            )
            .is_err()
        );
        assert!(
            super::require_distinct_files(
                [target.as_path()],
                [hardlink.as_path()],
                &super::FileHeaders,
                super::DISTINCT_PROJECTOR,
            )
            .is_err()
        );
        // Sibling discovery also skips hardlinks/symlinks pointing to target.
        assert_eq!(super::discover_projector(&target).unwrap(), None);

        // Fallback path identity still rejects duplicate virtual/missing paths.
        let missing = root.join("missing.gguf");
        let missing_dot = root.join(".").join("missing.gguf");
        assert!(
            super::require_distinct_files(
                [missing.as_path()],
                [missing_dot.as_path()],
                &super::FileHeaders,
                super::DISTINCT_DRAFT,
            )
            .is_err()
        );

        std::fs::remove_dir_all(&root).unwrap();
    }
}

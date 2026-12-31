//! Family-neutral model artifact and immutable host-payload ownership.
//!
//! This crate validates containers, exposes literal metadata/tensor inventory,
//! and owns bounded prepared media values before device execution. Model
//! families assign numerical meaning to those facts elsewhere.

pub mod audio;
mod audio_mel;
mod audio_streaming;
pub mod catalog_headers;
mod error;
pub mod gguf;
mod identity;
mod layout;
pub mod media;
mod package;
mod payload;
mod preprocessing;
mod source;
pub mod support;

pub use audio::{AudioProcessor, AudioProcessorConfig, AudioStreamingConfig, AudioWindow, Mel};
pub use audio_streaming::{StreamingMel, StreamingMelOutput};
pub use error::{Error, SplitError};
pub use identity::{ArtifactIdentity, PackageIdentity};
pub use layout::{BoundaryRule, InputLayout, InputSpan, PromptCoordinates};
pub use package::{
    ComponentFile, ComponentManifest, Package, PackageHeaders, PackageManifest,
    Token2WavComponents, Token2WavDirectories, Token2WavManifest, Token2WavPaths, model_store,
};
pub use payload::{TemplatePayload, TemplateSource, TokenizerPayload};
pub use preprocessing::{
    ImageProcessor, ImageProcessorConfig, ImageResize, MAX_IMAGES_PER_REQUEST, Resampling,
};
pub use source::{FileSource, SourceReader};
pub use support::{UnsupportedReason, WeightTypeCount};
pub use token::TokenId;

mod token;

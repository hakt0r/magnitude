use std::fmt;

#[derive(Debug)]
pub enum Error {
    Artifact(magnitude_artifacts::Error),
    Invalid(String),
    Shape {
        tensor: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Artifact(error) => write!(formatter, "audio GGUF: {error}"),
            Self::Invalid(message) => formatter.write_str(message),
            Self::Shape {
                tensor,
                expected,
                found,
            } => write!(
                formatter,
                "tensor {tensor}: expected shape {expected:?}, found {found:?}"
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Artifact(error) => Some(error),
            Self::Invalid(_) | Self::Shape { .. } => None,
        }
    }
}

impl From<magnitude_artifacts::Error> for Error {
    fn from(error: magnitude_artifacts::Error) -> Self {
        Self::Artifact(error)
    }
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

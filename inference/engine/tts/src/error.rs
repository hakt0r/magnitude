use std::fmt;

#[derive(Debug)]
pub enum Error {
    Artifact(String),
    Shape {
        tensor: String,
        expected: String,
        found: String,
    },
    Encoding {
        tensor: String,
        encoding: String,
    },
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Artifact(message) => write!(f, "gguf error: {message}"),
            Self::Shape {
                tensor,
                expected,
                found,
            } => write!(f, "tensor {tensor} has shape {found}, expected {expected}"),
            Self::Encoding { tensor, encoding } => {
                write!(f, "tensor {tensor} has unsupported encoding {encoding}")
            }
            Self::Invalid(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<magnitude_artifacts::Error> for Error {
    fn from(error: magnitude_artifacts::Error) -> Self {
        Self::Artifact(error.to_string())
    }
}

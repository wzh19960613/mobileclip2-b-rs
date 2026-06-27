//! Crate error type.

use std::fmt::{Display, Formatter};

/// Errors returned by MobileCLIP2 model loading, tokenization, and inference.
#[derive(Debug)]
pub enum Error {
    /// A configuration value is invalid (e.g. a layer count that contradicts
    /// the checkpoint, or an unsupported dtype on the current device).
    InvalidConfig(String),
    /// A tensor has an unexpected shape, dtype, or value.
    InvalidTensor(String),
    /// A required weight is missing from the checkpoint, or has the wrong key.
    MissingWeight(String),
    /// The requested compute device is unavailable in this build.
    DeviceUnavailable(String),
    /// The requested capability is declared but not implemented by this build.
    Unsupported(String),
    /// The official TorchScript archive could not be parsed or did not match
    /// the MobileCLIP2-b constant layout.
    TorchScript(String),
    /// An IO error occurred while reading weights or the tokenizer file.
    Io(std::io::Error),
    /// Candle returned an error.
    Candle(candle_core::Error),
    /// The CLIP BPE tokenizer returned an error.
    #[cfg(feature = "text")]
    Tokenizer(String),
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::InvalidTensor(msg) => write!(f, "invalid tensor: {msg}"),
            Self::MissingWeight(msg) => write!(f, "missing weight: {msg}"),
            Self::DeviceUnavailable(msg) => write!(f, "device unavailable: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported operation: {msg}"),
            Self::TorchScript(msg) => write!(f, "torchscript error: {msg}"),
            Self::Io(err) => Display::fmt(err, f),
            Self::Candle(err) => Display::fmt(err, f),
            #[cfg(feature = "text")]
            Self::Tokenizer(msg) => write!(f, "tokenizer error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<candle_core::Error> for Error {
    fn from(value: candle_core::Error) -> Self {
        Self::Candle(value)
    }
}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

#[cfg(any(feature = "pt-loader", feature = "ts-loader"))]
impl From<zip::result::ZipError> for Error {
    fn from(value: zip::result::ZipError) -> Self {
        Self::TorchScript(value.to_string())
    }
}

#[cfg(feature = "text")]
impl From<tokenizers::Error> for Error {
    fn from(value: tokenizers::Error) -> Self {
        Self::Tokenizer(value.to_string())
    }
}

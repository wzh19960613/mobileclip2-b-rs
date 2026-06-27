//! Pure Rust MobileCLIP2-B text and image encoders.
//!
//! Loads MobileCLIP2-B weights directly from Apple's official `mobileclip2_b.pt`,
//! the Ultralytics text-only `mobileclip2_b.ts` TorchScript archive, or
//! compatible `.safetensors` checkpoints. Both text and image paths produce
//! CLIP-aligned `[N, 512]` L2-normalized embeddings with no Python or PyTorch
//! runtime dependency. Default features enable `text`, `image`, and
//! `pt-loader`; enable `ts-loader` explicitly for Ultralytics `.ts` files.
//!
//! ```no_run
//! use mobileclip2_b_rs::{Config, ImageModel, Model, Tokenizer};
//!
//! let text_model = Model::from_file("/path/to/mobileclip2_b.pt")?;
//! let tokenizer = Tokenizer::from_file("/path/to/tokenizer.json", &Config::default())?;
//! let text = text_model.encode_texts(&tokenizer, &["person", "bicycle", "car"])?;
//!
//! let image_model = ImageModel::from_file("/path/to/mobileclip2_b.pt")?;
//! # let images = candle_core::Tensor::zeros((1, 3, 224, 224), candle_core::DType::F32, &candle_core::Device::Cpu)?;
//! let image = image_model.forward(&images)?;
//! // text/image: [N, 512] f32, L2-normalized.
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![deny(missing_docs)]
#![forbid(unsafe_code)]

mod config;
mod device;
mod dtype_request;
mod error;
#[cfg(feature = "image")]
mod image_model;
#[cfg(feature = "text")]
mod model;
#[cfg(any(feature = "text", feature = "image"))]
mod network;
#[cfg(all(feature = "pt-loader", any(feature = "text", feature = "image")))]
mod pytorch;
#[cfg(feature = "text")]
mod tokenizer;
#[cfg(feature = "ts-loader")]
mod torchscript;
#[cfg(any(feature = "text", feature = "image"))]
mod weights;

pub use candle_core::{DType, Device};
pub use config::{Builder as ConfigBuilder, Config, EMBED_DIM};
#[cfg(feature = "text")]
pub use config::{CONTEXT_LENGTH, MLP_DIM, NUM_HEADS, NUM_LAYERS};
#[cfg(feature = "image")]
pub use config::{
    IMAGE_MLP_DIM, IMAGE_NUM_HEADS, IMAGE_NUM_LAYERS, IMAGE_NUM_PATCHES, IMAGE_SIZE, IMAGE_WIDTH,
};
pub use device::{DeviceSpec, auto as auto_device};
pub use dtype_request::{DtypeRequest, TargetArch};
pub use error::Error;
#[cfg(feature = "image")]
pub use image_model::ImageModel;
#[cfg(feature = "text")]
pub use model::Model;
#[cfg(feature = "text")]
pub use tokenizer::{DEFAULT_PROMPT_TEMPLATE, Tokenizer};

/// Crate-wide result type.
pub type Result<T> = std::result::Result<T, Error>;

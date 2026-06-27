//! Internal network implementation for the MobileCLIP2-b text encoder.
//!
//! This module is `pub(crate)`: only the stable [`crate::Model`] API exposes
//! the encoder to users. Construction goes through [`load`], which wires a
//! [`candle_nn::VarBuilder`] to the encoder's CLIP-style key layout.

pub mod blocks;
#[cfg(feature = "image")]
pub mod image_encoder;
#[cfg(feature = "text")]
pub mod text_encoder;

#[cfg(feature = "image")]
pub use image_encoder::ImageEncoder;
#[cfg(feature = "text")]
pub use text_encoder::{TextEncoder, read_vocab_size_from_safetensors};

use candle_nn::VarBuilder;

use crate::Result;

/// Builds a [`TextEncoder`] from a [`VarBuilder`] rooted at the top-level
/// checkpoint keys (so `token_embedding.weight`, `positional_embedding`,
/// `transformer.resblocks.*`, `ln_post.*` and `text_projection` resolve
/// directly).
#[cfg(feature = "text")]
pub fn load(vb: VarBuilder, cfg: &crate::Config, vocab_size: usize) -> Result<TextEncoder> {
    TextEncoder::load(&vb, cfg, vocab_size)
}

/// Builds an [`ImageEncoder`] from a [`VarBuilder`] rooted at image keys.
#[cfg(feature = "image")]
pub fn load_image(vb: VarBuilder) -> Result<ImageEncoder> {
    ImageEncoder::load(&vb)
}

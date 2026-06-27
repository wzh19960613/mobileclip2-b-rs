//! Layer-normalization block wrapping [`candle_nn::LayerNorm`] with a name.

use candle_core::Tensor;
use candle_nn::{LayerNormConfig, Module, VarBuilder};

use crate::Result;

/// Pre-norm layer normalization with learnable weight and bias.
///
/// This is a thin named wrapper around [`candle_nn::LayerNorm`] so the
/// transformer blocks can construct a norm from a [`VarBuilder`] path without
/// repeating the normalized-shape plumbing at every call site.
pub struct LayerNorm {
    inner: candle_nn::LayerNorm,
}

impl LayerNorm {
    /// Builds a layer norm of width `embed_dim` from `vb`.
    #[cfg(feature = "text")]
    pub fn load(vb: VarBuilder, embed_dim: usize) -> Result<Self> {
        Self::load_with_eps(vb, embed_dim, 1e-5)
    }

    /// Builds a layer norm with an explicit epsilon.
    pub fn load_with_eps(vb: VarBuilder, embed_dim: usize, eps: f64) -> Result<Self> {
        let inner = candle_nn::layer_norm(
            embed_dim,
            LayerNormConfig {
                eps,
                ..Default::default()
            },
            vb,
        )?;
        Ok(Self { inner })
    }

    /// Applies layer normalization to `hidden_states` (`[..., embed_dim]`).
    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        Ok(self.inner.forward(hidden_states)?)
    }
}

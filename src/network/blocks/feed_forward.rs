//! Two-layer GELU feed-forward network (`linear → GELU → linear`).

use candle_core::Tensor;
use candle_nn::{Module, VarBuilder};

use crate::Result;

/// Position-wise feed-forward network used by every transformer block.
///
/// Matches the MobileCLIP2-b graph: `linear(embed_dim → mlp_dim) → GELU →
/// linear(mlp_dim → embed_dim)`. The graph uses the default (exact, non-tanh)
/// GELU, which is what [`candle_nn::Activation::Gelu`] provides.
pub struct FeedForward {
    fc1: candle_nn::Linear,
    fc2: candle_nn::Linear,
}

impl FeedForward {
    /// Builds the feed-forward network from `vb` (expects `c_fc` and
    /// `c_proj` sub-paths, mirroring the official CLIP naming).
    pub fn load(vb: VarBuilder, embed_dim: usize, mlp_dim: usize) -> Result<Self> {
        let fc1 = candle_nn::linear(embed_dim, mlp_dim, vb.pp("c_fc"))?;
        let fc2 = candle_nn::linear(mlp_dim, embed_dim, vb.pp("c_proj"))?;
        Ok(Self { fc1, fc2 })
    }

    /// Applies the feed-forward network to `hidden_states` (`[..., embed_dim]`).
    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let hidden_states = self.fc1.forward(hidden_states)?;
        // The TorchScript graph uses `torch.gelu` (exact, erf-based), not the
        // tanh approximation. `gelu_erf` matches it bit-for-bit.
        let hidden_states = hidden_states.gelu_erf()?;
        Ok(self.fc2.forward(&hidden_states)?)
    }
}

//! ViT blocks used by the MobileCLIP2-B image encoder.

use candle_core::Tensor;
use candle_nn::{Module, VarBuilder};

use crate::Result;
use crate::network::blocks::LayerNorm;
use crate::network::blocks::attention::scaled_dot_product_attention;

/// One pre-norm ViT block.
pub struct VitBlock {
    norm1: LayerNorm,
    attn: VitAttention,
    norm2: LayerNorm,
    mlp: VitMlp,
}

impl VitBlock {
    /// Loads a block from `blocks.{index}` semantic keys.
    pub fn load(vb: VarBuilder, width: usize, num_heads: usize, mlp_dim: usize) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::load_with_eps(vb.pp("norm1"), width, 1e-6)?,
            attn: VitAttention::load(vb.pp("attn"), width, num_heads)?,
            norm2: LayerNorm::load_with_eps(vb.pp("norm2"), width, 1e-6)?,
            mlp: VitMlp::load(vb.pp("mlp"), width, mlp_dim)?,
        })
    }

    /// Applies the block to `[batch, tokens, width]` hidden states.
    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let attn_in = self.norm1.forward(hidden_states)?;
        let attn_out = self.attn.forward(&attn_in)?;
        let hidden_states = (hidden_states + attn_out)?;
        let mlp_in = self.norm2.forward(&hidden_states)?;
        let mlp_out = self.mlp.forward(&mlp_in)?;
        Ok((hidden_states + mlp_out)?)
    }
}

struct VitAttention {
    qkv: candle_nn::Linear,
    proj: candle_nn::Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl VitAttention {
    fn load(vb: VarBuilder, width: usize, num_heads: usize) -> Result<Self> {
        if !width.is_multiple_of(num_heads) {
            return Err(crate::Error::InvalidConfig(format!(
                "image width ({width}) must be divisible by num_heads ({num_heads})"
            )));
        }
        let head_dim = width / num_heads;
        Ok(Self {
            qkv: candle_nn::linear(width, 3 * width, vb.pp("qkv"))?,
            proj: candle_nn::linear(width, width, vb.pp("proj"))?,
            num_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt() as f32,
        })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let (batch, tokens, width) = hidden_states.dims3()?;
        let qkv = self.qkv.forward(hidden_states)?;
        let qkv = qkv.chunk(3, candle_core::D::Minus1)?;
        if qkv.len() != 3 {
            return Err(crate::Error::InvalidTensor(
                "image QKV chunk did not produce 3 tensors".to_string(),
            ));
        }
        let split_to_heads = |tensor: &Tensor| -> Result<Tensor> {
            Ok(tensor
                .reshape((batch, tokens, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let query = split_to_heads(&qkv[0])?;
        let key = split_to_heads(&qkv[1])?;
        let value = split_to_heads(&qkv[2])?;
        let attention = scaled_dot_product_attention(&query, &key, &value, None, self.scale)?;
        let attention = attention
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, tokens, width))?;
        Ok(self.proj.forward(&attention)?)
    }
}

struct VitMlp {
    fc1: candle_nn::Linear,
    fc2: candle_nn::Linear,
}

impl VitMlp {
    fn load(vb: VarBuilder, width: usize, mlp_dim: usize) -> Result<Self> {
        Ok(Self {
            fc1: candle_nn::linear(width, mlp_dim, vb.pp("fc1"))?,
            fc2: candle_nn::linear(mlp_dim, width, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let hidden_states = self.fc1.forward(hidden_states)?;
        let hidden_states = hidden_states.gelu_erf()?;
        Ok(self.fc2.forward(&hidden_states)?)
    }
}

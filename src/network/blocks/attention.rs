//! Multi-head self-attention with a fused QKV projection.

use candle_core::{DType, Tensor};
#[cfg(feature = "text")]
use candle_nn::{Module, VarBuilder};

use crate::Result;

/// Standard CLIP-style multi-head self-attention.
///
/// The MobileCLIP2-b graph projects query/key/value with a single fused
/// `in_proj` linear (`[embed_dim, 3 * embed_dim]`), reshapes into
/// `num_heads` heads, runs scaled dot-product attention
/// (`softmax(QK^T / sqrt(head_dim)) · V`), and projects back with `out_proj`.
/// No causal mask is applied here — the encoder caller supplies the mask so
/// this block stays agnostic of sequence length and padding.
#[cfg(feature = "text")]
pub struct MultiHeadAttention {
    in_proj: candle_nn::Linear,
    out_proj: candle_nn::Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

#[cfg(feature = "text")]
impl MultiHeadAttention {
    /// Builds attention from `vb` (expects `in_proj_weight`, `in_proj_bias`,
    /// `out_proj.weight`, `out_proj.bias`).
    pub fn load(vb: VarBuilder, embed_dim: usize, num_heads: usize) -> Result<Self> {
        if !embed_dim.is_multiple_of(num_heads) {
            return Err(crate::Error::InvalidConfig(format!(
                "embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )));
        }
        let head_dim = embed_dim / num_heads;
        // PyTorch MHA fuses QKV into a single [embed_dim, 3*embed_dim] weight.
        let in_proj = candle_nn::linear(embed_dim, 3 * embed_dim, vb.pp("in_proj"))?;
        let out_proj = candle_nn::linear(embed_dim, embed_dim, vb.pp("out_proj"))?;
        let scale = 1.0 / (head_dim as f64).sqrt() as f32;
        Ok(Self {
            in_proj,
            out_proj,
            num_heads,
            head_dim,
            scale,
        })
    }

    /// Runs multi-head attention.
    ///
    /// * `hidden_states`: `[batch, seq, embed_dim]`.
    /// * `attention_mask`: optional additive mask broadcastable to
    ///   `[batch, num_heads, seq, seq]` (e.g. `0` for keep, `-inf` for mask).
    ///
    /// Returns `[batch, seq, embed_dim]`.
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch, seq, embed_dim) = hidden_states.dims3()?;
        if embed_dim != self.in_proj.weight().dims()[1] {
            return Err(crate::Error::InvalidTensor(format!(
                "attention input embed_dim {embed_dim} != weight {}",
                self.in_proj.weight().dims()[1]
            )));
        }

        // Fused QKV projection: [batch, seq, 3 * embed_dim].
        let qkv = self.in_proj.forward(hidden_states)?;
        // Split into Q, K, V each [batch, seq, embed_dim].
        let qkv = qkv.chunk(3, candle_core::D::Minus1)?;
        if qkv.len() != 3 {
            return Err(crate::Error::InvalidTensor(
                "QKV chunk did not produce 3 tensors".to_string(),
            ));
        }
        // -> [batch, num_heads, seq, head_dim]
        let split_to_heads = |tensor: &Tensor| -> Result<Tensor> {
            Ok(tensor
                .reshape((batch, seq, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let query = split_to_heads(&qkv[0])?;
        let key = split_to_heads(&qkv[1])?;
        let value = split_to_heads(&qkv[2])?;

        let attention =
            scaled_dot_product_attention(&query, &key, &value, attention_mask, self.scale)?;

        // [batch, num_heads, seq, head_dim] -> [batch, seq, embed_dim]
        let attention = attention
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq, embed_dim))?;
        Ok(self.out_proj.forward(&attention)?)
    }
}

/// Computes `softmax(scale · Q @ K^T + mask) @ V`.
///
/// Inputs are `[batch, heads, seq, head_dim]` for Q/V and
/// `[batch, heads, kv_seq, head_dim]` for K. The optional `mask` is added to
/// the `[batch, heads, seq, kv_seq]` score tensor before softmax.
pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    mask: Option<&Tensor>,
    scale: f32,
) -> Result<Tensor> {
    let (_batch, _heads, _seq, head_dim) = query.dims4()?;
    let key_dim = key.dim(3)?;
    if key_dim != head_dim {
        return Err(crate::Error::InvalidTensor(format!(
            "attention head_dim mismatch: query {head_dim} vs key {key_dim}"
        )));
    }
    // scores: [batch, heads, seq, kv_seq]
    let mut scores = query.matmul(&key.transpose(2, 3)?)?;
    scores = scores.affine(scale as f64, 0.0)?;
    if let Some(mask) = mask {
        scores = scores.broadcast_add(mask)?;
    }
    let weights = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;
    let weights = weights.to_dtype(DType::F32)?;
    let value_f32 = value.to_dtype(DType::F32)?;
    let context = weights.matmul(&value_f32)?;
    Ok(context.to_dtype(query.dtype())?)
}

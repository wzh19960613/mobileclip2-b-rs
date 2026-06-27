//! MobileCLIP2-b text encoder: embeddings + 12 pre-norm transformer blocks
//! + EOS pooling + text projection + L2 normalization.

use candle_core::{DType, Tensor};
use candle_nn::{Module, VarBuilder};

use crate::Result;
use crate::network::blocks::{FeedForward, LayerNorm, MultiHeadAttention};

/// One pre-norm transformer block.
struct ResBlock {
    ln_1: LayerNorm,
    attn: MultiHeadAttention,
    ln_2: LayerNorm,
    mlp: FeedForward,
}

impl ResBlock {
    fn load(vb: VarBuilder, embed_dim: usize, num_heads: usize, mlp_dim: usize) -> Result<Self> {
        Ok(Self {
            ln_1: LayerNorm::load(vb.pp("ln_1"), embed_dim)?,
            attn: MultiHeadAttention::load(vb.pp("attn"), embed_dim, num_heads)?,
            ln_2: LayerNorm::load(vb.pp("ln_2"), embed_dim)?,
            mlp: FeedForward::load(vb.pp("mlp"), embed_dim, mlp_dim)?,
        })
    }

    fn forward(&self, hidden_states: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let attn_in = self.ln_1.forward(hidden_states)?;
        let attn_out = self.attn.forward(&attn_in, Some(mask))?;
        let hidden_states = (hidden_states + attn_out)?;
        let mlp_in = self.ln_2.forward(&hidden_states)?;
        let mlp_out = self.mlp.forward(&mlp_in)?;
        Ok((hidden_states + mlp_out)?)
    }
}

/// Full MobileCLIP2-b text encoder producing `[batch, embed_dim]` embeddings.
pub struct TextEncoder {
    token_embedding: candle_nn::Embedding,
    positional_embedding: Tensor,
    blocks: Vec<ResBlock>,
    ln_post: LayerNorm,
    text_projection: Tensor,
    num_heads: usize,
    context_length: usize,
}

impl TextEncoder {
    /// Builds the encoder from `vb`, expecting the semantic CLIP-style key
    /// layout produced by the runtime TorchScript loader or by a compatible
    /// SafeTensors conversion.
    ///
    /// `vocab_size` is read up-front from the loaded weights by the caller so
    /// the embedding shape matches the checkpoint exactly.
    pub fn load(vb: &VarBuilder, cfg: &crate::Config, vocab_size: usize) -> Result<Self> {
        let embed_dim = cfg.embed_dim;
        let token_embedding =
            candle_nn::embedding(vocab_size, embed_dim, vb.pp("token_embedding"))?;
        let positional_embedding = vb
            .get((cfg.context_length, embed_dim), "positional_embedding")
            .map_err(|err| {
                crate::Error::MissingWeight(format!(
                    "positional_embedding [{}, {embed_dim}]: {err}",
                    cfg.context_length
                ))
            })?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let blocks_vb = vb.pp("transformer").pp("resblocks");
        for index in 0..cfg.num_layers {
            blocks.push(ResBlock::load(
                blocks_vb.pp(index),
                embed_dim,
                cfg.num_heads,
                cfg.mlp_dim,
            )?);
        }
        let ln_post = LayerNorm::load(vb.pp("ln_post"), embed_dim)?;
        let text_projection = vb
            .get((embed_dim, embed_dim), "text_projection")
            .map_err(|err| {
                crate::Error::MissingWeight(format!(
                    "text_projection [{embed_dim}, {embed_dim}]: {err}"
                ))
            })?;
        Ok(Self {
            token_embedding,
            positional_embedding,
            blocks,
            ln_post,
            text_projection,
            num_heads: cfg.num_heads,
            context_length: cfg.context_length,
        })
    }

    /// Encodes token ids into `[batch, embed_dim]` L2-normalized embeddings.
    ///
    /// `token_ids` is `[batch, seq]` (`seq <= context_length`). The forward
    /// mirrors the TorchScript graph: add positional embeddings, run the 12
    /// pre-norm blocks with a causal mask, take the hidden state at the EOS
    /// position (`argmax` over token ids, matching the official graph), apply
    /// `ln_post`, project with `text_projection`, then L2-normalize.
    pub fn forward(&self, token_ids: &Tensor) -> Result<Tensor> {
        let (batch, seq) = token_ids.dims2()?;
        if seq > self.context_length {
            return Err(crate::Error::InvalidTensor(format!(
                "token sequence length {seq} exceeds context_length {}",
                self.context_length
            )));
        }
        // Embedding lookup requires integer indices; the F32 cast in the
        // TorchScript graph applies to the *output* of the embedding, which is
        // already F32 in our checkpoint, so no cast is needed here.
        let hidden_states = self.token_embedding.forward(token_ids)?;
        let positional = self.positional_embedding.narrow(0, 0, seq)?;
        let mut hidden_states = hidden_states.broadcast_add(&positional)?;

        let mask = causal_mask(batch, seq, self.num_heads, hidden_states.device())?;
        for block in &self.blocks {
            hidden_states = block.forward(&hidden_states, &mask)?;
        }

        let hidden_states = self.ln_post.forward(&hidden_states)?;
        let eos_index = token_ids.argmax(1)?;
        let pooled = gather_eos(&hidden_states, &eos_index)?;
        let projected = pooled.matmul(&self.text_projection)?;
        l2_normalize(&projected)
    }
}

/// Reads the vocabulary size from the SafeTensors metadata (`token_embedding.weight`).
///
/// The encoder cannot peek a tensor shape through [`VarBuilder`] alone, so the
/// model loader inspects the SafeTensors header once and passes the value in.
pub fn read_vocab_size_from_safetensors(weights: &[u8]) -> Result<usize> {
    let safetensors = candle_core::safetensors::SliceSafetensors::new(weights)?;
    let candidates = ["token_embedding.weight", "text.token_embedding.weight"];
    let view = safetensors
        .tensors()
        .into_iter()
        .find(|(name, _)| candidates.contains(&name.as_str()))
        .map(|(_, view)| view)
        .ok_or_else(|| {
            crate::Error::MissingWeight(
                "token_embedding.weight not found in checkpoint".to_string(),
            )
        })?;
    view.shape().first().copied().ok_or_else(|| {
        crate::Error::InvalidTensor("token_embedding.weight has empty shape".to_string())
    })
}

/// Builds the additive causal attention mask `[batch, heads, seq, seq]` with
/// `0.0` on/under the diagonal and a large negative value strictly above it.
///
/// The text encoder is causal — token `i` attends only to tokens `0..=i` —
/// so the mask zeroes out strictly-upper positions after softmax. The
/// TorchScript graph uses literal `-inf`, but `-inf` mixed with `0 * -inf`
/// produces `NaN` during broadcast-multiply, so we use a large finite negative
/// sentinel (`-1e9`) which `softmax` drives to ~0 with negligible error
/// (well below the 1e-4 alignment tolerance) and is numerically safe.
fn causal_mask(
    batch: usize,
    seq: usize,
    num_heads: usize,
    device: &candle_core::Device,
) -> Result<Tensor> {
    // `tril2(seq)` is a lower-triangular matrix of ones: 1 on/under the
    // diagonal (keep), 0 strictly above (mask). `1 - keep` is therefore 1 in
    // the strictly-upper triangle and 0 elsewhere.
    let keep = Tensor::tril2(seq, DType::F32, device)?;
    let above_flag = keep.affine(-1.0, 1.0)?; // 1 strictly above, 0 on/under
    // Multiply the strictly-upper 1s by -1e9 to get -1e9 (masked); the on/under
    // 0s stay 0 (no NaN: 0 * 1e9 == 0).
    let additive = above_flag.affine(-1e9, 0.0)?;
    let mask = additive
        .reshape((1, 1, seq, seq))?
        .broadcast_as((batch, num_heads, seq, seq))?
        .contiguous()?;
    Ok(mask)
}

/// Gathers the hidden state at each row's EOS index: `[batch, seq, dim]` +
/// `[batch]` indices -> `[batch, dim]`. The index comes from `argmax(tokens)`
/// per the official TorchScript graph.
fn gather_eos(hidden_states: &Tensor, eos_index: &Tensor) -> Result<Tensor> {
    let (batch, _seq, dim) = hidden_states.dims3()?;
    let hidden_states = hidden_states.contiguous()?;
    let gather_index = eos_index
        .unsqueeze(1)?
        .unsqueeze(2)?
        .expand((batch, 1, dim))?
        .contiguous()?;
    let gathered = hidden_states.gather(&gather_index, 1)?;
    Ok(gathered.squeeze(1)?)
}

/// L2-normalizes the last dimension of `tensor`, matching the TorchScript
/// graph's `x / norm(x, dim=-1, keepdim=True)`.
fn l2_normalize(tensor: &Tensor) -> Result<Tensor> {
    let norm = tensor.sqr()?.sum_keepdim(candle_core::D::Minus1)?.sqrt()?;
    Ok(tensor.broadcast_div(&norm)?)
}

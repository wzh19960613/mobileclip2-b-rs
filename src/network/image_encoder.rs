//! MobileCLIP2-B image encoder: Timm hybrid ViT + projection + L2 norm.

use candle_core::{DType, Tensor};
use candle_nn::{Module, VarBuilder};

use crate::Result;
use crate::config::{
    IMAGE_MLP_DIM, IMAGE_NUM_HEADS, IMAGE_NUM_LAYERS, IMAGE_NUM_PATCHES, IMAGE_SIZE, IMAGE_WIDTH,
};
use crate::network::blocks::{ConvStem, LayerNorm, VitBlock};

/// Full MobileCLIP2-B image encoder producing `[batch, 512]` embeddings.
pub struct ImageEncoder {
    stem: ConvStem,
    cls_token: Tensor,
    pos_embed: Tensor,
    blocks: Vec<VitBlock>,
    norm: LayerNorm,
    head: candle_nn::Linear,
}

impl ImageEncoder {
    /// Builds the image encoder from OpenCLIP/Timm semantic weight keys.
    pub fn load(vb: &VarBuilder) -> Result<Self> {
        let stem = ConvStem::load(vb.pp("patch_embed").pp("backbone"))?;
        let cls_token = vb.get((1, 1, IMAGE_WIDTH), "cls_token")?;
        let pos_embed = vb.get((1, IMAGE_NUM_PATCHES, IMAGE_WIDTH), "pos_embed")?;
        let mut blocks = Vec::with_capacity(IMAGE_NUM_LAYERS);
        let blocks_vb = vb.pp("blocks");
        for index in 0..IMAGE_NUM_LAYERS {
            blocks.push(VitBlock::load(
                blocks_vb.pp(index),
                IMAGE_WIDTH,
                IMAGE_NUM_HEADS,
                IMAGE_MLP_DIM,
            )?);
        }
        let norm = LayerNorm::load_with_eps(vb.pp("norm"), IMAGE_WIDTH, 1e-6)?;
        let head = candle_nn::linear(IMAGE_WIDTH, crate::EMBED_DIM, vb.pp("head"))?;
        Ok(Self {
            stem,
            cls_token,
            pos_embed,
            blocks,
            norm,
            head,
        })
    }

    /// Encodes preprocessed images into L2-normalized `[batch, 512]` embeddings.
    ///
    /// `images` must be `[batch, 3, 224, 224]` in NCHW layout after OpenCLIP
    /// preprocessing: resize/crop to 224, convert to tensor, and normalize with
    /// CLIP mean/std.
    pub fn forward(&self, images: &Tensor) -> Result<Tensor> {
        let (batch, channels, height, width) = images.dims4()?;
        if channels != 3 || height != IMAGE_SIZE || width != IMAGE_SIZE {
            return Err(crate::Error::InvalidTensor(format!(
                "image input must be [batch, 3, {IMAGE_SIZE}, {IMAGE_SIZE}], got {:?}",
                images.dims()
            )));
        }

        let hidden_states = self.stem.forward(images)?;
        let hidden_states = hidden_states.flatten_from(2)?.transpose(1, 2)?;
        let hidden_states = hidden_states.broadcast_add(&self.pos_embed)?;
        let cls_token = self.cls_token.expand((batch, 1, IMAGE_WIDTH))?;
        let mut hidden_states = Tensor::cat(&[&cls_token, &hidden_states], 1)?;
        for block in &self.blocks {
            hidden_states = block.forward(&hidden_states)?;
        }

        let hidden_states = self.norm.forward(&hidden_states)?;
        let pooled = hidden_states.narrow(1, 0, 1)?.squeeze(1)?;
        let projected = self.head.forward(&pooled)?;
        l2_normalize(&projected)
    }
}

fn l2_normalize(tensor: &Tensor) -> Result<Tensor> {
    let tensor = tensor.to_dtype(DType::F32)?;
    let norm = tensor.sqr()?.sum_keepdim(candle_core::D::Minus1)?.sqrt()?;
    Ok(tensor.broadcast_div(&norm)?)
}

//! Loader for Apple's official PyTorch `mobileclip2_b.pt` checkpoint.

mod archive;
mod mapping;
mod pickle;

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[cfg(feature = "image")]
use candle_core::Device;
use candle_core::{DType, Tensor};
use zip::ZipArchive;

use crate::{Error, Result};
use archive::{load_tensor, read_records};
#[cfg(feature = "image")]
use mapping::image_target_key;
#[cfg(feature = "text")]
use mapping::{text_source_key, text_target_keys};

pub(crate) struct LoadedWeights {
    pub(crate) tensors: HashMap<String, Tensor>,
    pub(crate) weight_dtype: DType,
    #[cfg(feature = "text")]
    pub(crate) vocab_size: usize,
}

#[cfg(feature = "text")]
pub(crate) fn load_text(path: &Path) -> Result<LoadedWeights> {
    let mut archive = ZipArchive::new(File::open(path)?)?;
    let (prefix, records) = read_records(&mut archive)?;
    let mut tensors = HashMap::new();

    for target_key in text_target_keys() {
        let source_key = text_source_key(&target_key)?;
        let mut tensor = load_tensor(&mut archive, &prefix, &records, &source_key)?;
        if target_key == "positional_embedding" {
            tensor = tensor.reshape((crate::config::CONTEXT_LENGTH, crate::config::EMBED_DIM))?;
        }
        tensors.insert(target_key, tensor);
    }

    let token_embedding = tensors
        .get("token_embedding.weight")
        .ok_or_else(|| Error::MissingWeight("token_embedding.weight not found".to_string()))?;
    let weight_dtype = token_embedding.dtype();
    let vocab_size = token_embedding.dim(0)?;
    Ok(LoadedWeights {
        tensors,
        weight_dtype,
        vocab_size,
    })
}

#[cfg(feature = "image")]
pub(crate) fn load_image(path: &Path) -> Result<LoadedWeights> {
    let mut archive = ZipArchive::new(File::open(path)?)?;
    let (prefix, records) = read_records(&mut archive)?;
    let mut tensors = HashMap::new();

    let image_keys = records
        .keys()
        .filter(|key| key.starts_with("image_encoder.model."))
        .cloned()
        .collect::<Vec<_>>();
    for source_key in image_keys {
        let Some(target_key) = image_target_key(&source_key) else {
            continue;
        };
        let mut tensor = load_tensor(&mut archive, &prefix, &records, &source_key)?;
        if target_key == "pos_embed" {
            tensor = tensor.squeeze(0)?;
        }
        if target_key == "head.weight" {
            tensor = tensor.transpose(0, 1)?.contiguous()?;
            let bias = Tensor::zeros((tensor.dim(0)?,), tensor.dtype(), &Device::Cpu)?;
            tensors.insert("head.bias".to_string(), bias);
        }
        tensors.insert(target_key, tensor);
    }

    let cls_token = tensors
        .get("cls_token")
        .ok_or_else(|| Error::MissingWeight("image cls_token not found".to_string()))?;
    let weight_dtype = cls_token.dtype();
    Ok(LoadedWeights {
        tensors,
        weight_dtype,
        #[cfg(feature = "text")]
        vocab_size: 0,
    })
}

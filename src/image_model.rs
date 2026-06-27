//! Public [`ImageModel`] entry point for MobileCLIP2-B image embeddings.

use std::path::Path;

use candle_core::{DType, Tensor};
use candle_nn::VarBuilder;

use crate::Result;
use crate::config::Config;
use crate::network::{ImageEncoder, load_image};
use crate::weights::{first_tensor_dtype, is_pytorch_path};

/// MobileCLIP2-B image encoder model.
///
/// `ImageModel` loads the official Apple `.pt` checkpoint when the `pt-loader`
/// feature is enabled, or compatible image/full SafeTensors files. It encodes
/// already-preprocessed image tensors into `[N, 512]` L2-normalized embeddings.
/// Inputs to [`Self::forward`] must be NCHW `[batch, 3, 224, 224]` tensors
/// normalized with the OpenCLIP CLIP image mean/std.
pub struct ImageModel {
    encoder: ImageEncoder,
    device: candle_core::Device,
    dtype: DType,
}

impl ImageModel {
    /// Loads an image model from SafeTensors bytes using `config`.
    ///
    /// The checkpoint may be image-only with root image keys or full with an
    /// `image.` key prefix.
    pub fn from_safetensors(weights: Vec<u8>, config: Config) -> Result<Self> {
        config.validate()?;
        let weight_dtype = first_tensor_dtype(&weights)?;
        let dtype = config.resolve_dtype(weight_dtype);
        let vb = VarBuilder::from_buffered_safetensors(weights, dtype, &config.device)?;
        let vb = image_var_builder(vb)?;
        let encoder = load_image(vb)?;
        Ok(Self {
            encoder,
            device: config.device,
            dtype,
        })
    }

    /// Loads an image model from a `.safetensors` file.
    pub fn from_safetensors_file(path: impl AsRef<Path>, config: Config) -> Result<Self> {
        Self::from_safetensors(std::fs::read(path.as_ref())?, config)
    }

    /// Loads an image model with zero configuration.
    ///
    /// Supports Apple's official `mobileclip2_b.pt`, image-only SafeTensors,
    /// and full image+text SafeTensors.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with(path, Config::default())
    }

    /// Loads an image model using explicit config overrides.
    pub fn from_file_with(path: impl AsRef<Path>, config: Config) -> Result<Self> {
        let path = path.as_ref();
        if is_pytorch_path(path) {
            return Self::from_pytorch_path(path, config);
        }
        Self::from_safetensors_file(path, config)
    }

    /// Resolved compute device for this model.
    pub fn device(&self) -> &candle_core::Device {
        &self.device
    }

    /// Resolved compute dtype for this model.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Encodes preprocessed image tensors into L2-normalized embeddings.
    ///
    /// `images` is `[batch, 3, 224, 224]` in NCHW layout. Returns
    /// `[batch, 512]` F32 embeddings on the model device.
    pub fn forward(&self, images: &Tensor) -> Result<Tensor> {
        let images = images.to_device(&self.device)?;
        self.encoder.forward(&images)
    }

    #[cfg(feature = "pt-loader")]
    fn from_pytorch_path(path: &Path, config: Config) -> Result<Self> {
        config.validate()?;
        let loaded = crate::pytorch::load_image(path)?;
        let dtype = config.resolve_dtype(loaded.weight_dtype);
        let vb = VarBuilder::from_tensors(loaded.tensors, dtype, &config.device);
        let encoder = load_image(vb)?;
        Ok(Self {
            encoder,
            device: config.device,
            dtype,
        })
    }

    #[cfg(not(feature = "pt-loader"))]
    fn from_pytorch_path(_path: &Path, _config: Config) -> Result<Self> {
        Err(crate::Error::Unsupported(
            "loading Apple .pt files requires the `pt-loader` feature".to_string(),
        ))
    }
}

fn image_var_builder(vb: VarBuilder) -> Result<VarBuilder> {
    if vb.contains_tensor("cls_token") {
        Ok(vb)
    } else if vb.contains_tensor("image.cls_token") {
        Ok(vb.pp("image"))
    } else {
        Err(crate::Error::MissingWeight(
            "cls_token or image.cls_token not found".to_string(),
        ))
    }
}

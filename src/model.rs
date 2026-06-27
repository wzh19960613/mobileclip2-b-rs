//! Public [`Model`] entry point: load, tokenize, and encode text.

use std::path::Path;

use candle_core::{DType, Tensor};
use candle_nn::VarBuilder;

use crate::Result;
use crate::config::Config;
use crate::network::{TextEncoder, load, read_vocab_size_from_safetensors};
use crate::tokenizer::Tokenizer;
use crate::weights::{first_tensor_dtype, is_pytorch_path, is_torchscript_path};

/// MobileCLIP2-b text encoder model.
///
/// A [`Model`] owns the loaded [`TextEncoder`] plus the resolved device and
/// dtype so callers can encode text in a single call via [`Self::encode_texts`].
/// Construct one with [`Self::from_file`] (zero-config) from Apple's official
/// `mobileclip2_b.pt` when the `pt-loader` feature is enabled, the Ultralytics
/// `mobileclip2_b.ts` TorchScript archive when `ts-loader` is enabled, or a
/// `.safetensors` checkpoint. [`Self::from_safetensors`] remains available for
/// explicit in-memory SafeTensors bytes.
pub struct Model {
    encoder: TextEncoder,
    device: candle_core::Device,
    dtype: DType,
    context_length: usize,
}

impl Model {
    /// Loads a model from SafeTensors bytes using `config`.
    ///
    /// The dtype is resolved via [`Config::resolve_dtype`] from the checkpoint's
    /// native dtype and the device, honoring §dtype/device auto rules.
    pub fn from_safetensors(weights: Vec<u8>, config: Config) -> Result<Self> {
        config.validate()?;
        let weight_dtype = first_tensor_dtype(&weights)?;
        let dtype = config.resolve_dtype(weight_dtype);
        let vocab_size = read_vocab_size_from_safetensors(&weights)?;
        let vb = VarBuilder::from_buffered_safetensors(weights, dtype, &config.device)?;
        let vb = text_var_builder(vb)?;
        let encoder = load(vb, &config, vocab_size)?;
        Ok(Self {
            encoder,
            device: config.device,
            dtype,
            context_length: config.context_length,
        })
    }

    /// Loads a model from a `.safetensors` file.
    pub fn from_safetensors_file(
        path: impl AsRef<std::path::Path>,
        config: Config,
    ) -> Result<Self> {
        Self::from_safetensors(std::fs::read(path.as_ref())?, config)
    }

    /// Loads a model with zero configuration from an Apple `.pt` checkpoint,
    /// Ultralytics `.ts` archive, or SafeTensors file.
    ///
    /// Device and dtype are auto-resolved, and the canonical MobileCLIP2-b
    /// architecture is used. Use [`Self::from_file_with`] to override any field
    /// via a [`Config`] (e.g. force Metal, or pin F16).
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::from_file_with(path, Config::default())
    }

    /// Loads a model from an Apple `.pt` checkpoint, Ultralytics `.ts` archive,
    /// or SafeTensors file.
    ///
    /// The loader honors `config` overrides for device, dtype, and architecture
    /// fields, while reading vocab size straight from the loaded weights.
    pub fn from_file_with(path: impl AsRef<std::path::Path>, config: Config) -> Result<Self> {
        let path = path.as_ref();
        if is_torchscript_path(path) {
            return Self::from_torchscript_path(path, config);
        }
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

    /// Fixed context length (tokens per sequence) this model expects.
    pub fn context_length(&self) -> usize {
        self.context_length
    }

    /// Runs the raw encoder on already-tokenized ids.
    ///
    /// `token_ids` is `[batch, seq]` U32/U64. Returns `[batch, embed_dim]`
    /// L2-normalized embeddings (no prompt template, no tokenization).
    pub fn forward(&self, token_ids: &Tensor) -> Result<Tensor> {
        self.encoder.forward(token_ids)
    }

    /// Tokenizes and encodes a batch of class names, matching the official
    /// Ultralytics `get_text_pe` behavior exactly.
    ///
    /// Names are tokenized **as-is** (no prompt template), because the official
    /// `MobileCLIPTS.get_text_pe(names)` calls `model.tokenize(names)` on the
    /// raw class names. Returns `[N, embed_dim]` L2-normalized embeddings on
    /// the model's device. For a custom prompt template, use
    /// [`Self::encode_texts_with_template`].
    pub fn encode_texts(&self, tokenizer: &Tokenizer, texts: &[&str]) -> Result<Tensor> {
        let token_ids = tokenizer.encode_batch(texts)?;
        let token_ids = token_ids.to_device(&self.device)?;
        self.encoder.forward(&token_ids)
    }

    /// Tokenizes and encodes a batch of strings after wrapping each in
    /// `template` (substituting the first `{}` with the string).
    ///
    /// Use this when you want a prompt template such as
    /// [`DEFAULT_PROMPT_TEMPLATE`] (`"a photo of a {}, a type of object"`).
    /// For official-compatible class embeddings, prefer [`Self::encode_texts`].
    pub fn encode_texts_with_template(
        &self,
        tokenizer: &Tokenizer,
        texts: &[&str],
        template: &str,
    ) -> Result<Tensor> {
        let token_ids = tokenizer.encode_prompted(texts, template)?;
        let token_ids = token_ids.to_device(&self.device)?;
        self.encoder.forward(&token_ids)
    }

    #[cfg(feature = "ts-loader")]
    fn from_torchscript_path(path: &Path, config: Config) -> Result<Self> {
        config.validate()?;
        let loaded = crate::torchscript::load_mobileclip2_b(path)?;
        let dtype = config.resolve_dtype(loaded.weight_dtype);
        let vb = VarBuilder::from_tensors(loaded.tensors, dtype, &config.device);
        let encoder = load(vb, &config, loaded.vocab_size)?;
        Ok(Self {
            encoder,
            device: config.device,
            dtype,
            context_length: config.context_length,
        })
    }

    #[cfg(not(feature = "ts-loader"))]
    fn from_torchscript_path(_path: &Path, _config: Config) -> Result<Self> {
        Err(crate::Error::Unsupported(
            "loading Ultralytics .ts files requires the `ts-loader` feature".to_string(),
        ))
    }

    #[cfg(feature = "pt-loader")]
    fn from_pytorch_path(path: &Path, config: Config) -> Result<Self> {
        config.validate()?;
        let loaded = crate::pytorch::load_text(path)?;
        let dtype = config.resolve_dtype(loaded.weight_dtype);
        let vb = VarBuilder::from_tensors(loaded.tensors, dtype, &config.device);
        let encoder = load(vb, &config, loaded.vocab_size)?;
        Ok(Self {
            encoder,
            device: config.device,
            dtype,
            context_length: config.context_length,
        })
    }

    #[cfg(not(feature = "pt-loader"))]
    fn from_pytorch_path(_path: &Path, _config: Config) -> Result<Self> {
        Err(crate::Error::Unsupported(
            "loading Apple .pt files requires the `pt-loader` feature".to_string(),
        ))
    }
}

fn text_var_builder(vb: VarBuilder) -> Result<VarBuilder> {
    if vb.contains_tensor("token_embedding.weight") {
        Ok(vb)
    } else if vb.contains_tensor("text.token_embedding.weight") {
        Ok(vb.pp("text"))
    } else {
        Err(crate::Error::MissingWeight(
            "token_embedding.weight or text.token_embedding.weight not found".to_string(),
        ))
    }
}

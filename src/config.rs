//! Model configuration and builder.

use candle_core::Device;

use crate::device::{DeviceSpec, auto};
use crate::dtype_request::{DtypeRequest, TargetArch};

/// MobileCLIP2-b context length (token ids per sequence, including BOS/EOS).
pub const CONTEXT_LENGTH: usize = 77;
/// MobileCLIP2-b embedding dimensionality (the `[N, 512]` output width).
pub const EMBED_DIM: usize = 512;
/// Number of transformer layers (12 GELUs in the TorchScript graph).
pub const NUM_LAYERS: usize = 12;
/// Number of attention heads per layer (`embed_dim / head_dim = 512 / 64`).
pub const NUM_HEADS: usize = 8;
/// Hidden width of the feed-forward network (`2048`).
pub const MLP_DIM: usize = 2048;
/// MobileCLIP2-B image input size after preprocessing (`224 × 224`).
#[cfg(feature = "image")]
pub const IMAGE_SIZE: usize = 224;
/// MobileCLIP2-B image transformer width.
#[cfg(feature = "image")]
pub const IMAGE_WIDTH: usize = 768;
/// Number of image patch tokens (`14 × 14`) before the class token is prepended.
#[cfg(feature = "image")]
pub const IMAGE_NUM_PATCHES: usize = 196;
/// Number of MobileCLIP2-B image transformer layers.
#[cfg(feature = "image")]
pub const IMAGE_NUM_LAYERS: usize = 12;
/// Number of image attention heads per layer.
#[cfg(feature = "image")]
pub const IMAGE_NUM_HEADS: usize = 12;
/// Hidden width of the image MLP blocks.
#[cfg(feature = "image")]
pub const IMAGE_MLP_DIM: usize = 3072;

/// Full configuration for loading and running the MobileCLIP2-b text encoder.
///
/// All fields have sensible defaults derived from the MobileCLIP2-b
/// architecture, so a plain [`Config::default`] loads the canonical model on
/// the auto-selected device. Override fields via [`Config::builder`].
#[derive(Debug, Clone)]
pub struct Config {
    /// Compute device resolved from [`device`](Config::device_spec).
    pub device: Device,
    /// Serializable device tag (kept alongside the resolved [`Device`] so the
    /// builder API stays `DeviceSpec`-based and wasm/JSON-friendly).
    pub device_spec: DeviceSpec,
    /// Requested compute dtype (defaults to [`DtypeRequest::Auto`]).
    pub dtype_request: DtypeRequest,
    /// Token-id sequence length the encoder consumes.
    pub context_length: usize,
    /// Text embedding width (output's last dimension).
    pub embed_dim: usize,
    /// Number of transformer blocks.
    pub num_layers: usize,
    /// Number of attention heads per block.
    pub num_heads: usize,
    /// Feed-forward hidden width.
    pub mlp_dim: usize,
}

impl Default for Config {
    fn default() -> Self {
        let device_spec = DeviceSpec::Cpu;
        Self {
            device: auto(),
            device_spec,
            dtype_request: DtypeRequest::Auto,
            context_length: CONTEXT_LENGTH,
            embed_dim: EMBED_DIM,
            num_layers: NUM_LAYERS,
            num_heads: NUM_HEADS,
            mlp_dim: MLP_DIM,
        }
    }
}

impl Config {
    /// Returns a fluent [`Builder`] for constructing a [`Config`] field by field.
    pub fn builder() -> Builder {
        Builder::default()
    }

    /// Validates the configuration against the MobileCLIP2-b architecture
    /// invariants; returns an error describing the first broken invariant.
    pub fn validate(&self) -> crate::Result<()> {
        if self.context_length == 0 {
            return Err(crate::Error::InvalidConfig(
                "context_length must be > 0".to_string(),
            ));
        }
        if self.embed_dim == 0 {
            return Err(crate::Error::InvalidConfig(
                "embed_dim must be > 0".to_string(),
            ));
        }
        if self.num_heads == 0 || !self.embed_dim.is_multiple_of(self.num_heads) {
            return Err(crate::Error::InvalidConfig(format!(
                "embed_dim ({}) must be divisible by num_heads ({})",
                self.embed_dim, self.num_heads
            )));
        }
        if self.num_layers == 0 {
            return Err(crate::Error::InvalidConfig(
                "num_layers must be > 0".to_string(),
            ));
        }
        if self.mlp_dim == 0 {
            return Err(crate::Error::InvalidConfig(
                "mlp_dim must be > 0".to_string(),
            ));
        }
        Ok(())
    }

    /// Resolves the final compute dtype against this config's device, a given
    /// checkpoint dtype, and the compiled target architecture.
    pub fn resolve_dtype(&self, weight_dtype: candle_core::DType) -> candle_core::DType {
        self.dtype_request
            .resolve(&self.device, weight_dtype, TargetArch::current())
    }
}

/// Fluent builder for [`Config`].
#[derive(Debug, Clone, Default)]
pub struct Builder {
    device_spec: Option<DeviceSpec>,
    dtype_request: Option<DtypeRequest>,
    context_length: Option<usize>,
    embed_dim: Option<usize>,
    num_layers: Option<usize>,
    num_heads: Option<usize>,
    mlp_dim: Option<usize>,
}

impl Builder {
    /// Sets the device via a serializable spec; the concrete [`Device`] is
    /// resolved from it during [`build`](Self::build). Defaults to CPU.
    pub fn with_device_spec(mut self, spec: DeviceSpec) -> Self {
        self.device_spec = Some(spec);
        self
    }

    /// Sets the requested compute dtype. Defaults to [`DtypeRequest::Auto`].
    pub fn with_dtype(mut self, request: impl Into<DtypeRequest>) -> Self {
        self.dtype_request = Some(request.into());
        self
    }

    /// Overrides the token sequence length.
    pub fn with_context_length(mut self, context_length: usize) -> Self {
        self.context_length = Some(context_length);
        self
    }

    /// Overrides the embedding dimension.
    pub fn with_embed_dim(mut self, embed_dim: usize) -> Self {
        self.embed_dim = Some(embed_dim);
        self
    }

    /// Overrides the number of transformer layers.
    pub fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = Some(num_layers);
        self
    }

    /// Overrides the number of attention heads.
    pub fn with_num_heads(mut self, num_heads: usize) -> Self {
        self.num_heads = Some(num_heads);
        self
    }

    /// Overrides the feed-forward hidden width.
    pub fn with_mlp_dim(mut self, mlp_dim: usize) -> Self {
        self.mlp_dim = Some(mlp_dim);
        self
    }

    /// Builds the [`Config`], resolving the concrete device from the spec.
    pub fn build(self) -> Config {
        let mut config = Config::default();
        if let Some(spec) = self.device_spec {
            config.device_spec = spec;
            config.device = spec.to_device();
        }
        if let Some(dtype_request) = self.dtype_request {
            config.dtype_request = dtype_request;
        }
        if let Some(context_length) = self.context_length {
            config.context_length = context_length;
        }
        if let Some(embed_dim) = self.embed_dim {
            config.embed_dim = embed_dim;
        }
        if let Some(num_layers) = self.num_layers {
            config.num_layers = num_layers;
        }
        if let Some(num_heads) = self.num_heads {
            config.num_heads = num_heads;
        }
        if let Some(mlp_dim) = self.mlp_dim {
            config.mlp_dim = mlp_dim;
        }
        config
    }
}

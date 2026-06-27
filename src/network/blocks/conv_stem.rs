//! MobileCLIP2-B image convolutional stem.

use candle_core::Tensor;
use candle_nn::{Conv2dConfig, Module, ModuleT, VarBuilder};

use crate::Result;

/// Three-layer convolutional stem used before the image ViT blocks.
pub struct ConvStem {
    conv0: ConvBnGelu,
    conv1: ConvBnGelu,
    conv2: candle_nn::Conv2d,
}

impl ConvStem {
    /// Loads the fixed MobileCLIP2-B stem from Timm/OpenCLIP semantic keys.
    pub fn load(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            conv0: ConvBnGelu::load(vb.pp("0"), 3, 192, 4, 4)?,
            conv1: ConvBnGelu::load(vb.pp("1"), 192, 192, 2, 2)?,
            conv2: candle_nn::conv2d(
                192,
                768,
                2,
                Conv2dConfig {
                    stride: 2,
                    ..Default::default()
                },
                vb.pp("2").pp("conv"),
            )?,
        })
    }

    /// Applies the stem to a normalized `[batch, 3, 224, 224]` image tensor.
    pub fn forward(&self, images: &Tensor) -> Result<Tensor> {
        let hidden_states = self.conv0.forward(images)?;
        let hidden_states = self.conv1.forward(&hidden_states)?;
        Ok(self.conv2.forward(&hidden_states)?)
    }
}

struct ConvBnGelu {
    conv: candle_nn::Conv2d,
    bn: candle_nn::BatchNorm,
}

impl ConvBnGelu {
    fn load(
        vb: VarBuilder,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
    ) -> Result<Self> {
        let conv = candle_nn::conv2d_no_bias(
            in_channels,
            out_channels,
            kernel_size,
            Conv2dConfig {
                stride,
                ..Default::default()
            },
            vb.pp("conv"),
        )?;
        let bn = candle_nn::batch_norm(
            out_channels,
            candle_nn::BatchNormConfig::default(),
            vb.pp("bn"),
        )?;
        Ok(Self { conv, bn })
    }

    fn forward(&self, images: &Tensor) -> Result<Tensor> {
        let hidden_states = self.conv.forward(images)?;
        let hidden_states = self.bn.forward_t(&hidden_states, false)?;
        Ok(hidden_states.gelu_erf()?)
    }
}

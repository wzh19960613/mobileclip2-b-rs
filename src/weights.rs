//! Shared weight-file helpers.

use std::path::Path;

use candle_core::DType;

use crate::Result;

pub(crate) fn first_tensor_dtype(weights: &[u8]) -> Result<DType> {
    use candle_core::safetensors::Load;
    let safetensors = candle_core::safetensors::SliceSafetensors::new(weights)?;
    let dtype = safetensors
        .tensors()
        .into_iter()
        .next()
        .map(|(_, view)| view.load(&candle_core::Device::Cpu).map(|t| t.dtype()))
        .ok_or_else(|| {
            crate::Error::InvalidConfig(
                "cannot infer dtype: SafeTensors checkpoint has no tensors".to_string(),
            )
        })??;
    Ok(dtype)
}

#[cfg(feature = "text")]
pub(crate) fn is_torchscript_path(path: &Path) -> bool {
    has_extension(path, "ts")
}

pub(crate) fn is_pytorch_path(path: &Path) -> bool {
    has_extension(path, "pt") || has_extension(path, "pth")
}

fn has_extension(path: &Path, expected: &str) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case(expected))
}

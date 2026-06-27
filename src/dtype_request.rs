//! Requested compute dtype: auto-inferred from device + weights, or fixed.

use candle_core::{DType, Device};

/// User request for the runtime compute dtype of the MobileCLIP2 model.
///
/// The dtype passed to a model loader is **not** the dtype stored in the
/// weights file — it is the precision weights are cast to at load time. The
/// default [`DtypeRequest::Auto`] resolves the dtype from the combination of
/// (device, weight dtype, target architecture) as documented in `AGENTS.md`
/// §dtype/device, so callers do not need to specify it manually.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DtypeRequest {
    /// Infer the compute dtype from the device, the checkpoint's native dtype,
    /// and the target architecture (see [`Self::resolve`]).
    #[default]
    Auto,
    /// Force weights to be cast to a specific precision at load time, e.g. to
    /// run an F16 checkpoint in F32 or vice versa.
    Fixed(DType),
}

impl From<DType> for DtypeRequest {
    fn from(dtype: DType) -> Self {
        Self::Fixed(dtype)
    }
}

impl DtypeRequest {
    /// Convenience constructor for a fixed request.
    pub const fn fixed(dtype: DType) -> Self {
        Self::Fixed(dtype)
    }

    /// Resolves the compute dtype against a concrete device, the checkpoint's
    /// native dtype, and the compiled target architecture.
    ///
    /// The rules (from `AGENTS.md` §dtype/device) are:
    ///
    /// * **GPU (CUDA / Metal)**: prefer the checkpoint's native dtype. F16 is
    ///   typically faster and lighter on GPU and numerically safe, so an F16
    ///   checkpoint stays F16; an F32 checkpoint stays F32.
    /// * **CPU**: prefer F32. CPU F16 matmuls usually run through an emulation
    ///   path that is slower than F32, so an F16 checkpoint is cast up to F32.
    /// * **wasm32**: always F32 (SIMD F16 support is limited).
    ///
    /// `Fixed(d)` returns `d` unchanged and ignores all other inputs.
    pub fn resolve(&self, device: &Device, weight_dtype: DType, target_arch: TargetArch) -> DType {
        match self {
            Self::Fixed(dtype) => *dtype,
            Self::Auto => resolve_auto(device, weight_dtype, target_arch),
        }
    }

    /// Returns a concrete dtype without a checkpoint, defaulting `Auto` to
    /// `F32`. Useful for tests that build a config without loading weights.
    pub fn resolve_or_f32(&self) -> DType {
        match self {
            Self::Fixed(dtype) => *dtype,
            Self::Auto => DType::F32,
        }
    }
}

/// Compiled target architecture, used by dtype auto-resolution.
///
/// This is an explicit enum (rather than reading `cfg!` inside the resolver)
/// so the resolution rules are unit-testable without recompiling per target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetArch {
    /// A standard native target (x86_64 / aarch64, including Apple Silicon).
    Native,
    /// The `wasm32` target — always resolves to F32 regardless of device.
    Wasm32,
}

impl TargetArch {
    /// Returns the target architecture the crate was compiled for.
    pub fn current() -> Self {
        if cfg!(target_arch = "wasm32") {
            Self::Wasm32
        } else {
            Self::Native
        }
    }
}

/// Implements the [`DtypeRequest::Auto`] resolution rules.
fn resolve_auto(device: &Device, weight_dtype: DType, target_arch: TargetArch) -> DType {
    // wasm32 forces F32: SIMD F16 support is limited in the browser.
    if matches!(target_arch, TargetArch::Wasm32) {
        return DType::F32;
    }
    match device {
        // CPU prefers F32: F16 matmuls usually emulate and run slower.
        Device::Cpu => DType::F32,
        // GPU (CUDA / Metal) prefers the checkpoint's native dtype.
        Device::Cuda(_) | Device::Metal(_) => weight_dtype,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_dtype_is_returned_unchanged() {
        let req = DtypeRequest::fixed(DType::F16);
        assert_eq!(
            req.resolve(&Device::Cpu, DType::F32, TargetArch::Native),
            DType::F16
        );
    }

    #[test]
    fn auto_on_cpu_picks_f32_even_for_f16_weights() {
        let req = DtypeRequest::Auto;
        assert_eq!(
            req.resolve(&Device::Cpu, DType::F16, TargetArch::Native),
            DType::F32
        );
    }

    #[test]
    fn auto_on_wasm32_forces_f32() {
        let req = DtypeRequest::Auto;
        assert_eq!(
            req.resolve(&Device::Cpu, DType::F16, TargetArch::Wasm32),
            DType::F32
        );
    }
}

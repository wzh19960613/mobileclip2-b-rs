//! Device selection for the MobileCLIP2 text encoder.

pub use candle_core::Device;

/// Serializable device descriptor that resolves to a candle [`Device`] by index.
///
/// Unlike [`Device`] itself (which holds live backend handles and therefore
/// cannot cross the wasm/JSON boundary), this is a plain tag describing
/// *which* backend to use. [`DeviceSpec::to_device`] builds the actual candle
/// device, gracefully falling back to the CPU when the requested backend is
/// unavailable in the current build (e.g. CUDA/Metal on a CPU-only or wasm32
/// target).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSpec {
    /// Host CPU.
    Cpu,
    /// CUDA device at the given ordinal index.
    Cuda(usize),
    /// Metal device at the given index.
    Metal(usize),
}

impl DeviceSpec {
    /// Builds the candle [`Device`] for this spec, falling back to the CPU
    /// when the requested backend is unavailable in the current build.
    ///
    /// CUDA/Metal are only attempted when the matching cargo feature is
    /// enabled, so the same code compiles on CPU-only and wasm32 targets
    /// without the native backends. Use [`Self::to_device_strict`] to surface
    /// an explicitly requested but unavailable backend as an error instead.
    pub fn to_device(self) -> Device {
        match self {
            DeviceSpec::Cpu => Device::Cpu,
            DeviceSpec::Cuda(index) => {
                if cfg!(feature = "cuda") {
                    Device::cuda_if_available(index).unwrap_or(Device::Cpu)
                } else {
                    Device::Cpu
                }
            }
            DeviceSpec::Metal(index) => {
                if cfg!(feature = "metal") {
                    Device::metal_if_available(index).unwrap_or(Device::Cpu)
                } else {
                    Device::Cpu
                }
            }
        }
    }

    /// Builds the candle [`Device`] for this spec, **erroring** when an
    /// explicitly requested CUDA/Metal backend is unavailable in this build.
    pub fn to_device_strict(self) -> crate::Result<Device> {
        match self {
            DeviceSpec::Cpu => Ok(Device::Cpu),
            DeviceSpec::Cuda(index) => {
                if cfg!(feature = "cuda") {
                    Device::cuda_if_available(index).map_err(|err| {
                        crate::Error::DeviceUnavailable(format!(
                            "CUDA device {index} unavailable: {err}"
                        ))
                    })
                } else {
                    Err(crate::Error::DeviceUnavailable(
                        "CUDA device requested but the `cuda` feature is not enabled".to_string(),
                    ))
                }
            }
            DeviceSpec::Metal(index) => {
                if cfg!(feature = "metal") {
                    Device::metal_if_available(index).map_err(|err| {
                        crate::Error::DeviceUnavailable(format!(
                            "Metal device {index} unavailable: {err}"
                        ))
                    })
                } else {
                    Err(crate::Error::DeviceUnavailable(
                        "Metal device requested but the `metal` feature is not enabled".to_string(),
                    ))
                }
            }
        }
    }
}

/// Picks the best available device, honoring enabled backends.
///
/// Resolution order is `cuda` > `metal` > `cpu`, mirroring the rules in
/// `AGENTS.md` §dtype/device: whichever backend feature is compiled in is
/// tried first, and the CPU is used if that backend is unavailable at runtime.
/// The wasm32 target always resolves to the CPU regardless of features.
pub fn auto() -> Device {
    if cfg!(target_arch = "wasm32") {
        return Device::Cpu;
    }
    if cfg!(feature = "cuda") {
        Device::cuda_if_available(0).unwrap_or(Device::Cpu)
    } else if cfg!(feature = "metal") {
        Device::metal_if_available(0).unwrap_or(Device::Cpu)
    } else {
        Device::Cpu
    }
}

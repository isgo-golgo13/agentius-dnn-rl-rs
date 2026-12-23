//! Device selection.

use burn::tensor::Device;
use rl_core::RlError;

/// Where tensors are computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compute {
    /// Pure-Rust CPU execution. Always available.
    #[default]
    Cpu,
    /// The GPU, through wgpu: Metal on macOS, Vulkan on Linux. Needs the
    /// `gpu` feature.
    Gpu,
}

impl Compute {
    /// Parse `cpu` or `gpu`.
    pub fn parse(value: &str) -> Result<Self, RlError> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            other => Err(RlError::Compute(format!(
                "device is `{other}`; use `cpu` or `gpu`"
            ))),
        }
    }

    /// The name as written in settings.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }

    /// A device without gradient tracking: for frozen policies and target
    /// networks.
    pub fn inference_device(self) -> Result<Device, RlError> {
        match self {
            Self::Cpu => Ok(Device::flex()),
            Self::Gpu => gpu_device(),
        }
    }

    /// A device that records gradients: for the network being trained.
    pub fn training_device(self) -> Result<Device, RlError> {
        Ok(self.inference_device()?.autodiff())
    }
}

#[cfg(feature = "gpu")]
fn gpu_device() -> Result<Device, RlError> {
    Ok(Device::wgpu(Default::default()))
}

#[cfg(not(feature = "gpu"))]
fn gpu_device() -> Result<Device, RlError> {
    Err(RlError::Compute(
        "this build has no GPU support; rebuild with the `gpu` feature".to_owned(),
    ))
}

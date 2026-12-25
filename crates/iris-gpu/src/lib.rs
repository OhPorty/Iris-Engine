//! Vulkan backend: runs an `iris_model::Plan` on any Vulkan 1.3 GPU.
mod device;
mod model;

pub use device::{Caps, Gpu};
pub use model::{FEW, GpuModel, Options, Precision, conversation_bytes};

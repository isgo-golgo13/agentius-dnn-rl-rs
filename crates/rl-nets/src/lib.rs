//! Burn modules for policies, and device selection.
//!
//! The same [`QNetwork`] type is used for training and for inference. What
//! differs is the device it lives on: an autodiff device records gradients,
//! a plain device does not. [`Compute::training_device`] and
//! [`Compute::inference_device`] pick the right one.

mod device;
mod qnet;

pub use device::Compute;
pub use qnet::{NetShape, QNetwork, argmax, observations_tensor};

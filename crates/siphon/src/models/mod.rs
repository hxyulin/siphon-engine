//! Per-architecture configuration and host-side memory planning modules.
//!
//! Adding a new model architecture starts here: add a module under `models/` with its
//! config schema and memory-sizing helpers, register it in [`crate::arch::ModelArch`] and
//! [`crate::arch::ModelConfig`], and implement [`crate::runtime::BatchModel`] in the target
//! backend crate (`siphon-runtime` or future Laminar-backed backends).

pub mod inkling2;
pub mod qwen4;
pub mod transformer;

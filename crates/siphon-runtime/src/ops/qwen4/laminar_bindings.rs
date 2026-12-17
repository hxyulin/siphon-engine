//! Strongly-typed CUDA host bindings generated at build time into `OUT_DIR` by
//! `siphon_kernels::emit_qwen4_cuda_bindings` (`laminar-core`).

include!(concat!(env!("OUT_DIR"), "/laminar_qwen4_bindings.rs"));

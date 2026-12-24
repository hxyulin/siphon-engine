//! Shared CUDA operator helpers (`cublaslt` Tensor Core GEMM backend and dynamic shared memory
//! configuration).

pub mod cublaslt;

use cudarc::driver::{CudaFunction, sys::CUfunction_attribute};

/// Raises a kernel's dynamic shared memory limit to `bytes`.
pub(crate) fn set_max_dynamic_smem(func: &CudaFunction, bytes: usize) -> anyhow::Result<()> {
    func.set_attribute(
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        i32::try_from(bytes)?,
    )?;
    Ok(())
}

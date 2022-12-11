![ALT](https://github.com/NVIDIA/cutlass/blob/media/images/gemm-hierarchy-with-epilogue-no-labels.png "Complete CUDA GEMM decomposition")

# CUTLASS 2.11

_CUTLASS 2.11 - November 2022_

CUTLASS is a collection of CUDA C++ template abstractions for implementing
high-performance matrix-multiplication (GEMM) and related computations at all levels 
and scales within CUDA. It incorporates strategies for hierarchical decomposition and 
data movement similar to those used to implement cuBLAS and cuDNN.  CUTLASS decomposes 
these "moving parts" into reusable, modular software components abstracted by C++ template 
classes.  These thread-wide, warp-wide, block-wide, and device-wide primitives can be specialized
and tuned via custom tiling sizes, data types, and other algorithmic policy. The
resulting flexibility simplifies their use as building blocks within custom kernels
and applications.

To support a wide variety of applications, CUTLASS provides extensive support for
mixed-precision computations, providing specialized data-movement and
multiply-accumulate abstractions for half-precision floating
point (FP16), BFloat16 (BF16), Tensor Float 32 (TF32),
single-precision floating point (FP32),
[FP32 emulation via tensor core instruction](https://github.com/NVIDIA/cutlass/tree/master/examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm),
double-precision floating
point (FP64) types, integer data types (4b and 8b), and binary data types (1b). 
CUTLASS demonstrates warp-synchronous matrix multiply operations 
targeting the  programmable, high-throughput _Tensor Cores_ implemented by 
NVIDIA's Volta, Turing, and Ampere architectures.

CUTLASS implements high-performance Convolution via the implicit GEMM algorithm.
Implicit GEMM is the formulation of a convolution operation as a GEMM thereby taking advantage of
CUTLASS's modular GEMM pipeline. 
This allows CUTLASS to build convolutions by reusing highly optimized warp-wide GEMM components and below. 

See the [Quick Start Guide](https://github.com/NVIDIA/cutlass/blob/master/media/docs/quickstart.md) to get started quickly.

See the [functionality listing](https://github.com/NVIDIA/cutlass/blob/master/media/docs/functionality.md) for the list of operations
supported at each level of the execution model hierarchy.

# What's New in CUTLASS 2.11

CUTLASS 2.11 is an update to CUTLASS adding:
- Stream-K, which is a new general way to do split-K.  It can not only improve performance, but can also significantly reduce the number of tile sizes that need to be profiled to find the best one.  
- [Fused multi-head attention kernel](https://github.com/NVIDIA/cutlass/blob/master/examples/41_fused_multi_head_attention).  It has two variants: one for fixed sequence lengths, and another for variable sequence lengths.
- [Dual GEMM](https://github.com/NVIDIA/cutlass/blob/master/examples/45_dual_gemm).  It can run two GEMMs that share the same left input matrix in one kernel.
- Hopper improves [double precision matrix multiplication](https://github.com/NVIDIA/cutlass/blob/master/test/unit/gemm/device/gemm_f64n_f64t_f64t_tensor_op_f64_sm90.cu) by 2x compared to Ampere at iso-clocks. It is supported since CUDA 11.8.
- [BLAS3](https://github.com/NVIDIA/cutlass/blob/master/test/unit/gemm/device/hemm_cf64_cf64_cf64_tensor_op_f64_sm90.cu) functions with Hoppers new double precision matrix multiplication instructions.
- [ELL Block Sparse GEMM](https://github.com/NVIDIA/cutlass/blob/master/examples/43_ell_block_sparse_gemm).
- [Optimized Group Conv](https://github.com/NVIDIA/cutlass/blob/master/examples/42_ampere_tensorop_group_conv).
- [Optimized DepthWise Conv](https://github.com/NVIDIA/cutlass/blob/master/examples/46_depthwise_simt_conv2dfprop).
- [Scripts](https://github.com/NVIDIA/cutlass/blob/master/xamples/44_multi_gemm_ir_and_codegen) to fuse multiple back-to-back GEMM.
- [FP8 data type definition](https://github.com/NVIDIA/cutlass/blob/master/include/cutlass/float8.h) and [conversion routines](https://github.com/NVIDIA/cutlass/blob/master/include/cutlass/numeric_conversion.h#L1274-2115).
- Updates and bugfixes from the community (thanks!).  Big shout out to Meta's [xFormers](https://github.com/facebookresearch/xformers).
- **Deprecation announcement:** CUTLASS plans to deprecate the following in the next major release:
  - Maxwell and Pascal GPU architectures
  - Ubuntu 16.04
  - CUDA 10.2

**See the [CHANGELOG](CHANGELOG.md) for a detailed listing of releases and updates.**
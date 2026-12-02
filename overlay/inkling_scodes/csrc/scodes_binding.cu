// inkling_scodes: TVM-FFI entry of the scale-code NVFP4 grouped GEMM (swap_ab=true, tile_m=128, BF16 out).
#include <cstdint>

#include "tvm_ffi_utils.h"

#include "scodes_args.h"

// A: activations [cum_m, k/2] u8; B: weights [E, n, k/2] u8; SFA: activation scales (swizzled, u8);
// SFB: stock swizzled weight scales [E, n * k/16] u8 (escape words are read from them; validated in kernel.py);
// D: [cum_m, n] bf16; m_indptr: [E + 1] int32; codes / bases: encode.py layout.
void _ScodesGroupGemmImpl(TensorView int_workspace_buffer, TensorView float_workspace_buffer, TensorView A,
                          TensorView B, TensorView SFA, TensorView SFB, TensorView D, TensorView m_indptr,
                          TensorView codes, TensorView bases, int64_t n, int64_t k, int64_t tile_n,
                          int64_t tile_k, int64_t expert_stride, bool skip_prep_args) {
  int device_id = float_workspace_buffer.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = get_stream(float_workspace_buffer.device());
  int num_groups = m_indptr.size(0) - 1;
  TVM_FFI_ICHECK(B.size(0) == num_groups) << "weights have " << B.size(0) << " experts, m_indptr " << num_groups;
  TVM_FFI_ICHECK(bases.numel() == static_cast<int64_t>(num_groups) * n) << "bases must be [experts, n]";
  TVM_FFI_ICHECK(SFB.numel() * get_element_size(SFB) == static_cast<int64_t>(num_groups) * n * (k / 16))
      << "stock weight scales must be [experts, n * k/16] bytes";
  TVM_FFI_ICHECK(codes.numel() >= static_cast<int64_t>(num_groups) * expert_stride + 640)
      << "codes buffer too small (needs experts * expert_stride + 640 tail bytes)";
  TVM_FFI_ICHECK(expert_stride == (n / 128) * (k / 128) * 640) << "bad expert_stride";
  inkling_scodes::ScodesArgs a{};
  a.int_buffer = int_workspace_buffer.data_ptr();
  a.int_buffer_bytes = get_element_size(int_workspace_buffer) * int_workspace_buffer.size(0);
  a.float_buffer = float_workspace_buffer.data_ptr();
  a.float_buffer_bytes = get_element_size(float_workspace_buffer) * float_workspace_buffer.size(0);
  a.weight = B.data_ptr();
  a.act = A.data_ptr();
  a.weight_scales = SFB.data_ptr();
  a.act_scales = SFA.data_ptr();
  a.out = D.data_ptr();
  a.m_indptr = static_cast<int*>(m_indptr.data_ptr());
  a.codes = static_cast<uint8_t const*>(codes.data_ptr());
  a.bases = static_cast<uint8_t const*>(bases.data_ptr());
  a.expert_stride = expert_stride;
  a.n = static_cast<int>(n);
  a.k = static_cast<int>(k);
  a.num_groups = num_groups;
  a.stream = stream;
  a.device_id = device_id;
  a.skip_prep_args = skip_prep_args;
  cudaError_t err = cudaErrorInvalidValue;
#define INKLING_SCODES_CASE(TN, TK) \
  if (tile_n == TN && tile_k == TK) err = inkling_scodes::ScodesGroupGemm<TN, TK>(a);
  INKLING_SCODES_CASE(32, 128)
  INKLING_SCODES_CASE(32, 256)
  INKLING_SCODES_CASE(64, 128)
  INKLING_SCODES_CASE(64, 256)
  INKLING_SCODES_CASE(128, 128)
#undef INKLING_SCODES_CASE
  TVM_FFI_ICHECK(err == cudaSuccess) << "scodes grouped GEMM failed (tile " << tile_n << "x" << tile_k
                                     << "): " << cudaGetErrorString(err);
}

void ScodesGroupGemmNVFP4(TensorView int_workspace_buffer, TensorView float_workspace_buffer, TensorView A,
                          TensorView B, TensorView SFA, TensorView SFB, TensorView D, TensorView m_indptr,
                          TensorView codes, TensorView bases, int64_t n, int64_t k, int64_t tile_n,
                          int64_t tile_k, int64_t expert_stride) {
  _ScodesGroupGemmImpl(int_workspace_buffer, float_workspace_buffer, A, B, SFA, SFB, D, m_indptr, codes, bases, n, k,
                       tile_n, tile_k, expert_stride, false);
}

void ScodesGroupGemmNVFP4Prepped(TensorView int_workspace_buffer, TensorView float_workspace_buffer, TensorView A,
                                 TensorView B, TensorView SFA, TensorView SFB, TensorView D, TensorView m_indptr,
                                 TensorView codes, TensorView bases, int64_t n, int64_t k, int64_t tile_n,
                                 int64_t tile_k, int64_t expert_stride) {
  _ScodesGroupGemmImpl(int_workspace_buffer, float_workspace_buffer, A, B, SFA, SFB, D, m_indptr, codes, bases, n, k,
                       tile_n, tile_k, expert_stride, true);
}

void ScodesRoutedQuant2304WithArgsTVM(
    TensorView int_workspace_buffer, TensorView x, TensorView dst2src, int64_t top_k, TensorView offsets,
    TensorView values, TensorView scales, TensorView amax,
    TensorView weight, TensorView weight_scales, TensorView gemm_out,
    int64_t gemm_n, int64_t gemm_k, int64_t blocks) {
  int device_id = x.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = get_stream(x.device());
  int num_groups = offsets.size(0) - 1;
  int rows = static_cast<int>(values.size(0));
  cudaError_t err = inkling_scodes::ScodesRoutedQuant2304WithArgs(
      int_workspace_buffer.data_ptr(),
      get_element_size(int_workspace_buffer) * int_workspace_buffer.size(0),
      x.data_ptr(), static_cast<const int*>(dst2src.data_ptr()), static_cast<int>(top_k),
      static_cast<const int*>(offsets.data_ptr()), num_groups, rows,
      values.data_ptr(), scales.data_ptr(), static_cast<float*>(amax.data_ptr()),
      weight.data_ptr(), weight_scales.data_ptr(), gemm_out.data_ptr(),
      static_cast<int>(gemm_n), static_cast<int>(gemm_k), static_cast<int>(blocks), stream);
  TVM_FFI_ICHECK(err == cudaSuccess) << "scodes_routed_quant_2304_with_args failed: " << cudaGetErrorString(err);
}

void ScodesSwiGLUQuant1152WithArgsTVM(
    TensorView int_workspace_buffer, TensorView gate_up, TensorView act_amax, TensorView w_amax, TensorView w_denom,
    TensorView gammas, TensorView offsets, double gate_cap, double up_cap,
    TensorView values, TensorView scales, TensorView amax,
    TensorView weight, TensorView weight_scales, TensorView gemm_out,
    int64_t gemm_n, int64_t gemm_k, int64_t blocks) {
  int device_id = gate_up.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = get_stream(gate_up.device());
  int num_groups = offsets.size(0) - 1;
  int rows = static_cast<int>(values.size(0));
  cudaError_t err = inkling_scodes::ScodesSwiGLUQuant1152WithArgs(
      int_workspace_buffer.data_ptr(),
      get_element_size(int_workspace_buffer) * int_workspace_buffer.size(0),
      gate_up.data_ptr(), static_cast<const float*>(act_amax.data_ptr()),
      static_cast<const float*>(w_amax.data_ptr()), static_cast<const float*>(w_denom.data_ptr()),
      static_cast<const float*>(gammas.data_ptr()), static_cast<const int*>(offsets.data_ptr()),
      num_groups, rows, static_cast<float>(gate_cap), static_cast<float>(up_cap),
      values.data_ptr(), scales.data_ptr(), static_cast<float*>(amax.data_ptr()),
      weight.data_ptr(), weight_scales.data_ptr(), gemm_out.data_ptr(),
      static_cast<int>(gemm_n), static_cast<int>(gemm_k), static_cast<int>(blocks), stream);
  TVM_FFI_ICHECK(err == cudaSuccess) << "scodes_swiglu_quant_1152_with_args failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_group_gemm_nvfp4, ScodesGroupGemmNVFP4);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_group_gemm_nvfp4_prepped, ScodesGroupGemmNVFP4Prepped);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_routed_quant_2304_with_args, ScodesRoutedQuant2304WithArgsTVM);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_swiglu_quant_1152_with_args, ScodesSwiGLUQuant1152WithArgsTVM);

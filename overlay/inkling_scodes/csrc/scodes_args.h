// inkling_scodes: launch arguments shared by the binding and the per-tile instantiations.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace inkling_scodes {

struct ScodesArgs {
  void* int_buffer;
  size_t int_buffer_bytes;
  void* float_buffer;
  size_t float_buffer_bytes;
  void* weight;          // [experts][n][k/2] packed NVFP4 (kernel A)
  void* act;             // [cum_m][k/2] packed NVFP4 (kernel B)
  void* weight_scales;   // stock swizzled UE4M3 weight scales (escape words read them; SFA tensormap unused)
  void* act_scales;      // swizzled UE4M3 activation scales
  void* out;             // [cum_m][n] BF16
  int* m_indptr;         // [experts + 1]
  uint8_t const* codes;  // scale codes
  uint8_t const* bases;  // row bases [experts][n]
  uint16_t const* esc_map = nullptr;    // optional [experts][n] escape row index (when raw weight_scales dropped)
  uint32_t const* esc_words = nullptr;  // optional [num_esc][2 * (k/128)] swizzled SFA words for escape rows
  int64_t expert_stride; // bytes of codes per expert
  int n;
  int k;
  int num_groups;
  cudaStream_t stream;
  int device_id;
  bool skip_args_kernel = false;
};

struct ScodesGemmDescSpec {
  void* int_buffer;
  size_t int_buffer_bytes;
  void* weight;
  void* act;
  void* weight_scales;
  void* act_scales;
  void* out;
  int n;
  int k;
};

struct ScodesRouteArgs {
  void const* x;              // [T, K] BF16
  void const* weight;         // [E, K] BF16 (E=128, K=2304)
  float const* bias;          // [E] FP32 or nullptr
  float const* global_scale;  // [1] FP32
  float route_scale;
  float* partials;            // [6, T, 128] FP32 scratch
  int* ids_scratch;           // [64 * 8] int32 scratch
  float* weights_scratch;     // [64 * 8] FP32 scratch
  int* src2dst;               // [T * 8] int32
  int* dst2src;               // [T * 8] int32
  float* gammas;              // [T * 8] FP32
  int* offsets;               // [129] int32
  int tokens;
  int experts;                // 128
  int k;                      // 2304
  bool emit_scodes;
  ScodesGemmDescSpec w13;
  ScodesGemmDescSpec w2;
  cudaStream_t stream;
};

template <int TileN, int TileK>
cudaError_t ScodesGroupGemm(ScodesArgs const& a);

cudaError_t ScodesDecodeRouteAndArgs(ScodesRouteArgs const& a);

cudaError_t ScodesPrecomputePairArgs(int const* m_indptr, int num_groups,
                                     ScodesGemmDescSpec const& w13,
                                     ScodesGemmDescSpec const& w2,
                                     cudaStream_t stream);

}  // namespace inkling_scodes

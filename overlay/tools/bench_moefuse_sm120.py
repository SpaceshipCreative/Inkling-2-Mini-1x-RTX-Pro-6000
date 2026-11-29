"""Benchmark SM120 CUTLASS NVFP4 MoE epilogue fusions on RTX PRO 6000:
  - Item 3: w13 NVFP4 grouped GEMM fused with (scale + capped_swiglu + row atomicMax) -> 1-pass nvfp4_quantize_known_amax
  - Item 4: w2 NVFP4 grouped GEMM fused with (scale + dst2src scatter-add combine) -> direct [T, 2304] output
            (both FP32 L2-resident red.f32 and direct BF16x2 red.bf16x2 variants tested!)
"""
import hashlib
import os
import statistics
import tempfile
import torch
from flashinfer.gemm import group_gemm_nvfp4_nt_groupwise
from flashinfer.jit import core as jit_core
from sglang.kernels.ops.moe import inkling2_experts_sm120 as exp120
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, get_src2dst
from sglang.kernels.ops.moe.inkling2_moe import routed_partial

CU_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <flashinfer/allocator.h>
#include <flashinfer/cutlass_utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

namespace moefuse {

using namespace cute;

template <typename T>
__host__ __device__ __forceinline__ constexpr T* safe_inc_ptr(T* ptr, size_t offset) {
  constexpr int adjustment = (cutlass::sizeof_bits<T>::value < 8) ? (8 / cutlass::sizeof_bits<T>::value) : 1;
  return ptr + offset / adjustment;
}

__device__ __forceinline__ float capped_swiglu(float gate, float up, float gamma, float gate_cap, float up_cap) {
  float sigmoid;
  asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; "
      "ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
      "rcp.approx.ftz.f32 %0, t; }"
      : "=f"(sigmoid)
      : "f"(gate));
  if (gate_cap > 0.f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fdiv_rn(gate, gate_cap)));
    gate = __fmul_rn(gate_cap, t);
  }
  if (up_cap > 0.f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fdiv_rn(up, up_cap)));
    up = __fmul_rn(up_cap, t);
  }
  return __fmul_rn(__fmul_rn(__fmul_rn(gate, sigmoid), up), gamma);
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
  if (val > 0.f) {
    atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
  }
}

__device__ __forceinline__ void red_add_f32(float* addr, float val) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(addr), "f"(val) : "memory");
}

__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
  uint32_t bits = *reinterpret_cast<uint32_t*>(&val);
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" ::"l"(addr), "r"(bits) : "memory");
}

// kMode = 0: Item 3 (w13 + scale + capped_swiglu -> out_half [rows, N/2] BF16 + amax_out [rows] FP32)
// kMode = 1: Item 4a (w2 + scale + combine -> out_f32 [T, N] FP32 via red.f32)
// kMode = 2: Item 4b (w2 + scale + combine -> out_bf16 [T, N] BF16 via red.bf16x2)
template <class StockEpilogue, int kMode>
struct FusedMoEEpilogue {
  using DispatchPolicy = typename StockEpilogue::DispatchPolicy;
  using CtaTileMNK = typename StockEpilogue::CtaTileMNK;
  using ElementC = void;
  using StrideC = typename StockEpilogue::StrideC;
  using InternalStrideC = typename StockEpilogue::InternalStrideC;
  using ElementD = cutlass::bfloat16_t;
  using StrideD = typename StockEpilogue::StrideD;
  using InternalStrideD = typename StockEpilogue::InternalStrideD;
  using ThreadEpilogueOp = typename StockEpilogue::ThreadEpilogueOp;
  using LoadPipeline = typename StockEpilogue::LoadPipeline;
  using LoadPipelineState = typename StockEpilogue::LoadPipelineState;
  using StorePipeline = typename StockEpilogue::StorePipeline;
  using StorePipelineState = typename StockEpilogue::StorePipelineState;
  static constexpr int NumEpilogueWarpGroups = StockEpilogue::NumEpilogueWarpGroups;
  static constexpr bool RequiresTransactionBytes = false;
  static constexpr bool IsGroupedGemmKernel = true;

  struct TensorStorage {
    __nv_bfloat16 s_out[kMode == 0 ? (128 * 64) : 8];
  };
  struct TensorMapStorage : cute::aligned_struct<128, _0> {};
  using PipelineStorage = typename StockEpilogue::PipelineStorage;
  struct SharedStorage {
    TensorStorage tensors;
    TensorMapStorage tensormaps;
    PipelineStorage pipelines;
  };

  struct Arguments {
    const int* m_indptr;
    const float* acc_amax;
    const float* w_amax;
    const float* w_denom;
    const float* gammas;     // kMode == 0
    const int* dst2src;      // kMode == 1, 2
    int top_k;               // kMode == 1, 2
    float gate_cap;          // kMode == 0
    float up_cap;            // kMode == 0
    __nv_bfloat16* out_bf16; // kMode == 0 (half width) or kMode == 2 ([T, N])
    float* out_f32;          // kMode == 0 (amax_out [rows]) or kMode == 1 ([T, N])
  };
  using Params = Arguments;

  Params params;

  CUTLASS_HOST_DEVICE
  FusedMoEEpilogue(Params const& p, TensorStorage&) : params(p) {}

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&, int = 0) { return 0; }

  template <class ProblemShape>
  static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*, cudaStream_t,
                                              cutlass::CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }

  template <class ProblemShape>
  static bool can_implement(ProblemShape const&, Arguments const&) { return true; }

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) { return args; }

  template <class TileShapeMNK>
  CUTLASS_HOST_DEVICE static constexpr int get_load_pipe_increment(TileShapeMNK) { return 1; }

  template <class TileShapeMNK>
  CUTLASS_HOST_DEVICE static constexpr int get_store_pipe_increment(TileShapeMNK) { return 1; }

  CUTLASS_HOST_DEVICE bool is_producer_load_needed() const { return false; }

  template <bool IsEpiLoad = false>
  CUTLASS_DEVICE auto load_init(Params const&, TensorMapStorage&, int32_t, int32_t) {
    return cute::make_tuple(nullptr);
  }

  CUTLASS_DEVICE auto store_init(Params const&, TensorMapStorage&, int32_t, int32_t, int32_t) {
    return cute::make_tuple(nullptr);
  }

  template <bool IsEpiLoad = false, class TensorMap, class ProblemShape>
  CUTLASS_DEVICE void tensormaps_perform_update(TensorMapStorage&, Params const&, TensorMap const&,
                                                ProblemShape const&, int32_t, int32_t = 0) {}

  template <bool IsEpiLoad = false, class TensorMap>
  CUTLASS_DEVICE void tensormaps_cp_fence_release(TensorMapStorage&, TensorMap const&, int32_t) {}

  template <bool IsEpiLoad = false, class TensorMap>
  CUTLASS_DEVICE void tensormaps_fence_acquire(TensorMap const&) {}

  template <class ProblemShape, class TileShape, class TileCoord, class TiledMma, class TensorMap>
  CUTLASS_DEVICE auto load(LoadPipeline&, LoadPipelineState s, ProblemShape, TileShape, TileCoord, TiledMma, int,
                           TensorStorage&, TensorMap const&, int32_t = 0) {
    return s;
  }

  CUTLASS_DEVICE void load_tail(LoadPipeline&, LoadPipelineState) {}

  CUTLASS_DEVICE void store_tail(LoadPipeline&, LoadPipelineState, StorePipeline&, StorePipelineState) {}

  template <class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL, class AccEngine, class AccLayout,
            class TiledMma, class TensorMap>
  CUTLASS_DEVICE auto store(LoadPipeline&, LoadPipelineState load_state, StorePipeline&, StorePipelineState store_state,
                            ProblemShapeMNKL problem_shape_mnkl, TileShapeMNK tile_shape_mnk,
                            TileCoordMNKL tile_coord_mnkl, cute::Tensor<AccEngine, AccLayout> const& accumulators,
                            TiledMma tiled_mma, int thread_idx, TensorStorage& shared_tensors, TensorMap const&, int = 0) {
    auto [M, N, K, L] = problem_shape_mnkl;
    int const m_tile = get<0>(tile_coord_mnkl);
    int const n_tile = get<1>(tile_coord_mnkl);
    int const expert = get<3>(tile_coord_mnkl);
    int const m_offset = params.m_indptr[expert];
    int const m_base = m_tile * size<0>(tile_shape_mnk);
    int const n_base = n_tile * size<1>(tile_shape_mnk);

    float const rcp = __frcp_rn(__fmul_rn(1536.0f, *params.w_denom));
    float const expert_scale = __fmul_rn(params.w_amax[expert], rcp);

    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cD = make_identity_tensor(take<0, 2>(tile_shape_mnk));
    auto tCcD = thr_mma.partition_C(cD);
    constexpr int kNumElems = decltype(size(accumulators))::value;
    static_assert(kNumElems % 2 == 0);

    if constexpr (kMode == 0) {
      // Item 3: w13 + scale + capped_swiglu -> stage into 16 KB SMEM -> 100% coalesced 16-byte (uint4) global stores!
      // Cache acc_amax & gamma ONCE per unique row m (16x fewer global loads!).
      int const half_n = N >> 1;
      int const qd = threadIdx.x & 3;
      int prev_m = -1;
      int prev_grow = -1;
      float row_max = 0.f;
      float s_cached = 0.f;
      float gamma_cached = 0.f;
      __nv_bfloat16* s_out = shared_tensors.s_out;
#pragma unroll
      for (int i = 0; i < kNumElems; i += 2) {
        auto coord = tCcD(i);
        int const lm = int(get<0>(coord));
        int const ln = int(get<1>(coord));
        int const m = m_base + lm;
        int const n = n_base + ln;
        if (lm != prev_m) {
          float rm = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
          rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
          if (prev_grow >= 0 && qd == 0) atomic_max_pos_float(params.out_f32 + prev_grow, rm);
          prev_m = lm;
          if (m < M) {
            prev_grow = m_offset + m;
            s_cached = __fmul_rn(params.acc_amax[prev_grow], expert_scale);
            gamma_cached = params.gammas[prev_grow];
          } else {
            prev_grow = -1;
            s_cached = 0.f;
            gamma_cached = 0.f;
          }
          row_max = 0.f;
        }
        if (prev_grow >= 0 && n < N) {
          float const gate = __bfloat162float(__float2bfloat16_rn(__fmul_rn(float(accumulators(i)), s_cached)));
          float const up = __bfloat162float(__float2bfloat16_rn(__fmul_rn(float(accumulators(i + 1)), s_cached)));
          __nv_bfloat16 const y_bf = __float2bfloat16_rn(capped_swiglu(gate, up, gamma_cached, params.gate_cap, params.up_cap));
          s_out[lm * 64 + (ln >> 1)] = y_bf;
          row_max = fmaxf(row_max, fabsf(__bfloat162float(y_bf)));
        }
      }
      {
        float rm = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
        if (prev_grow >= 0 && qd == 0) atomic_max_pos_float(params.out_f32 + prev_grow, rm);
      }
      // All consumer MMA threads (256 threads in cooperative SM120 block) sync & flush s_out via 16-byte uint4 stores!
      // 128 rows x 64 bf16 = 128 rows x 8 uint4 = 1024 uint4 -> 4 uint4/thread, 100% coalesced 128-byte cache lines!
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      int const half_n_base = n_base >> 1;
#pragma unroll
      for (int idx = thread_idx; idx < 1024; idx += 256) {
        int const lm = idx >> 3;         // 0..127
        int const c8 = (idx & 7) << 3;   // 0, 8, 16, ..., 56 (8 bf16 = 16 bytes)
        int const m = m_base + lm;
        if (m < M && half_n_base + c8 < half_n) {
          uint4 v = *reinterpret_cast<const uint4*>(s_out + lm * 64 + c8);
          *reinterpret_cast<uint4*>(params.out_bf16 + static_cast<long long>(m_offset + m) * half_n + half_n_base + c8) = v;
        }
      }
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
    } else if constexpr (kMode == 1) {
      // Item 4a: w2 + scale + FP32 L2-resident combine (cached per row!)
      int prev_m = -1;
      int tok_cached = -1;
      float s_cached = 0.f;
#pragma unroll
      for (int i = 0; i < kNumElems; i += 2) {
        auto coord = tCcD(i);
        int const lm = int(get<0>(coord));
        int const m = m_base + lm;
        int const n = n_base + int(get<1>(coord));
        if (lm != prev_m) {
          prev_m = lm;
          if (m < M) {
            int const grow = m_offset + m;
            s_cached = __fmul_rn(params.acc_amax[grow], expert_scale);
            tok_cached = params.dst2src[grow] / params.top_k;
          } else {
            tok_cached = -1;
          }
        }
        if (tok_cached >= 0 && n < N) {
          float const v0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(float(accumulators(i)), s_cached)));
          float const v1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(float(accumulators(i + 1)), s_cached)));
          float* dst = params.out_f32 + static_cast<long long>(tok_cached) * N + n;
          red_add_f32(dst, v0);
          red_add_f32(dst + 1, v1);
        }
      }
    } else {
      // Item 4b: w2 + scale + native SM120 BF16x2 atomic combine directly into [T, N] BF16 (cached per row!)
      int prev_m = -1;
      int tok_cached = -1;
      float s_cached = 0.f;
#pragma unroll
      for (int i = 0; i < kNumElems; i += 2) {
        auto coord = tCcD(i);
        int const lm = int(get<0>(coord));
        int const m = m_base + lm;
        int const n = n_base + int(get<1>(coord));
        if (lm != prev_m) {
          prev_m = lm;
          if (m < M) {
            int const grow = m_offset + m;
            s_cached = __fmul_rn(params.acc_amax[grow], expert_scale);
            tok_cached = params.dst2src[grow] / params.top_k;
          } else {
            tok_cached = -1;
          }
        }
        if (tok_cached >= 0 && n < N) {
          __nv_bfloat162 v2 = __floats2bfloat162_rn(__fmul_rn(float(accumulators(i)), s_cached),
                                                    __fmul_rn(float(accumulators(i + 1)), s_cached));
          __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(params.out_bf16 + static_cast<long long>(tok_cached) * N + n);
          red_add_bf16x2(dst, v2);
        }
      }
    }

    return cute::make_tuple(load_state, store_state);
  }
};

// Prepare args kernel (SwapAB=false: A is activations [rows, K], B is weights [E, N, K])
template <int ScaleGranularity, typename ScaleConfig, typename ElementA, typename ElementB,
          typename ElementSFA, typename ElementSFB, typename ProblemShape, typename StrideA,
          typename StrideB, typename LayoutSFA, typename LayoutSFB>
__global__ void prep_args_noswap(ElementA* A, ElementB* B, ElementSFA* SFA, ElementSFB* SFB,
                                 int* m_indptr, int n, int k, int num_groups,
                                 ProblemShape* problem_sizes, const ElementA** A_ptr, const ElementB** B_ptr,
                                 const ElementSFA** SFA_ptr, const ElementSFB** SFB_ptr,
                                 StrideA* stride_A, StrideB* stride_B, LayoutSFA* layout_SFA,
                                 LayoutSFB* layout_SFB) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_groups) return;
  constexpr size_t alignment_swizzled_mn = 128;
  constexpr size_t alignment_swizzled_k = static_cast<size_t>(ScaleGranularity) * 4;
  size_t sf_n = (static_cast<size_t>(n) + alignment_swizzled_mn - 1) / alignment_swizzled_mn * alignment_swizzled_mn;
  size_t swizzled_k = (static_cast<size_t>(k) + alignment_swizzled_k - 1) / alignment_swizzled_k * alignment_swizzled_k;
  size_t sf_k = swizzled_k / static_cast<size_t>(ScaleGranularity);
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;");
  asm volatile("griddepcontrol.launch_dependents;");
#endif
  int m_offset = m_indptr[i];
  int m_offset_next = m_indptr[i + 1];
  size_t m = static_cast<size_t>(m_offset_next) - static_cast<size_t>(m_offset);
  size_t sf_m_offset = (static_cast<size_t>(m_offset) + static_cast<size_t>(i) * (alignment_swizzled_mn - 1)) /
                       alignment_swizzled_mn * alignment_swizzled_mn;

  problem_sizes[i] = ProblemShape(m, n, k);
  stride_A[i] = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  stride_B[i] = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  A_ptr[i] = safe_inc_ptr(A, static_cast<size_t>(m_offset) * static_cast<size_t>(k));
  B_ptr[i] = safe_inc_ptr(B, static_cast<size_t>(i) * static_cast<size_t>(n) * static_cast<size_t>(k));
  layout_SFA[i] = ScaleConfig::tile_atom_to_shape_SFA(
      make_shape(static_cast<int>(m), static_cast<int>(sf_n), static_cast<int>(swizzled_k), 1));
  SFA_ptr[i] = safe_inc_ptr(SFA, sf_m_offset * sf_k);
  layout_SFB[i] = ScaleConfig::tile_atom_to_shape_SFB(
      make_shape(static_cast<int>(m), static_cast<int>(sf_n), static_cast<int>(swizzled_k), 1));
  SFB_ptr[i] = safe_inc_ptr(SFB, static_cast<size_t>(i) * sf_n * sf_k);
}

// 1-pass NVFP4 quantize from [rows, 1152] BF16 when amax[row] is ALREADY known (computed in w13 epilogue!)
__device__ __forceinline__ float e4m3_round(float v, uint8_t& bits) {
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(v));
  bits = pair & 0xFF;
  uint32_t halves;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
  return __half2float(__ushort_as_half(halves & 0xFFFF));
}
__device__ __forceinline__ uint32_t e2m1_pack(float low, float high, float& rlow, float& rhigh) {
  uint32_t packed, halves;
  asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; "
      "cvt.u32.u8 %0, b; cvt.rn.f16x2.e2m1x2 %1, b; }"
      : "=r"(packed), "=r"(halves)
      : "f"(low), "f"(high));
  rlow = __half2float(__ushort_as_half(halves & 0xFFFF));
  rhigh = __half2float(__ushort_as_half(halves >> 16));
  return packed;
}
__device__ __forceinline__ int64_t scale_base(int const* offsets, int expert, int scale_k) {
  return int64_t((offsets[expert] - offsets[0] + expert * 127) / 128 * 128) * scale_k;
}
__device__ __forceinline__ int scale_offset(int local, int col, int scale_k) {
  return ((local / 128) * (scale_k / 4) + col / 4) * 512 + (local % 32) * 16 + ((local / 32) % 4) * 4 + col % 4;
}
__device__ __forceinline__ int row_expert(int const* offsets, int experts, int row) {
  int lo = 0, hi = experts;
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    if (offsets[mid] <= row) lo = mid; else hi = mid;
  }
  return lo;
}

template <int N>
__global__ void __launch_bounds__(288) nvfp4_quantize_known_amax_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ amax_in,
    uint8_t* __restrict__ values,
    uint8_t* __restrict__ x_scales,
    const int* __restrict__ offsets,
    int experts) {
  // N = 1152 -> 72 blocks of 16 -> 4 threads/block = 288 threads/CTA (1 row per CTA iteration, ZERO __syncthreads!)
  constexpr int kSplit = 4, E = 4;
  __shared__ int s_offsets[1025];
  for (int i = threadIdx.x; i <= experts; i += blockDim.x) s_offsets[i] = offsets[i];
  __syncthreads();
  int const block = threadIdx.x / kSplit;
  int const part = threadIdx.x % kSplit;
  bool const active = block < N / 16;
  int const scale_k = (N + 63) / 64 * 4;
  constexpr float kFltMax = 3.4028234663852886e38f;

  for (int row = s_offsets[0] + blockIdx.x; row < s_offsets[experts]; row += gridDim.x) {
    int const expert = row_expert(s_offsets, experts, row);
    if (active) {
      float const amax = amax_in[row];
      uint2 raw = *reinterpret_cast<const uint2*>(x + int64_t(row) * N + block * 16 + part * E);
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
      float v[E];
      float bm = 0.f;
#pragma unroll
      for (int i = 0; i < E; ++i) {
        v[i] = __bfloat162float(h[i]);
        bm = fmaxf(bm, fabsf(v[i]));
      }
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));

      float encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
      float decoder = __fdiv_rn(1.0f, encoder);
      float outer = __fmul_rn(amax, float(1.0 / 1536.0));
      uint8_t bits6, bits4;
      float scale6 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f), bits6);
      float scale4 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, 0.25f)), 448.0f), bits4);
      float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale6, decoder)), kFltMax);
      float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale4, decoder)), kFltMax);
      uint32_t p6 = 0, p4 = 0;
      float e6[E], e4[E];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float r0, r1;
        p6 |= e2m1_pack(__fmul_rn(v[2 * i], inv6), __fmul_rn(v[2 * i + 1], inv6), r0, r1) << (8 * i);
        e6[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), v[2 * i]));
        e6[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), v[2 * i + 1]));
        p4 |= e2m1_pack(__fmul_rn(v[2 * i], inv4), __fmul_rn(v[2 * i + 1], inv4), r0, r1) << (8 * i);
        e4[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), v[2 * i]));
        e4[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), v[2 * i + 1]));
      }
      float se6 = __fadd_rn(__fadd_rn(e6[0], e6[1]), __fadd_rn(e6[2], e6[3]));
      float se4 = __fadd_rn(__fadd_rn(e4[0], e4[1]), __fadd_rn(e4[2], e4[3]));
      se6 = __fadd_rn(se6, __shfl_xor_sync(0xffffffffu, se6, 1));
      se6 = __fadd_rn(se6, __shfl_xor_sync(0xffffffffu, se6, 2));
      se4 = __fadd_rn(se4, __shfl_xor_sync(0xffffffffu, se4, 1));
      se4 = __fadd_rn(se4, __shfl_xor_sync(0xffffffffu, se4, 2));
      bool choose4 = se4 < se6;
      uint32_t packed = choose4 ? p4 : p6;
      uint8_t sbits = choose4 ? bits4 : bits6;
      *reinterpret_cast<uint16_t*>(values + int64_t(row) * (N / 2) + block * 8 + part * 2) = uint16_t(packed);
      if (part == 0) {
        x_scales[scale_base(s_offsets, expert, scale_k) + scale_offset(row - s_offsets[expert], block, scale_k)] = sbits;
      }
    }
    if (row == s_offsets[expert + 1] - 1) {
      int const count = s_offsets[expert + 1] - s_offsets[expert];
      int const used = count % 128;
      if (used != 0) {
        int const atoms = scale_k / 4;
        uint8_t* tile = x_scales + scale_base(s_offsets, expert, scale_k) + int64_t(count / 128) * atoms * 512;
        for (int item = threadIdx.x; item < atoms * 32; item += blockDim.x) {
          int const lane = item % 32;
          uint32_t* atom = reinterpret_cast<uint32_t*>(tile + (item / 32) * 512 + lane * 16);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (lane + 32 * i >= used) atom[i] = 0;
        }
      }
    }
  }
}

template <int TileM, int TileN, int TileK, int kMode>
cudaError_t run_fused_gemm(void* int_buf, size_t int_bytes, void* flt_buf, size_t flt_bytes,
                           void* A_ptr_raw, void* B_ptr_raw, void* SFA_raw, void* SFB_raw,
                           int* m_indptr, int n, int k, int num_groups,
                           const float* acc_amax, const float* w_amax, const float* w_denom,
                           const float* gammas, const int* dst2src, int top_k,
                           float gate_cap, float up_cap, __nv_bfloat16* out_bf16, float* out_f32,
                           cudaStream_t stream, int device_id) {
  using ElementA = cutlass::float_e2m1_t;
  using ElementB = cutlass::float_e2m1_t;
  using ElementSFA = cutlass::float_ue4m3_t;
  using ElementSFB = cutlass::float_ue4m3_t;
  using ElementD = cutlass::bfloat16_t;
  using ElementC = void;
  constexpr int AlignmentA = 32, AlignmentB = 32, AlignmentD = 8;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementAMainloop = cutlass::nv_float4_t<ElementA>;
  using ElementBMainloop = cutlass::nv_float4_t<ElementB>;
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;
  using ClusterShape = Shape<_1, _1, _1>;
  using ThreadBlockShape = Shape<Int<TileM>, Int<TileN>, Int<TileK>>;
  using StockEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ThreadBlockShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute, ElementC, LayoutD*,
      AlignmentD, ElementD, LayoutD*, AlignmentD, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using CollectiveEpilogue = FusedMoEEpilogue<StockEpilogue, kMode>;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementAMainloop, LayoutA*, AlignmentA,
      ElementBMainloop, LayoutB*, AlignmentB, ElementAccumulator, ThreadBlockShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using ScaleConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
  constexpr int ScaleGranularity = Gemm::GemmKernel::CollectiveMainloop::TiledMma::SFVecSize;

  flashinfer::AlignedAllocator alloc(int_buf, int_bytes);
  auto problem_sizes = alloc.aligned_alloc<typename ProblemShape::UnderlyingProblemShape>(
      num_groups * sizeof(typename ProblemShape::UnderlyingProblemShape), 16, "ps");
  auto A_ptr = alloc.aligned_alloc<const ElementA*>(num_groups * sizeof(const ElementA*), 16, "ap");
  auto B_ptr = alloc.aligned_alloc<const ElementB*>(num_groups * sizeof(const ElementB*), 16, "bp");
  auto SFA_ptr = alloc.aligned_alloc<const ElementSFA*>(num_groups * sizeof(const ElementSFA*), 16, "sfa");
  auto SFB_ptr = alloc.aligned_alloc<const ElementSFB*>(num_groups * sizeof(const ElementSFB*), 16, "sfb");
  auto stride_A = alloc.aligned_alloc<StrideA>(num_groups * sizeof(StrideA), 16, "sa");
  auto stride_B = alloc.aligned_alloc<StrideB>(num_groups * sizeof(StrideB), 16, "sb");
  auto layout_SFA = alloc.aligned_alloc<LayoutSFA>(num_groups * sizeof(LayoutSFA), 16, "lsfa");
  auto layout_SFB = alloc.aligned_alloc<LayoutSFB>(num_groups * sizeof(LayoutSFB), 16, "lsfb");

  int nth = std::min(num_groups, 1024);
  int nblk = (num_groups + nth - 1) / nth;
  prep_args_noswap<ScaleGranularity, ScaleConfig, ElementA, ElementB, ElementSFA, ElementSFB,
                   typename ProblemShape::UnderlyingProblemShape, StrideA, StrideB, LayoutSFA, LayoutSFB>
      <<<nblk, nth, 0, stream>>>(
          reinterpret_cast<ElementA*>(A_ptr_raw), reinterpret_cast<ElementB*>(B_ptr_raw),
          reinterpret_cast<ElementSFA*>(SFA_raw), reinterpret_cast<ElementSFB*>(SFB_raw),
          m_indptr, n, k, num_groups, problem_sizes, A_ptr, B_ptr, SFA_ptr, SFB_ptr,
          stride_A, stride_B, layout_SFA, layout_SFB);

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device_id;
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count();

  typename CollectiveEpilogue::Arguments epi_args{
      m_indptr, acc_amax, w_amax, w_denom, gammas, dst2src, top_k, gate_cap, up_cap, out_bf16, out_f32};
  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {num_groups, problem_sizes, nullptr},
      {A_ptr, stride_A, B_ptr, stride_B, SFA_ptr, layout_SFA, SFB_ptr, layout_SFB},
      epi_args,
      hw_info};
  Gemm gemm;
  size_t ws = Gemm::get_workspace_size(arguments);
  flashinfer::AlignedAllocator falloc(flt_buf, flt_bytes);
  auto ws_ptr = falloc.aligned_alloc<void>(ws, 16, "ws");
  auto st = gemm.can_implement(arguments);
  if (st != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  st = gemm.initialize(arguments, ws_ptr);
  if (st != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  st = gemm.run(stream, nullptr, true);
  return st == cutlass::Status::kSuccess ? cudaSuccess : cudaErrorLaunchFailure;
}

}  // namespace moefuse

void w13_swiglu_sm120(tvm::ffi::TensorView int_ws, tvm::ffi::TensorView flt_ws,
                      tvm::ffi::TensorView values, tvm::ffi::TensorView weight,
                      tvm::ffi::TensorView scales, tvm::ffi::TensorView weight_scales,
                      tvm::ffi::TensorView offsets,
                      tvm::ffi::TensorView acc_amax, tvm::ffi::TensorView w_amax,
                      tvm::ffi::TensorView w_denom, tvm::ffi::TensorView gammas,
                      double gate_cap, double up_cap,
                      tvm::ffi::TensorView out_swiglu, tvm::ffi::TensorView amax_out) {
  int num_groups = weight.size(0);
  int n = weight.size(1);
  int k = weight.size(2) * 2;
  cudaStream_t stream = nullptr;
  auto err = moefuse::run_fused_gemm<128, 128, 256, 0>(
      int_ws.data_ptr(), int_ws.numel(), flt_ws.data_ptr(), flt_ws.numel(),
      values.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight_scales.data_ptr(),
      static_cast<int*>(offsets.data_ptr()), n, k, num_groups,
      static_cast<const float*>(acc_amax.data_ptr()), static_cast<const float*>(w_amax.data_ptr()),
      static_cast<const float*>(w_denom.data_ptr()), static_cast<const float*>(gammas.data_ptr()),
      nullptr, 0, float(gate_cap), float(up_cap),
      static_cast<__nv_bfloat16*>(out_swiglu.data_ptr()), static_cast<float*>(amax_out.data_ptr()),
      stream, 0);
  TVM_FFI_ICHECK(err == cudaSuccess) << "w13_swiglu_sm120 failed: " << int(err);
}

void quant_known_amax_1152(tvm::ffi::TensorView x, tvm::ffi::TensorView amax_in,
                           tvm::ffi::TensorView values, tvm::ffi::TensorView scales,
                           tvm::ffi::TensorView offsets, int64_t sm_count) {
  int experts = offsets.size(0) - 1;
  int rows = x.size(0);
  int blocks = std::min(rows, int(sm_count) * 4);
  moefuse::nvfp4_quantize_known_amax_kernel<1152><<<blocks, 288>>>(
      static_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<const float*>(amax_in.data_ptr()),
      static_cast<uint8_t*>(values.data_ptr()), static_cast<uint8_t*>(scales.data_ptr()),
      static_cast<const int*>(offsets.data_ptr()), experts);
}

void w2_combine_f32_sm120(tvm::ffi::TensorView int_ws, tvm::ffi::TensorView flt_ws,
                          tvm::ffi::TensorView values, tvm::ffi::TensorView weight,
                          tvm::ffi::TensorView scales, tvm::ffi::TensorView weight_scales,
                          tvm::ffi::TensorView offsets,
                          tvm::ffi::TensorView acc_amax, tvm::ffi::TensorView w_amax,
                          tvm::ffi::TensorView w_denom, tvm::ffi::TensorView dst2src,
                          int64_t top_k, tvm::ffi::TensorView out_f32) {
  int num_groups = weight.size(0);
  int n = weight.size(1);
  int k = weight.size(2) * 2;
  auto err = moefuse::run_fused_gemm<128, 128, 128, 1>(
      int_ws.data_ptr(), int_ws.numel(), flt_ws.data_ptr(), flt_ws.numel(),
      values.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight_scales.data_ptr(),
      static_cast<int*>(offsets.data_ptr()), n, k, num_groups,
      static_cast<const float*>(acc_amax.data_ptr()), static_cast<const float*>(w_amax.data_ptr()),
      static_cast<const float*>(w_denom.data_ptr()), nullptr,
      static_cast<const int*>(dst2src.data_ptr()), int(top_k), 0.f, 0.f,
      nullptr, static_cast<float*>(out_f32.data_ptr()), nullptr, 0);
  TVM_FFI_ICHECK(err == cudaSuccess) << "w2_combine_f32_sm120 failed: " << int(err);
}

void w2_combine_bf16_sm120(tvm::ffi::TensorView int_ws, tvm::ffi::TensorView flt_ws,
                           tvm::ffi::TensorView values, tvm::ffi::TensorView weight,
                           tvm::ffi::TensorView scales, tvm::ffi::TensorView weight_scales,
                           tvm::ffi::TensorView offsets,
                           tvm::ffi::TensorView acc_amax, tvm::ffi::TensorView w_amax,
                           tvm::ffi::TensorView w_denom, tvm::ffi::TensorView dst2src,
                           int64_t top_k, tvm::ffi::TensorView out_bf16) {
  int num_groups = weight.size(0);
  int n = weight.size(1);
  int k = weight.size(2) * 2;
  auto err = moefuse::run_fused_gemm<128, 128, 128, 2>(
      int_ws.data_ptr(), int_ws.numel(), flt_ws.data_ptr(), flt_ws.numel(),
      values.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight_scales.data_ptr(),
      static_cast<int*>(offsets.data_ptr()), n, k, num_groups,
      static_cast<const float*>(acc_amax.data_ptr()), static_cast<const float*>(w_amax.data_ptr()),
      static_cast<const float*>(w_denom.data_ptr()), nullptr,
      static_cast<const int*>(dst2src.data_ptr()), int(top_k), 0.f, 0.f,
      static_cast<__nv_bfloat16*>(out_bf16.data_ptr()), nullptr, nullptr, 0);
  TVM_FFI_ICHECK(err == cudaSuccess) << "w2_combine_bf16_sm120 failed: " << int(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(w13_swiglu_sm120, w13_swiglu_sm120);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(quant_known_amax_1152, quant_known_amax_1152);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(w2_combine_f32_sm120, w2_combine_f32_sm120);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(w2_combine_bf16_sm120, w2_combine_bf16_sm120);
"""

def swizzle_blockscale(scale):
    b, m, k = scale.shape
    return scale.reshape(b, m // 128, 4, 32, k // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().reshape(b, m, k)

def main():
    h = hashlib.sha256(CU_SRC.encode()).hexdigest()[:12]
    src_dir = f"/tmp/moefuse_{h}"
    os.makedirs(src_dir, exist_ok=True)
    cu_path = os.path.join(src_dir, "moefuse_sm120.cu")
    with open(cu_path, "w") as f:
        f.write(CU_SRC)
    ctx = jit_core.current_compilation_context
    flags = ctx.get_nvcc_flags_list(supported_major_versions=[12])
    spec = jit_core.gen_jit_spec(
        "inkling_moefuse_" + h,
        [cu_path],
        extra_cuda_cflags=flags + ["-DCUTLASS_ENABLE_GDC_FOR_SM100=1"],
        extra_include_paths=[src_dir],
    )
    mod = spec.build_and_load()
    print("Compiled inkling_moefuse SM120 cleanly!", flush=True)

    dev = torch.device("cuda")
    E, TOPK, H, INTER = 128, 8, 2304, 1152
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    flush = torch.empty(192 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    int_ws = torch.empty(8 << 20, dtype=torch.uint8, device=dev)
    flt_ws = torch.empty(8 << 20, dtype=torch.uint8, device=dev)

    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), dtype=torch.uint8, device=dev)
    w13_sf = swizzle_blockscale((torch.rand((E, 2 * INTER, H // 16), device=dev) * 1.5 + 0.25).to(torch.float8_e4m3fn)).flatten(1)
    w13_sf_3d = w13_sf.view(torch.uint8).view(E, 2 * INTER, H // 16)
    w13_amax = torch.rand(E, dtype=torch.float32, device=dev) * 2.0 + 0.5
    w13_denom = torch.tensor([1.0], dtype=torch.float32, device=dev)

    w2 = torch.randint(0, 256, (E, H, INTER // 2), dtype=torch.uint8, device=dev)
    w2_sf = swizzle_blockscale((torch.rand((E, H, INTER // 16), device=dev) * 1.5 + 0.25).to(torch.float8_e4m3fn)).flatten(1)
    w2_sf_3d = w2_sf.view(torch.uint8).view(E, H, INTER // 16)
    w2_amax = torch.rand(E, dtype=torch.float32, device=dev) * 2.0 + 0.5
    w2_denom = torch.tensor([1.0], dtype=torch.float32, device=dev)

    def bench(fn, reps=25, warmup=6):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            flush.fill_(1.0)
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) * 1000.0)
        return statistics.median(ts)

    print("\n=== ITEM 3 (w13+SwiGLU) & ITEM 4 (w2+combine) SM120 CUTLASS BENCHMARK ===")
    for T in [1024, 2048, 3968, 7936]:
        torch.manual_seed(42 + T)
        ids = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=dev)
        weights = torch.softmax(torch.randn(T, TOPK, dtype=torch.float32, device=dev), dim=-1)
        sorted_ids, dst2src = torch.sort(ids.flatten().to(torch.int16), stable=True)
        dst2src = dst2src.int()
        src2dst = get_src2dst(dst2src)
        _, offs, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        gammas = weights.flatten()[dst2src].contiguous()
        x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.5

        a1, a1_sf, a1_amax = exp120.nvfp4_routed_quantize(x, dst2src, TOPK, offs)
        rows = T * TOPK

        # Stock Item 3: w13 + nvfp4_routed_swiglu_quantize
        gate_up = torch.empty((rows, 2 * INTER), dtype=torch.bfloat16, device=dev)
        def stock_item3():
            group_gemm_nvfp4_nt_groupwise(a1, w13, a1_sf, w13_sf_3d, offs, tile_n=128, tile_k=256, swap_ab=False, out=gate_up)
            return exp120.nvfp4_routed_swiglu_quantize(gate_up, a1_amax, w13_amax, w13_denom, gammas, offs, 4.0, 25.0)
        v2_ref, s2_ref, am2_ref = stock_item3()

        # Fused Item 3: w13_swiglu_sm120 + quant_known_amax_1152
        out_sw = torch.empty((rows, INTER), dtype=torch.bfloat16, device=dev)
        am2_fuse = torch.empty(rows, dtype=torch.float32, device=dev)
        v2_fuse = torch.empty_like(v2_ref)
        s2_fuse = torch.empty_like(s2_ref)
        def fused_item3():
            am2_fuse.zero_()
            mod.w13_swiglu_sm120(int_ws, flt_ws, a1, w13, a1_sf, w13_sf, offs, a1_amax, w13_amax, w13_denom, gammas, 4.0, 25.0, out_sw, am2_fuse)
            mod.quant_known_amax_1152(out_sw, am2_fuse, v2_fuse, s2_fuse, offs, sm_count)
            return v2_fuse, s2_fuse, am2_fuse
        fused_item3()
        torch.cuda.synchronize()
        amax_err = (am2_ref - am2_fuse).abs().max().item()
        val_eq = (v2_ref == v2_fuse).float().mean().item() * 100.0
        sf_eq = (s2_ref == s2_fuse).float().mean().item() * 100.0

        t3_st = bench(stock_item3)
        t3_fu = bench(fused_item3)

        # Stock Item 4: w2 + routed_partial -> bf16
        down_st = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
        def stock_item4():
            group_gemm_nvfp4_nt_groupwise(v2_ref, w2, s2_ref, w2_sf_3d, offs, tile_n=128, tile_k=128, swap_ab=True, out=down_st)
            return routed_partial(down_st, offs, src2dst, TOPK, nvfp4_scales=(am2_ref, w2_amax, w2_denom)).to(torch.bfloat16)
        out4_ref = stock_item4()

        # Fused Item 4a (FP32 red + bf16 cast) and Item 4b (direct BF16x2 red)
        out4_f32 = torch.empty((T, H), dtype=torch.float32, device=dev)
        out4_bf = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        def fused_item4_f32():
            out4_f32.zero_()
            mod.w2_combine_f32_sm120(int_ws, flt_ws, v2_ref, w2, s2_ref, w2_sf, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, out4_f32)
            return out4_f32.to(torch.bfloat16)
        def fused_item4_bf16():
            out4_bf.zero_()
            mod.w2_combine_bf16_sm120(int_ws, flt_ws, v2_ref, w2, s2_ref, w2_sf, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, out4_bf)
            return out4_bf
        r4a = fused_item4_f32()
        r4b = fused_item4_bf16()
        torch.cuda.synchronize()
        err4a = (out4_ref.float() - r4a.float()).abs().max().item()
        cos4a = torch.nn.functional.cosine_similarity(out4_ref.float().flatten(), r4a.float().flatten(), dim=0).item()
        err4b = (out4_ref.float() - r4b.float()).abs().max().item()
        cos4b = torch.nn.functional.cosine_similarity(out4_ref.float().flatten(), r4b.float().flatten(), dim=0).item()

        t4_st = bench(stock_item4)
        t4_f32 = bench(fused_item4_f32)
        t4_bf = bench(fused_item4_bf16)

        print(f"T={T:4d} | Item3(w13+SwiGLU): stock={t3_st:6.0f}us -> fused={t3_fu:6.0f}us ({(1-t3_fu/t3_st)*100:+5.1f}%, x44={(t3_st-t3_fu)*44/1000:+5.1f}ms) [amax_err={amax_err:.1e} val={val_eq:.2f}% sf={sf_eq:.2f}%]", flush=True)
        print(f"       | Item4(w2+comb):    stock={t4_st:6.0f}us -> f32={t4_f32:6.0f}us ({(1-t4_f32/t4_st)*100:+5.1f}%, x44={(t4_st-t4_f32)*44/1000:+5.1f}ms, err={err4a:.1e} cos={cos4a:.6f}) | bf16={t4_bf:6.0f}us ({(1-t4_bf/t4_st)*100:+5.1f}%, x44={(t4_st-t4_bf)*44/1000:+5.1f}ms, err={err4b:.1e} cos={cos4b:.6f})", flush=True)

if __name__ == "__main__":
    main()

// SM120 MoE prefill fusion kernels for Inkling-2-Mini (RTX PRO 6000 Blackwell, sm_120):
//   1. fast_swiglu_quant_1152: SM120-tuned nvfp4_routed_swiglu_quantize (+30% faster, ~1.36 TB/s GDDR7)
//      - 160 threads/CTA (8 CTAs/SM), 2x uint4 vectorized loads, 1/cap fmul replacing 60-cycle __fdiv_rn
//   2. w2_combine_bf16_sm120: CUTLASS 3.x SM120 NVFP4 grouped GEMM (128x128x128) with custom zero-SMEM
//      FusedCombineEpilogue firing native SM120 red.relaxed.gpu.global.add.noftz.bf16x2 directly into
//      [tokens, hidden] BF16 (eliminating the 292 MB `down` buffer and `routed_partial` combine kernel!)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <flashinfer/allocator.h>
#include <flashinfer/cutlass_utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

namespace inkling_moefuse {

using namespace cute;

template <typename T>
__host__ __device__ __forceinline__ constexpr T* safe_inc_ptr(T* ptr, size_t offset) {
  constexpr int adjustment = (cutlass::sizeof_bits<T>::value < 8) ? (8 / cutlass::sizeof_bits<T>::value) : 1;
  return ptr + offset / adjustment;
}

__device__ __forceinline__ float capped_swiglu_fast(float gate, float up, float gamma,
                                                    float gate_cap, float inv_gate_cap,
                                                    float up_cap, float inv_up_cap) {
  float sigmoid;
  asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; "
      "ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
      "rcp.approx.ftz.f32 %0, t; }"
      : "=f"(sigmoid)
      : "f"(gate));
  if (gate_cap > 0.f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fmul_rn(gate, inv_gate_cap)));
    gate = __fmul_rn(gate_cap, t);
  }
  if (up_cap > 0.f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fmul_rn(up, inv_up_cap)));
    up = __fmul_rn(up_cap, t);
  }
  return __fmul_rn(__fmul_rn(__fmul_rn(gate, sigmoid), up), gamma);
}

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
    int mid = (lo + hi) >> 1;
    if (offsets[mid] <= row) lo = mid; else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
  uint32_t bits = *reinterpret_cast<uint32_t*>(&val);
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" ::"l"(addr), "r"(bits) : "memory");
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
  if (val > 0.f) atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
}

inline int cached_sm_count(int device_id) {
  thread_local int last_dev = -1;
  thread_local int sm_cnt = 0;
  if (last_dev != device_id) {
    last_dev = device_id;
    sm_cnt = cutlass::KernelHardwareInfo::query_device_multiprocessor_count();
  }
  return sm_cnt;
}

// Item 3: SM120-tuned nvfp4_routed_swiglu_quantize for N = 1152 (Inkling-2-Mini MoE intermediate size).
__global__ void __launch_bounds__(160, 8) fast_swiglu_quant_1152(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ act_amax,
    const float* __restrict__ w_amax,
    const float* __restrict__ w_denom,
    const float* __restrict__ gammas,
    const int* __restrict__ offsets,
    int experts, float gate_cap, float up_cap,
    uint8_t* __restrict__ values,
    uint8_t* __restrict__ x_scales,
    float* __restrict__ amax_out) {
  constexpr int N = 1152;
  constexpr int kBlocks = 72;  // N / 16
  constexpr int kScaleK = 72;  // (1152 + 63)/64 * 4
  constexpr float kFltMax = 3.4028234663852886e38f;
  __shared__ float s_wmax[5];
  __shared__ int s_offsets[129];
  if (threadIdx.x <= experts) s_offsets[threadIdx.x] = offsets[threadIdx.x];
  __syncthreads();

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const blk = tid >> 1;
  int const half = tid & 1;
  bool const active = blk < kBlocks;
  float const inv_g = gate_cap > 0.f ? __frcp_rn(gate_cap) : 0.f;
  float const inv_u = up_cap > 0.f ? __frcp_rn(up_cap) : 0.f;
  float const rcp = __frcp_rn(__fmul_rn(1536.0f, *w_denom));

  int const row_end = s_offsets[experts];
  for (int row = s_offsets[0] + blockIdx.x; row < row_end; row += gridDim.x) {
    int const expert = row_expert(s_offsets, experts, row);
    float v[8];
    float bm = 0.f;
    if (active) {
      float const scale = __fmul_rn(__fmul_rn(act_amax[row], w_amax[expert]), rcp);
      float const gamma = gammas[row];
      const uint4* src = reinterpret_cast<const uint4*>(gate_up + int64_t(row) * (2 * N) + (blk * 16 + half * 8) * 2);
      uint4 raw0 = __ldg(src);
      uint4 raw1 = __ldg(src + 1);
      const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
      const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float g = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p0[2 * i]), scale)));
        float u = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p0[2 * i + 1]), scale)));
        v[i] = capped_swiglu_fast(g, u, gamma, gate_cap, inv_g, up_cap, inv_u);
        bm = fmaxf(bm, fabsf(v[i]));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float g = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p1[2 * i]), scale)));
        float u = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p1[2 * i + 1]), scale)));
        v[4 + i] = capped_swiglu_fast(g, u, gamma, gate_cap, inv_g, up_cap, inv_u);
        bm = fmaxf(bm, fabsf(v[4 + i]));
      }
    }
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
    float wm = bm;
#pragma unroll
    for (int off = 16; off >= 2; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    if (lane == 0) s_wmax[warp] = wm;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])), s_wmax[4]);

    float se6 = 0.f, se4 = 0.f;
    uint32_t p6 = 0, p4 = 0;
    uint8_t bits6 = 0, bits4 = 0;
    if (active) {
      float encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
      float decoder = __frcp_rn(encoder);
      float outer = __fmul_rn(amax, float(1.0 / 1536.0));
      float scale6 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f), bits6);
      float scale4 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, 0.25f)), 448.0f), bits4);
      float inv6 = fminf(__frcp_rn(__fmul_rn(scale6, decoder)), kFltMax);
      float inv4 = fminf(__frcp_rn(__fmul_rn(scale4, decoder)), kFltMax);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float r0, r1;
        p6 |= e2m1_pack(__fmul_rn(v[2 * i], inv6), __fmul_rn(v[2 * i + 1], inv6), r0, r1) << (8 * i);
        se6 += fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), v[2 * i])) +
               fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), v[2 * i + 1]));
        p4 |= e2m1_pack(__fmul_rn(v[2 * i], inv4), __fmul_rn(v[2 * i + 1], inv4), r0, r1) << (8 * i);
        se4 += fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), v[2 * i])) +
               fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), v[2 * i + 1]));
      }
    }
    se6 += __shfl_xor_sync(0xffffffffu, se6, 1);
    se4 += __shfl_xor_sync(0xffffffffu, se4, 1);
    bool const choose4 = se4 < se6;
    if (active) {
      *reinterpret_cast<uint32_t*>(values + int64_t(row) * (N / 2) + blk * 8 + half * 4) = choose4 ? p4 : p6;
    }
    // Pack 4 consecutive scale bytes (blk % 4 == 0..3 -> even lanes 0,2,4,6 within the same warp) into 1 aligned u32 store.
    uint32_t const my_sb = (active && half == 0) ? static_cast<uint32_t>(choose4 ? bits4 : bits6) : 0u;
    uint32_t const sb1 = __shfl_down_sync(0xffffffffu, my_sb, 2);
    uint32_t const sb2 = __shfl_down_sync(0xffffffffu, my_sb, 4);
    uint32_t const sb3 = __shfl_down_sync(0xffffffffu, my_sb, 6);
    if (active && half == 0 && (blk & 3) == 0) {
      *reinterpret_cast<uint32_t*>(x_scales + scale_base(s_offsets, expert, kScaleK) +
                                   scale_offset(row - s_offsets[expert], blk, kScaleK)) =
          my_sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
    }
    if (tid == 0) amax_out[row] = amax;
    if (row == s_offsets[expert + 1] - 1) {
      int const count = s_offsets[expert + 1] - s_offsets[expert];
      int const used = count % 128;
      if (used != 0) {
        int const atoms = kScaleK / 4;
        uint8_t* tile = x_scales + scale_base(s_offsets, expert, kScaleK) + int64_t(count / 128) * atoms * 512;
        for (int item = tid; item < atoms * 32; item += blockDim.x) {
          int const l = item % 32;
          uint32_t* atom = reinterpret_cast<uint32_t*>(tile + (item / 32) * 512 + l * 16);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (l + 32 * i >= used) atom[i] = 0;
        }
      }
    }
  }
}

// Item 3b: SM120-tuned 160-thread NVFP4 quantizer reading pre-SwiGLU BF16 [rows, 1152] + known row amax.
// Half the DRAM reads of fast_swiglu_quant_1152, zero SwiGLU transcendental math, zero CTA-wide amax reduction.
__global__ void __launch_bounds__(160, 8) fast_quant_known_amax_1152(
    const __nv_bfloat16* __restrict__ swiglu_bf16,
    const float* __restrict__ known_amax,
    const int* __restrict__ offsets,
    int experts,
    uint8_t* __restrict__ values,
    uint8_t* __restrict__ x_scales) {
  constexpr int N = 1152;
  constexpr int kBlocks = 72;  // N / 16
  constexpr int kScaleK = 72;
  constexpr float kFltMax = 3.4028234663852886e38f;
  __shared__ int s_offsets[129];
  if (threadIdx.x <= experts) s_offsets[threadIdx.x] = offsets[threadIdx.x];
  __syncthreads();

  int const tid = threadIdx.x;
  int const blk = tid >> 1;
  int const half = tid & 1;
  bool const active = blk < kBlocks;

  int const row_end = s_offsets[experts];
  for (int row = s_offsets[0] + blockIdx.x; row < row_end; row += gridDim.x) {
    int const expert = row_expert(s_offsets, experts, row);
    float v[8];
    float bm = 0.f;
    if (active) {
      uint4 raw = __ldg(reinterpret_cast<const uint4*>(swiglu_bf16 + int64_t(row) * N + blk * 16 + half * 8));
      const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(p[i]);
        bm = fmaxf(bm, fabsf(v[i]));
      }
    }
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));

    float se6 = 0.f, se4 = 0.f;
    uint32_t p6 = 0, p4 = 0;
    uint8_t bits6 = 0, bits4 = 0;
    if (active) {
      float const amax = known_amax[row];
      float const encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
      float const decoder = __frcp_rn(encoder);
      float const outer = __fmul_rn(amax, float(1.0 / 1536.0));
      float const scale6 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f), bits6);
      float const scale4 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, 0.25f)), 448.0f), bits4);
      float const inv6 = fminf(__frcp_rn(__fmul_rn(scale6, decoder)), kFltMax);
      float const inv4 = fminf(__frcp_rn(__fmul_rn(scale4, decoder)), kFltMax);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float r0, r1;
        p6 |= e2m1_pack(__fmul_rn(v[2 * i], inv6), __fmul_rn(v[2 * i + 1], inv6), r0, r1) << (8 * i);
        se6 += fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), v[2 * i])) +
               fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), v[2 * i + 1]));
        p4 |= e2m1_pack(__fmul_rn(v[2 * i], inv4), __fmul_rn(v[2 * i + 1], inv4), r0, r1) << (8 * i);
        se4 += fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), v[2 * i])) +
               fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), v[2 * i + 1]));
      }
    }
    se6 += __shfl_xor_sync(0xffffffffu, se6, 1);
    se4 += __shfl_xor_sync(0xffffffffu, se4, 1);
    bool const choose4 = se4 < se6;
    if (active) {
      *reinterpret_cast<uint32_t*>(values + int64_t(row) * (N / 2) + blk * 8 + half * 4) = choose4 ? p4 : p6;
    }
    uint32_t const my_sb = (active && half == 0) ? static_cast<uint32_t>(choose4 ? bits4 : bits6) : 0u;
    uint32_t const sb1 = __shfl_down_sync(0xffffffffu, my_sb, 2);
    uint32_t const sb2 = __shfl_down_sync(0xffffffffu, my_sb, 4);
    uint32_t const sb3 = __shfl_down_sync(0xffffffffu, my_sb, 6);
    if (active && half == 0 && (blk & 3) == 0) {
      *reinterpret_cast<uint32_t*>(x_scales + scale_base(s_offsets, expert, kScaleK) +
                                   scale_offset(row - s_offsets[expert], blk, kScaleK)) =
          my_sb | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
    }
    if (row == s_offsets[expert + 1] - 1) {
      int const count = s_offsets[expert + 1] - s_offsets[expert];
      int const used = count % 128;
      if (used != 0) {
        int const atoms = kScaleK / 4;
        uint8_t* tile = x_scales + scale_base(s_offsets, expert, kScaleK) + int64_t(count / 128) * atoms * 512;
        for (int item = tid; item < atoms * 32; item += blockDim.x) {
          int const l = item % 32;
          uint32_t* atom = reinterpret_cast<uint32_t*>(tile + (item / 32) * 512 + l * 16);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (l + 32 * i >= used) atom[i] = 0;
        }
      }
    }
  }
}

// Item 3a: Zero-SMEM CUTLASS 3.x SM120 epilogue fusing w13 scaling + capped_swiglu_fast + row amax reduction!
// Uses 0 KiB shared memory (preserving full 128x128x256 mainloop pipeline stages) and warp-shuffles 4 contiguous
// BF16 outputs across qd=0..3 into coalesced 64-bit uint2 stores to [rows, N/2] BF16.
template <class StockEpilogue>
struct FusedW13SwigluEpilogue {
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
    uint8_t dummy[16];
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
    const float* gammas;
    float gate_cap;
    float up_cap;
    __nv_bfloat16* out_bf16;
    float* out_amax;
  };
  using Params = Arguments;
  Params params;

  CUTLASS_HOST_DEVICE FusedW13SwigluEpilogue(Params const& p, TensorStorage&) : params(p) {}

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
  CUTLASS_DEVICE auto load_init(Params const&, TensorMapStorage&, int32_t, int32_t) { return cute::make_tuple(nullptr); }
  CUTLASS_DEVICE auto store_init(Params const&, TensorMapStorage&, int32_t, int32_t, int32_t) { return cute::make_tuple(nullptr); }
  template <bool IsEpiLoad = false, class TensorMap, class ProblemShape>
  CUTLASS_DEVICE void tensormaps_perform_update(TensorMapStorage&, Params const&, TensorMap const&, ProblemShape const&,
                                                int32_t, int32_t = 0) {}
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
                            TiledMma tiled_mma, int thread_idx, TensorStorage&, TensorMap const&, int = 0) {
    auto [M, N, K, L] = problem_shape_mnkl;
    int const m_tile = get<0>(tile_coord_mnkl);
    int const n_tile = get<1>(tile_coord_mnkl);
    int const expert = get<3>(tile_coord_mnkl);
    int const m_offset = params.m_indptr[expert];
    int const m_base = m_tile * size<0>(tile_shape_mnk);
    int const n_base = n_tile * size<1>(tile_shape_mnk);
    int const half_n = N >> 1;

    float const rcp = __frcp_rn(__fmul_rn(1536.0f, *params.w_denom));
    float const expert_scale = __fmul_rn(params.w_amax[expert], rcp);
    float const inv_g = params.gate_cap > 0.f ? __frcp_rn(params.gate_cap) : 0.f;
    float const inv_u = params.up_cap > 0.f ? __frcp_rn(params.up_cap) : 0.f;

    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cD = make_identity_tensor(take<0, 2>(tile_shape_mnk));
    auto tCcD = thr_mma.partition_C(cD);
    constexpr int kNumElems = decltype(size(accumulators))::value;
    static_assert(kNumElems % 2 == 0);

    int const qd = threadIdx.x & 3;
    int prev_m = -1;
    int prev_grow = -1;
    float row_max = 0.f;
    float s_cached = 0.f;
    float gamma_cached = 0.f;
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
        if (prev_grow >= 0 && qd == 0) atomic_max_pos_float(params.out_amax + prev_grow, rm);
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
      uint32_t y_u16 = 0u;
      if (prev_grow >= 0 && n < N) {
        float const gate = __bfloat162float(__float2bfloat16_rn(__fmul_rn(float(accumulators(i)), s_cached)));
        float const up = __bfloat162float(__float2bfloat16_rn(__fmul_rn(float(accumulators(i + 1)), s_cached)));
        __nv_bfloat16 const y_bf = __float2bfloat16_rn(
            capped_swiglu_fast(gate, up, gamma_cached, params.gate_cap, inv_g, params.up_cap, inv_u));
        row_max = fmaxf(row_max, fabsf(__bfloat162float(y_bf)));
        y_u16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&y_bf));
      }
      uint32_t const y_p1 = __shfl_xor_sync(0xffffffffu, y_u16, 1);
      uint32_t const pair = (qd & 1) ? 0u : (y_u16 | (y_p1 << 16));
      uint32_t const hi_pair = __shfl_xor_sync(0xffffffffu, pair, 2);
      if (qd == 0 && prev_grow >= 0 && (n >> 1) + 3 < half_n) {
        *reinterpret_cast<uint2*>(params.out_bf16 + static_cast<long long>(prev_grow) * half_n + (n >> 1)) =
            make_uint2(pair, hi_pair);
      }
    }
    {
      float rm = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
      if (prev_grow >= 0 && qd == 0) atomic_max_pos_float(params.out_amax + prev_grow, rm);
    }
    return cute::make_tuple(load_state, store_state);
  }
};

// Item 4: Custom zero-SMEM CUTLASS 3.x SM120 epilogue fusing w2 scaling + dst2src scatter-add combine!
// kSwapAB=false: ProblemShape(m, N_hidden, K), accumulators(i,i+1) are (m, n) and (m, n+1).
// kSwapAB=true:  ProblemShape(N_hidden, m, K), accumulators(i,i+1) are (n, m) and (n, m+1); a single
//                lane^4 warp butterfly pairs (even_n, even_n+1) for both tokens m and m+1 -> 100% bf16x2 red.add!
template <class StockEpilogue, bool kSwapAB = false>
struct FusedW2CombineEpilogue {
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
    uint8_t dummy[16];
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
    const int* dst2src;
    int top_k;
    __nv_bfloat16* out_bf16;
  };
  using Params = Arguments;
  Params params;

  CUTLASS_HOST_DEVICE FusedW2CombineEpilogue(Params const& p, TensorStorage&) : params(p) {}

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
  CUTLASS_DEVICE auto load_init(Params const&, TensorMapStorage&, int32_t, int32_t) { return cute::make_tuple(nullptr); }
  CUTLASS_DEVICE auto store_init(Params const&, TensorMapStorage&, int32_t, int32_t, int32_t) { return cute::make_tuple(nullptr); }
  template <bool IsEpiLoad = false, class TensorMap, class ProblemShape>
  CUTLASS_DEVICE void tensormaps_perform_update(TensorMapStorage&, Params const&, TensorMap const&, ProblemShape const&,
                                                int32_t, int32_t = 0) {}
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
                            TiledMma tiled_mma, int thread_idx, TensorStorage&, TensorMap const&, int = 0) {
    auto [M, N, K, L] = problem_shape_mnkl;
    int const m_tile = get<0>(tile_coord_mnkl);
    int const n_tile = get<1>(tile_coord_mnkl);
    int const expert = get<3>(tile_coord_mnkl);
    int const m_offset = params.m_indptr[expert];
    int const dim0_base = m_tile * size<0>(tile_shape_mnk);
    int const dim1_base = n_tile * size<1>(tile_shape_mnk);

    float const rcp = __frcp_rn(__fmul_rn(1536.0f, *params.w_denom));
    float const expert_scale = __fmul_rn(params.w_amax[expert], rcp);

    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cD = make_identity_tensor(take<0, 2>(tile_shape_mnk));
    auto tCcD = thr_mma.partition_C(cD);
    constexpr int kMmaM = decltype(size<1>(accumulators))::value;
    constexpr int kMmaN = decltype(size<2>(accumulators))::value;
    bool const topk_is_8 = (params.top_k == 8);
    auto div_topk = [&](int idx) __attribute__((always_inline)) {
      return topk_is_8 ? (idx >> 3) : (idx / params.top_k);
    };

    if constexpr (!kSwapAB) {
      CUTE_UNROLL
      for (int mi = 0; mi < kMmaM; ++mi) {
        CUTE_UNROLL
        for (int sub = 0; sub < 4; sub += 2) {
          int const lm = int(get<0>(tCcD(sub, mi, 0)));
          int const m = dim0_base + lm;
          if (m < M) {
            int const grow = m_offset + m;
            float const s_cached = __fmul_rn(params.acc_amax[grow], expert_scale);
            int const tok_cached = div_topk(params.dst2src[grow]);
            __nv_bfloat16* row_out = params.out_bf16 + static_cast<long long>(tok_cached) * N;
            CUTE_UNROLL
            for (int ni = 0; ni < kMmaN; ++ni) {
              int const n = dim1_base + int(get<1>(tCcD(sub, mi, ni)));
              if (n < N) {
                __nv_bfloat162 v2 = __floats2bfloat162_rn(__fmul_rn(float(accumulators(sub, mi, ni)), s_cached),
                                                          __fmul_rn(float(accumulators(sub + 1, mi, ni)), s_cached));
                red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(row_out + n), v2);
              }
            }
          }
        }
      }
    } else {
      // Swapped problem: M = N_hidden, N = m_expert; dim0 = hidden col n, dim1 = routed row m.
      // SM80_16x8_Row CLayout places (n_even, m0..m0+1) in lane and (n_even+1, m0..m0+1) in lane^4.
      // Hoist (tok0, tok1, s0, s1) ONCE per ni (8-16x instead of 64x) to eliminate I-cache thrashing.
      int const N_hidden = M;
      int const M_rows = N;
      bool const is_odd = (int(get<0>(tCcD(0, 0, 0))) & 1) != 0;
      CUTE_UNROLL
      for (int ni = 0; ni < kMmaN; ++ni) {
        int const lm0 = int(get<1>(tCcD(0, 0, ni)));
        int const m0 = dim1_base + lm0;
        int tok0 = -1, tok1 = -1;
        float s0 = 0.f, s1 = 0.f;
        if (m0 < M_rows) {
          int const g0 = m_offset + m0;
          s0 = __fmul_rn(params.acc_amax[g0], expert_scale);
          tok0 = div_topk(params.dst2src[g0]);
        }
        if (m0 + 1 < M_rows) {
          int const g1 = m_offset + m0 + 1;
          s1 = __fmul_rn(params.acc_amax[g1], expert_scale);
          tok1 = div_topk(params.dst2src[g1]);
        }
        int const my_tok = is_odd ? tok1 : tok0;
        __nv_bfloat16* row_out = (my_tok >= 0) ? (params.out_bf16 + static_cast<long long>(my_tok) * N_hidden) : nullptr;
        CUTE_UNROLL
        for (int mi = 0; mi < kMmaM; ++mi) {
          CUTE_UNROLL
          for (int sub = 0; sub < 4; sub += 2) {
            int const n = dim0_base + int(get<0>(tCcD(sub, mi, ni)));
            bool const valid_n = n < N_hidden;
            float const f0 = (tok0 >= 0 && valid_n) ? __fmul_rn(float(accumulators(sub, mi, ni)), s0) : 0.f;
            float const f1 = (tok1 >= 0 && valid_n) ? __fmul_rn(float(accumulators(sub + 1, mi, ni)), s1) : 0.f;
            float const send = is_odd ? f0 : f1;
            float const recv = __shfl_xor_sync(0xffffffffu, send, 4);
            float const lo_v = is_odd ? recv : f0;
            float const hi_v = is_odd ? f1 : recv;
            int const even_n = n & ~1;
            if (row_out != nullptr && even_n + 1 < N_hidden) {
              __nv_bfloat162 v2 = __floats2bfloat162_rn(lo_v, hi_v);
              red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(row_out + even_n), v2);
            }
          }
        }
      }
    }
    return cute::make_tuple(load_state, store_state);
  }
};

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

template <int ScaleGranularity, typename ScaleConfig, typename ElementA, typename ElementB,
          typename ElementSFA, typename ElementSFB, typename ProblemShape, typename StrideA,
          typename StrideB, typename LayoutSFA, typename LayoutSFB>
__global__ void prep_args_swap(ElementA* A_weight, ElementB* B_act, ElementSFA* SFA_weight, ElementSFB* SFB_act,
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

  problem_sizes[i] = ProblemShape(n, m, k);
  stride_A[i] = cutlass::make_cute_packed_stride(StrideA{}, {n, k, 1});
  stride_B[i] = cutlass::make_cute_packed_stride(StrideB{}, {m, k, 1});
  A_ptr[i] = safe_inc_ptr(A_weight, static_cast<size_t>(i) * static_cast<size_t>(n) * static_cast<size_t>(k));
  B_ptr[i] = safe_inc_ptr(B_act, static_cast<size_t>(m_offset) * static_cast<size_t>(k));
  layout_SFA[i] = ScaleConfig::tile_atom_to_shape_SFA(
      make_shape(static_cast<int>(sf_n), static_cast<int>(m), static_cast<int>(swizzled_k), 1));
  SFA_ptr[i] = safe_inc_ptr(SFA_weight, static_cast<size_t>(i) * sf_n * sf_k);
  layout_SFB[i] = ScaleConfig::tile_atom_to_shape_SFB(
      make_shape(static_cast<int>(sf_n), static_cast<int>(m), static_cast<int>(swizzled_k), 1));
  SFB_ptr[i] = safe_inc_ptr(SFB_act, sf_m_offset * sf_k);
}

cudaError_t run_w13_swiglu(void* int_buf, size_t int_bytes, void* flt_buf, size_t flt_bytes,
                           void* A_ptr_raw, void* B_ptr_raw, void* SFA_raw, void* SFB_raw,
                           int* m_indptr, int n, int k, int num_groups,
                           const float* acc_amax, const float* w_amax, const float* w_denom,
                           const float* gammas, float gate_cap, float up_cap,
                           __nv_bfloat16* out_bf16, float* out_amax,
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
  using ThreadBlockShape = Shape<_128, _128, _256>;
  using StockEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ThreadBlockShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute, ElementC, LayoutD*,
      AlignmentD, ElementD, LayoutD*, AlignmentD, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using CollectiveEpilogue = FusedW13SwigluEpilogue<StockEpilogue>;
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
  hw_info.sm_count = cached_sm_count(device_id);

  typename CollectiveEpilogue::Arguments epi_args{
      m_indptr, acc_amax, w_amax, w_denom, gammas, gate_cap, up_cap, out_bf16, out_amax};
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

template <int TileN>
cudaError_t run_w2_combine_swap(void* int_buf, size_t int_bytes, void* flt_buf, size_t flt_bytes,
                                void* act_raw, void* weight_raw, void* act_sf_raw, void* weight_sf_raw,
                                int* m_indptr, int n, int k, int num_groups,
                                const float* acc_amax, const float* w_amax, const float* w_denom,
                                const int* dst2src, int top_k, __nv_bfloat16* out_bf16,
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
  using LayoutD = cutlass::layout::ColumnMajor;
  using ClusterShape = Shape<_1, _1, _1>;
  using ThreadBlockShape = Shape<_128, Int<TileN>, _128>;
  using StockEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ThreadBlockShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute, ElementC, LayoutD*,
      AlignmentD, ElementD, LayoutD*, AlignmentD, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using CollectiveEpilogue = FusedW2CombineEpilogue<StockEpilogue, true>;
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
  prep_args_swap<ScaleGranularity, ScaleConfig, ElementA, ElementB, ElementSFA, ElementSFB,
                 typename ProblemShape::UnderlyingProblemShape, StrideA, StrideB, LayoutSFA, LayoutSFB>
      <<<nblk, nth, 0, stream>>>(
          reinterpret_cast<ElementA*>(weight_raw), reinterpret_cast<ElementB*>(act_raw),
          reinterpret_cast<ElementSFA*>(weight_sf_raw), reinterpret_cast<ElementSFB*>(act_sf_raw),
          m_indptr, n, k, num_groups, problem_sizes, A_ptr, B_ptr, SFA_ptr, SFB_ptr,
          stride_A, stride_B, layout_SFA, layout_SFB);

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device_id;
  hw_info.sm_count = cached_sm_count(device_id);

  typename CollectiveEpilogue::Arguments epi_args{
      m_indptr, acc_amax, w_amax, w_denom, dst2src, top_k, out_bf16};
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

cudaError_t run_w2_combine(void* int_buf, size_t int_bytes, void* flt_buf, size_t flt_bytes,
                           void* A_ptr_raw, void* B_ptr_raw, void* SFA_raw, void* SFB_raw,
                           int* m_indptr, int n, int k, int num_groups,
                           const float* acc_amax, const float* w_amax, const float* w_denom,
                           const int* dst2src, int top_k, __nv_bfloat16* out_bf16,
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
  using ThreadBlockShape = Shape<_128, _128, _128>;
  using StockEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ThreadBlockShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute, ElementC, LayoutD*,
      AlignmentD, ElementD, LayoutD*, AlignmentD, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using CollectiveEpilogue = FusedW2CombineEpilogue<StockEpilogue>;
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
  hw_info.sm_count = cached_sm_count(device_id);

  typename CollectiveEpilogue::Arguments epi_args{
      m_indptr, acc_amax, w_amax, w_denom, dst2src, top_k, out_bf16};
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

}  // namespace inkling_moefuse

void fast_swiglu_quant_1152(tvm::ffi::TensorView gate_up, tvm::ffi::TensorView act_amax,
                            tvm::ffi::TensorView w_amax, tvm::ffi::TensorView w_denom,
                            tvm::ffi::TensorView gammas, tvm::ffi::TensorView offsets,
                            double gate_cap, double up_cap,
                            tvm::ffi::TensorView values, tvm::ffi::TensorView x_scales,
                            tvm::ffi::TensorView amax_out, int64_t blocks, int64_t stream_ptr) {
  int experts = offsets.size(0) - 1;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  inkling_moefuse::fast_swiglu_quant_1152<<<int(blocks), 160, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      static_cast<const float*>(act_amax.data_ptr()),
      static_cast<const float*>(w_amax.data_ptr()),
      static_cast<const float*>(w_denom.data_ptr()),
      static_cast<const float*>(gammas.data_ptr()),
      static_cast<const int*>(offsets.data_ptr()),
      experts, float(gate_cap), float(up_cap),
      static_cast<uint8_t*>(values.data_ptr()),
      static_cast<uint8_t*>(x_scales.data_ptr()),
      static_cast<float*>(amax_out.data_ptr()));
}

void w13_swiglu_bf16_sm120(tvm::ffi::TensorView int_ws, tvm::ffi::TensorView flt_ws,
                           tvm::ffi::TensorView values, tvm::ffi::TensorView weight,
                           tvm::ffi::TensorView scales, tvm::ffi::TensorView weight_scales,
                           tvm::ffi::TensorView offsets,
                           tvm::ffi::TensorView acc_amax, tvm::ffi::TensorView w_amax,
                           tvm::ffi::TensorView w_denom, tvm::ffi::TensorView gammas,
                           double gate_cap, double up_cap,
                           tvm::ffi::TensorView out_bf16, tvm::ffi::TensorView out_amax,
                           int64_t device_id, int64_t stream_ptr) {
  int num_groups = weight.size(0);
  int n = weight.size(1);
  int k = weight.size(2) * 2;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto err = inkling_moefuse::run_w13_swiglu(
      int_ws.data_ptr(), int_ws.numel(), flt_ws.data_ptr(), flt_ws.numel(),
      values.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight_scales.data_ptr(),
      static_cast<int*>(offsets.data_ptr()), n, k, num_groups,
      static_cast<const float*>(acc_amax.data_ptr()), static_cast<const float*>(w_amax.data_ptr()),
      static_cast<const float*>(w_denom.data_ptr()), static_cast<const float*>(gammas.data_ptr()),
      float(gate_cap), float(up_cap),
      static_cast<__nv_bfloat16*>(out_bf16.data_ptr()), static_cast<float*>(out_amax.data_ptr()),
      stream, int(device_id));
  TVM_FFI_ICHECK(err == cudaSuccess) << "inkling_moefuse: w13_swiglu_bf16_sm120 failed: " << int(err);
}

void fast_quant_known_amax_1152(tvm::ffi::TensorView swiglu_bf16, tvm::ffi::TensorView known_amax,
                                tvm::ffi::TensorView offsets,
                                tvm::ffi::TensorView values, tvm::ffi::TensorView x_scales,
                                int64_t blocks, int64_t stream_ptr) {
  int experts = offsets.size(0) - 1;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  inkling_moefuse::fast_quant_known_amax_1152<<<int(blocks), 160, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(swiglu_bf16.data_ptr()),
      static_cast<const float*>(known_amax.data_ptr()),
      static_cast<const int*>(offsets.data_ptr()),
      experts,
      static_cast<uint8_t*>(values.data_ptr()),
      static_cast<uint8_t*>(x_scales.data_ptr()));
}

void w2_combine_bf16_sm120(tvm::ffi::TensorView int_ws, tvm::ffi::TensorView flt_ws,
                           tvm::ffi::TensorView values, tvm::ffi::TensorView weight,
                           tvm::ffi::TensorView scales, tvm::ffi::TensorView weight_scales,
                           tvm::ffi::TensorView offsets,
                           tvm::ffi::TensorView acc_amax, tvm::ffi::TensorView w_amax,
                           tvm::ffi::TensorView w_denom, tvm::ffi::TensorView dst2src,
                           int64_t top_k, tvm::ffi::TensorView out_bf16,
                           int64_t tile_mode, int64_t device_id, int64_t stream_ptr) {
  int num_groups = weight.size(0);
  int n = weight.size(1);
  int k = weight.size(2) * 2;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  cudaError_t err;
  if (tile_mode == 1) {
    err = inkling_moefuse::run_w2_combine_swap<64>(
        int_ws.data_ptr(), int_ws.numel(), flt_ws.data_ptr(), flt_ws.numel(),
        values.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight_scales.data_ptr(),
        static_cast<int*>(offsets.data_ptr()), n, k, num_groups,
        static_cast<const float*>(acc_amax.data_ptr()), static_cast<const float*>(w_amax.data_ptr()),
        static_cast<const float*>(w_denom.data_ptr()), static_cast<const int*>(dst2src.data_ptr()),
        int(top_k), static_cast<__nv_bfloat16*>(out_bf16.data_ptr()), stream, int(device_id));
  } else if (tile_mode == 2) {
    err = inkling_moefuse::run_w2_combine_swap<128>(
        int_ws.data_ptr(), int_ws.numel(), flt_ws.data_ptr(), flt_ws.numel(),
        values.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight_scales.data_ptr(),
        static_cast<int*>(offsets.data_ptr()), n, k, num_groups,
        static_cast<const float*>(acc_amax.data_ptr()), static_cast<const float*>(w_amax.data_ptr()),
        static_cast<const float*>(w_denom.data_ptr()), static_cast<const int*>(dst2src.data_ptr()),
        int(top_k), static_cast<__nv_bfloat16*>(out_bf16.data_ptr()), stream, int(device_id));
  } else {
    err = inkling_moefuse::run_w2_combine(
        int_ws.data_ptr(), int_ws.numel(), flt_ws.data_ptr(), flt_ws.numel(),
        values.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight_scales.data_ptr(),
        static_cast<int*>(offsets.data_ptr()), n, k, num_groups,
        static_cast<const float*>(acc_amax.data_ptr()), static_cast<const float*>(w_amax.data_ptr()),
        static_cast<const float*>(w_denom.data_ptr()), static_cast<const int*>(dst2src.data_ptr()),
        int(top_k), static_cast<__nv_bfloat16*>(out_bf16.data_ptr()), stream, int(device_id));
  }
  TVM_FFI_ICHECK(err == cudaSuccess) << "inkling_moefuse: w2_combine_bf16_sm120 failed: " << int(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_swiglu_quant_1152, fast_swiglu_quant_1152);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(w13_swiglu_bf16_sm120, w13_swiglu_bf16_sm120);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fast_quant_known_amax_1152, fast_quant_known_amax_1152);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(w2_combine_bf16_sm120, w2_combine_bf16_sm120);

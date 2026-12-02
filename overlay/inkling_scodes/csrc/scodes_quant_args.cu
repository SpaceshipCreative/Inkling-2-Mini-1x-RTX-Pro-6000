// Fused NVFP4 routed quantization + CUTLASS scodes_group_gemm_args (eliminates 88 1-CTA launches/step).
// Uses the exact same CUTLASS arg types, AlignedAllocator order, and write_scodes_arg_i helper as
// ScodesGroupGemm<TileN, TileK> (zero struct drift, zero extra VRAM, PDL-pipelined).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "scodes_group_gemm.cuh"

namespace inkling_scodes {

namespace {

using DTypeIn = cutlass::float_e2m1_t;
using ElementA = DTypeIn;
using ElementB = DTypeIn;
using ElementSFA = cutlass::float_ue4m3_t;
using ElementSFB = cutlass::float_ue4m3_t;
using ElementD = cutlass::bfloat16_t;
using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::ColumnMajor;
using ClusterShape = Shape<_1, _1, _1>;
using CanonicalTile = Shape<Int<32>, Int<32>, Int<128>>;  // only layout/stride/scale types are used

using CanonicalEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Shape<Int<128>, Int<32>, Int<128>>, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, LayoutD*, 8, ElementD, LayoutD*, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using CanonicalMainloop = typename WithScodes<typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, cutlass::nv_float4_t<ElementA>, LayoutA*, 32,
    cutlass::nv_float4_t<ElementB>, LayoutB*, 32, float, Shape<Int<128>, Int<32>, Int<128>>, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CanonicalEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp>::type;
using CanonicalKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CanonicalMainloop, CanonicalEpilogue, void>;
using CanonicalGemm = cutlass::gemm::device::GemmUniversalAdapter<CanonicalKernel>;
using StrideA = typename CanonicalGemm::GemmKernel::InternalStrideA;
using StrideB = typename CanonicalGemm::GemmKernel::InternalStrideB;
using StrideD = typename CanonicalGemm::GemmKernel::InternalStrideD;
using ScaleConfig = typename CanonicalGemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
using LayoutSFA = typename CanonicalGemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA;
using LayoutSFB = typename CanonicalGemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB;
using UnderlyingProblemShape = typename ProblemShape::UnderlyingProblemShape;
constexpr int kScaleGranularity = CanonicalGemm::GemmKernel::CollectiveMainloop::TiledMma::SFVecSize;
static_assert(kScaleGranularity == 16, "NVFP4 scale granularity must be 16");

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

__device__ __forceinline__ float capped_swiglu_exact(float gate, float up, float gamma, float gate_cap, float up_cap) {
  float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
  if (gate_cap > 0.f) gate = __fmul_rn(gate_cap, tanhf(__fdiv_rn(gate, gate_cap)));
  if (up_cap > 0.f) up = __fmul_rn(up_cap, tanhf(__fdiv_rn(up, up_cap)));
  return __fmul_rn(__fmul_rn(__fmul_rn(gate, sigmoid), up), gamma);
}

// Fused nvfp4_routed_quantize<2304> + scodes_group_gemm_args for w13 (288 threads/CTA = 144 blocks x 2 halves).
__global__ void __launch_bounds__(288, 4) scodes_routed_quant_2304_with_args_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ dst2src,
    int top_k,
    const int* __restrict__ offsets,
    int experts,
    uint8_t* __restrict__ values,
    uint8_t* __restrict__ x_scales,
    float* __restrict__ amax_out,
    // w13 GEMM arg descriptors
    ElementA* w_weight, ElementB* act_b, ElementSFA* w_scales, ElementSFB* act_scales, ElementD* gemm_out,
    int gemm_n, int gemm_k,
    UnderlyingProblemShape* problem_sizes, const ElementA** A_ptr, const ElementB** B_ptr,
    const ElementSFA** SFA_ptr, const ElementSFB** SFB_ptr, ElementD** D_ptr,
    StrideA* stride_A, StrideB* stride_B, StrideD* stride_D,
    LayoutSFA* layout_SFA, LayoutSFB* layout_SFB) {
  constexpr int kN = 2304;
  constexpr int kBlocks = 144;
  constexpr int kScaleK = 144;
  constexpr float kFltMax = 3.4028234663852886e38f;
  __shared__ float s_wmax[9];
  __shared__ int s_offsets[129];

  const int tid = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;");
#endif
  if (tid <= experts) s_offsets[tid] = offsets[tid];
  __syncthreads();

  // CTA 0 writes all 11 CUTLASS w13 arg arrays while offsets are hot in SMEM.
  if (blockIdx.x == 0 && tid < experts) {
    write_scodes_arg_i<kScaleGranularity, ScaleConfig>(
        tid, s_offsets[tid], s_offsets[tid + 1],
        w_weight, act_b, w_scales, act_scales, gemm_out, gemm_n, gemm_k,
        problem_sizes, A_ptr, B_ptr, SFA_ptr, SFB_ptr, D_ptr,
        stride_A, stride_B, stride_D, layout_SFA, layout_SFB);
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int blk = tid >> 1;   // 0..143
  const int half = tid & 1;   // 0..1

  const int row_end = s_offsets[experts];
  for (int row = s_offsets[0] + blockIdx.x; row < row_end; row += gridDim.x) {
    const int expert = row_expert(s_offsets, experts, row);
    const int src_tok = dst2src[row] / top_k;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + int64_t(src_tok) * kN + blk * 16 + half * 8));
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);

    float v[8];
    float bm = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __bfloat162float(p[i]);
      bm = fmaxf(bm, fabsf(v[i]));
    }
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
    float wm = bm;
#pragma unroll
    for (int off = 16; off >= 2; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    if (lane == 0) s_wmax[warp] = wm;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                       fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(fmaxf(s_wmax[6], s_wmax[7]), s_wmax[8])));

    float encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
    float decoder = __frcp_rn(encoder);
    float outer = __fmul_rn(amax, float(1.0 / 1536.0));
    uint8_t bits6 = 0, bits4 = 0;
    float scale6 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f), bits6);
    float scale4 = e4m3_round(fminf(__fmul_rn(bm, __fmul_rn(encoder, 0.25f)), 448.0f), bits4);
    float inv6 = fminf(__frcp_rn(__fmul_rn(scale6, decoder)), kFltMax);
    float inv4 = fminf(__frcp_rn(__fmul_rn(scale4, decoder)), kFltMax);

    float se6 = 0.f, se4 = 0.f;
    uint32_t p6 = 0, p4 = 0;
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
    se6 += __shfl_xor_sync(0xffffffffu, se6, 1);
    se4 += __shfl_xor_sync(0xffffffffu, se4, 1);
    bool choose4 = se4 < se6;
    *reinterpret_cast<uint32_t*>(values + int64_t(row) * (kN / 2) + blk * 8 + half * 4) = choose4 ? p4 : p6;
    if (half == 0) {
      x_scales[scale_base(s_offsets, expert, kScaleK) + scale_offset(row - s_offsets[expert], blk, kScaleK)] =
          choose4 ? bits4 : bits6;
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
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Fused exact nvfp4_routed_swiglu_quantize<1152> + scodes_group_gemm_args for w2 (160 threads/CTA).
__global__ void __launch_bounds__(160, 8) scodes_swiglu_quant_1152_with_args_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ act_amax,
    const float* __restrict__ w_amax,
    const float* __restrict__ w_denom,
    const float* __restrict__ gammas,
    const int* __restrict__ offsets,
    int experts, float gate_cap, float up_cap,
    uint8_t* __restrict__ values,
    uint8_t* __restrict__ x_scales,
    float* __restrict__ amax_out,
    // w2 GEMM arg descriptors
    ElementA* w_weight, ElementB* act_b, ElementSFA* w_scales, ElementSFB* act_scales, ElementD* gemm_out,
    int gemm_n, int gemm_k,
    UnderlyingProblemShape* problem_sizes, const ElementA** A_ptr, const ElementB** B_ptr,
    const ElementSFA** SFA_ptr, const ElementSFB** SFB_ptr, ElementD** D_ptr,
    StrideA* stride_A, StrideB* stride_B, StrideD* stride_D,
    LayoutSFA* layout_SFA, LayoutSFB* layout_SFB) {
  constexpr int kN = 1152;
  constexpr int kBlocks = 72;
  constexpr int kScaleK = 72;
  constexpr float kFltMax = 3.4028234663852886e38f;
  __shared__ float s_wmax[5];
  __shared__ int s_offsets[129];

  const int tid = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;");
#endif
  if (tid <= experts) s_offsets[tid] = offsets[tid];
  __syncthreads();

  if (blockIdx.x == 0 && tid < experts) {
    write_scodes_arg_i<kScaleGranularity, ScaleConfig>(
        tid, s_offsets[tid], s_offsets[tid + 1],
        w_weight, act_b, w_scales, act_scales, gemm_out, gemm_n, gemm_k,
        problem_sizes, A_ptr, B_ptr, SFA_ptr, SFB_ptr, D_ptr,
        stride_A, stride_B, stride_D, layout_SFA, layout_SFB);
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int blk = tid >> 1;
  const int half = tid & 1;
  const bool active = blk < kBlocks;
  const float denom = __fmul_rn(1536.0f, *w_denom);

  const int row_end = s_offsets[experts];
  for (int row = s_offsets[0] + blockIdx.x; row < row_end; row += gridDim.x) {
    const int expert = row_expert(s_offsets, experts, row);
    float v[8];
    float bm = 0.f;
    if (active) {
      const float scale = __fdiv_rn(__fmul_rn(act_amax[row], w_amax[expert]), denom);
      const float gamma = gammas[row];
      const uint4* src = reinterpret_cast<const uint4*>(gate_up + int64_t(row) * (2 * kN) + (blk * 16 + half * 8) * 2);
      const uint4 raw0 = __ldg(src);
      const uint4 raw1 = __ldg(src + 1);
      const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
      const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float g = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p0[2 * i]), scale)));
        float u = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p0[2 * i + 1]), scale)));
        v[i] = __bfloat162float(__float2bfloat16_rn(capped_swiglu_exact(g, u, gamma, gate_cap, up_cap)));
        bm = fmaxf(bm, fabsf(v[i]));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float g = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p1[2 * i]), scale)));
        float u = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__bfloat162float(p1[2 * i + 1]), scale)));
        v[4 + i] = __bfloat162float(__float2bfloat16_rn(capped_swiglu_exact(g, u, gamma, gate_cap, up_cap)));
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
    if (active) {
      bool choose4 = se4 < se6;
      *reinterpret_cast<uint32_t*>(values + int64_t(row) * (kN / 2) + blk * 8 + half * 4) = choose4 ? p4 : p6;
      if (half == 0) {
        x_scales[scale_base(s_offsets, expert, kScaleK) + scale_offset(row - s_offsets[expert], blk, kScaleK)] =
            choose4 ? bits4 : bits6;
      }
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
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

}  // namespace

cudaError_t ScodesRoutedQuant2304WithArgs(
    void* int_buffer, size_t int_buffer_bytes,
    const void* x_bf16, const int* dst2src, int top_k, const int* offsets, int num_groups, int rows,
    void* values_out, void* scales_out, float* amax_out,
    void* w_weight, void* w_scales, void* gemm_out, int gemm_n, int gemm_k,
    int blocks, cudaStream_t stream) {
  if (num_groups <= 0 || num_groups > 128) return cudaErrorInvalidValue;
  flashinfer::AlignedAllocator allocator(int_buffer, int_buffer_bytes);
  auto problem_sizes = allocator.aligned_alloc<UnderlyingProblemShape>(
      num_groups * sizeof(UnderlyingProblemShape), 16, "scodes_problem_sizes");
  auto A_ptr = allocator.aligned_alloc<const ElementA*>(num_groups * sizeof(const ElementA*), 16, "scodes_A_ptr");
  auto B_ptr = allocator.aligned_alloc<const ElementB*>(num_groups * sizeof(const ElementB*), 16, "scodes_B_ptr");
  auto D_ptr = allocator.aligned_alloc<ElementD*>(num_groups * sizeof(ElementD*), 16, "scodes_D_ptr");
  auto SFA_ptr = allocator.aligned_alloc<const ElementSFA*>(num_groups * sizeof(const ElementSFA*), 16, "scodes_SFA_ptr");
  auto SFB_ptr = allocator.aligned_alloc<const ElementSFB*>(num_groups * sizeof(const ElementSFB*), 16, "scodes_SFB_ptr");
  auto stride_A = allocator.aligned_alloc<StrideA>(num_groups * sizeof(StrideA), 16, "scodes_stride_A");
  auto stride_B = allocator.aligned_alloc<StrideB>(num_groups * sizeof(StrideB), 16, "scodes_stride_B");
  auto stride_D = allocator.aligned_alloc<StrideD>(num_groups * sizeof(StrideD), 16, "scodes_stride_D");
  auto layout_SFA = allocator.aligned_alloc<LayoutSFA>(num_groups * sizeof(LayoutSFA), 16, "scodes_layout_SFA");
  auto layout_SFB = allocator.aligned_alloc<LayoutSFB>(num_groups * sizeof(LayoutSFB), 16, "scodes_layout_SFB");

  cudaLaunchConfig_t config{};
  config.gridDim = std::max(1, blocks);
  config.blockDim = 288;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = true;
  config.numAttrs = 1;
  config.attrs = attrs;
  return cudaLaunchKernelEx(
      &config, scodes_routed_quant_2304_with_args_kernel,
      static_cast<const __nv_bfloat16*>(x_bf16), dst2src, top_k, offsets, num_groups,
      static_cast<uint8_t*>(values_out), static_cast<uint8_t*>(scales_out), amax_out,
      static_cast<ElementA*>(w_weight), static_cast<ElementB*>(values_out),
      static_cast<ElementSFA*>(w_scales), static_cast<ElementSFB*>(scales_out),
      static_cast<ElementD*>(gemm_out), gemm_n, gemm_k,
      problem_sizes, A_ptr, B_ptr, SFA_ptr, SFB_ptr, D_ptr,
      stride_A, stride_B, stride_D, layout_SFA, layout_SFB);
}

cudaError_t ScodesSwiGLUQuant1152WithArgs(
    void* int_buffer, size_t int_buffer_bytes,
    const void* gate_up_bf16, const float* act_amax, const float* w_amax, const float* w_denom,
    const float* gammas, const int* offsets, int num_groups, int rows,
    float gate_cap, float up_cap,
    void* values_out, void* scales_out, float* amax_out,
    void* w_weight, void* w_scales, void* gemm_out, int gemm_n, int gemm_k,
    int blocks, cudaStream_t stream) {
  if (num_groups <= 0 || num_groups > 128) return cudaErrorInvalidValue;
  flashinfer::AlignedAllocator allocator(int_buffer, int_buffer_bytes);
  auto problem_sizes = allocator.aligned_alloc<UnderlyingProblemShape>(
      num_groups * sizeof(UnderlyingProblemShape), 16, "scodes_problem_sizes");
  auto A_ptr = allocator.aligned_alloc<const ElementA*>(num_groups * sizeof(const ElementA*), 16, "scodes_A_ptr");
  auto B_ptr = allocator.aligned_alloc<const ElementB*>(num_groups * sizeof(const ElementB*), 16, "scodes_B_ptr");
  auto D_ptr = allocator.aligned_alloc<ElementD*>(num_groups * sizeof(ElementD*), 16, "scodes_D_ptr");
  auto SFA_ptr = allocator.aligned_alloc<const ElementSFA*>(num_groups * sizeof(const ElementSFA*), 16, "scodes_SFA_ptr");
  auto SFB_ptr = allocator.aligned_alloc<const ElementSFB*>(num_groups * sizeof(const ElementSFB*), 16, "scodes_SFB_ptr");
  auto stride_A = allocator.aligned_alloc<StrideA>(num_groups * sizeof(StrideA), 16, "scodes_stride_A");
  auto stride_B = allocator.aligned_alloc<StrideB>(num_groups * sizeof(StrideB), 16, "scodes_stride_B");
  auto stride_D = allocator.aligned_alloc<StrideD>(num_groups * sizeof(StrideD), 16, "scodes_stride_D");
  auto layout_SFA = allocator.aligned_alloc<LayoutSFA>(num_groups * sizeof(LayoutSFA), 16, "scodes_layout_SFA");
  auto layout_SFB = allocator.aligned_alloc<LayoutSFB>(num_groups * sizeof(LayoutSFB), 16, "scodes_layout_SFB");

  cudaLaunchConfig_t config{};
  config.gridDim = std::max(1, blocks);
  config.blockDim = 160;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = true;
  config.numAttrs = 1;
  config.attrs = attrs;
  return cudaLaunchKernelEx(
      &config, scodes_swiglu_quant_1152_with_args_kernel,
      static_cast<const __nv_bfloat16*>(gate_up_bf16), act_amax, w_amax, w_denom, gammas, offsets,
      num_groups, gate_cap, up_cap,
      static_cast<uint8_t*>(values_out), static_cast<uint8_t*>(scales_out), amax_out,
      static_cast<ElementA*>(w_weight), static_cast<ElementB*>(values_out),
      static_cast<ElementSFA*>(w_scales), static_cast<ElementSFB*>(scales_out),
      static_cast<ElementD*>(gemm_out), gemm_n, gemm_k,
      problem_sizes, A_ptr, B_ptr, SFA_ptr, SFB_ptr, D_ptr,
      stride_A, stride_B, stride_D, layout_SFA, layout_SFB);
}

}  // namespace inkling_scodes

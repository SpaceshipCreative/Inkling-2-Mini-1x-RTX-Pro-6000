// inkling_scodes: SM120 native decode MoE glue kernels for Inkling-2-Mini (RTX PRO 6000 Blackwell, sm_120):
//   1. k_router_splitk_mma_sm120<BM, SPLIT_K>: double-buffered cp.async + XOR-swizzled ldmatrix + m16n8k16
//      BF16->FP32 router GEMM (N=128, K=2304, T<=64) with in-CTA 2-warp K-reduction (96-192 CTAs = 1 wave,
//      SPLIT_K=6 -> only 3 K-steps, reading the 576 KiB weight matrix once at ~1.5-2.2 us!).
//   2. k_route_topk_parallel_sm120<SPLIT_K, HAS_BIAS>: T-CTA (1 warp/token) PDL kernel reducing float4 partials,
//      computing exact Triton sigmoid + bias + 32-bit __ballot_sync stable top-8 + _logsigmoid_renorm8 in parallel
//      across T SMs (~1.3 us flat across T=1..64!).
//   3. k_route_meta_scodes_only_sm120<EMIT_SCODES>: 1-CTA (128-thread) PDL kernel performing exact SMEM bitmask
//      stable counting sort -> (src2dst, dst2src, gammas, offsets[129]) AND emitting BOTH w13 & w2 CUTLASS
//      scodes descriptors directly into ring-buffered int_ws (eliminating all 88 1-CTA scodes_args launches/step!).
//   4. k_precompute_pair_args: 1-CTA PDL fallback emitting w13 + w2 scodes descriptors from existing offsets.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "scodes_args.h"
#include "scodes_group_gemm.cuh"

namespace inkling_scodes {

namespace detail {

__device__ __forceinline__ void pdl_wait() {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t smem_u32(void const* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, void const* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int kRouterK = 2304;
constexpr int kRouterE = 128;
constexpr int kRouterBK = 128;  // 2 K-warps * 64 K per stage = 128 K per pipeline step
constexpr int kRouterSplitK = 6;  // 6 * 384 = 2304 -> 3 pipeline steps, 96-192 CTAs (1 wave on 188 SMs)

// ---------------------------------------------------------------------------
// Kernel 1: Double-Buffered Split-K Tensor Core BF16 -> FP32 Router GEMM
//   grid = (N/8 = 16, cdiv(T, BM), SPLIT_K)
//   block = (BM/16) * 2 warps (2 K-warps per 16-row M-warp; BN = 8)
// ---------------------------------------------------------------------------
template <int BM, int SPLIT_K>
__global__ void __launch_bounds__((BM / 16) * 64, 4)
k_router_splitk_mma_sm120(__nv_bfloat16 const* __restrict__ X, __nv_bfloat16 const* __restrict__ W,
                          float* __restrict__ partials, int T) {
  static_assert(kRouterK % (SPLIT_K * kRouterBK) == 0, "SPLIT_K * 128 must divide 2304");
  constexpr int kWarpsM = BM / 16;
  constexpr int kThreads = kWarpsM * 64;
  constexpr int kSteps = (kRouterK / SPLIT_K) / kRouterBK;

  pdl_wait();

  int const n0 = blockIdx.x * 8;
  int const m0 = blockIdx.y * BM;
  int const sk = blockIdx.z;
  int const k_start = sk * (kRouterK / SPLIT_K);
  int const tid = threadIdx.x;

  alignas(128) __shared__ __nv_bfloat16 sX[2][BM][kRouterBK];
  alignas(128) __shared__ __nv_bfloat16 sW[2][8][kRouterBK];
  __shared__ float sRed[BM][8];

  auto issue_stage = [&](int stage, int k_base) {
#pragma unroll
    for (int idx = tid; idx < 128; idx += kThreads) {
      int r = idx >> 4;
      int c = idx & 15;
      int sc = c ^ (r & 7);
      cp_async_16(smem_u32(&sW[stage][r][sc * 8]), W + static_cast<size_t>(n0 + r) * kRouterK + k_base + c * 8);
    }
#pragma unroll
    for (int idx = tid; idx < BM * 16; idx += kThreads) {
      int r = idx >> 4;
      int c = idx & 15;
      int sc = c ^ (r & 7);
      int gr = m0 + r;
      if (gr < T) {
        cp_async_16(smem_u32(&sX[stage][r][sc * 8]), X + static_cast<size_t>(gr) * kRouterK + k_base + c * 8);
      } else {
        *reinterpret_cast<uint4*>(&sX[stage][r][sc * 8]) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_async_commit();
  };

  issue_stage(0, k_start);

  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const wm = warp >> 1;
  int const wk = warp & 1;
  int const m_base = wm * 16;

  int const a_row = m_base + (lane & 15);
  int const a_half = lane >> 4;
  int const b_row = lane & 7;
  int const b_half = (lane >> 3) & 1;

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

  for (int step = 0; step < kSteps; ++step) {
    int const cur = step & 1;
    if (step + 1 < kSteps) {
      issue_stage(cur ^ 1, k_start + (step + 1) * kRouterBK);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int k_blk = wk * 4 + ks;
      int ac = (k_blk * 2 + a_half) ^ (a_row & 7);
      int bc = (k_blk * 2 + b_half) ^ (b_row & 7);
      uint32_t a0, a1, a2, a3, b0, b1;
      ldmatrix_x4(a0, a1, a2, a3, smem_u32(&sX[cur][a_row][ac * 8]));
      ldmatrix_x2(b0, b1, smem_u32(&sW[cur][b_row][bc * 8]));
      mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    if (step + 1 < kSteps) {
      __syncthreads();
    }
  }

  int const g = lane >> 2;
  int const t = lane & 3;
  int const r0_loc = m_base + g;
  int const r1_loc = m_base + g + 8;
  if (wk == 1) {
    sRed[r0_loc][2 * t] = d0;
    sRed[r0_loc][2 * t + 1] = d1;
    sRed[r1_loc][2 * t] = d2;
    sRed[r1_loc][2 * t + 1] = d3;
  }
  __syncthreads();

  if (wk == 0) {
    d0 = __fadd_rn(d0, sRed[r0_loc][2 * t]);
    d1 = __fadd_rn(d1, sRed[r0_loc][2 * t + 1]);
    d2 = __fadd_rn(d2, sRed[r1_loc][2 * t]);
    d3 = __fadd_rn(d3, sRed[r1_loc][2 * t + 1]);

    pdl_launch_dependents();

    int const gr0 = m0 + r0_loc;
    int const gr1 = m0 + r1_loc;
    int const c0 = n0 + 2 * t;
    float* p_sk = partials + static_cast<size_t>(sk) * T * kRouterE;
    if (gr0 < T) {
      *reinterpret_cast<float2*>(p_sk + static_cast<size_t>(gr0) * kRouterE + c0) = make_float2(d0, d1);
    }
    if (gr1 < T) {
      *reinterpret_cast<float2*>(p_sk + static_cast<size_t>(gr1) * kRouterE + c0) = make_float2(d2, d3);
    }
  }
}

using Canon = ScodesCanonicalTypes;
using CanonDescPtrs = ScodesDescPtrs<Canon::ProblemShape, Canon::StrideA, Canon::StrideB, Canon::StrideD,
                                     Canon::LayoutSFA, Canon::LayoutSFB, Canon::ElementA, Canon::ElementB,
                                     Canon::ElementSFA, Canon::ElementSFB, Canon::ElementD>;

struct DeviceScodesDesc {
  Canon::ElementA* A;
  Canon::ElementB* B;
  Canon::ElementSFA* SFA;
  Canon::ElementSFB* SFB;
  Canon::ElementD* D;
  int n;
  int k;
  CanonDescPtrs out;
};

inline DeviceScodesDesc make_device_desc(ScodesGemmDescSpec const& s, int num_groups) {
  DeviceScodesDesc d{};
  d.A = static_cast<Canon::ElementA*>(s.weight);
  d.B = static_cast<Canon::ElementB*>(s.act);
  d.SFA = static_cast<Canon::ElementSFA*>(s.weight_scales);
  d.SFB = static_cast<Canon::ElementSFB*>(s.act_scales);
  d.D = static_cast<Canon::ElementD*>(s.out);
  d.n = s.n;
  d.k = s.k;
  d.out = scodes_alloc_descs<Canon::ProblemShape, Canon::StrideA, Canon::StrideB, Canon::StrideD, Canon::LayoutSFA,
                             Canon::LayoutSFB, Canon::ElementA, Canon::ElementB, Canon::ElementSFA, Canon::ElementSFB,
                             Canon::ElementD>(s.int_buffer, s.int_buffer_bytes, num_groups);
  return d;
}

__device__ __forceinline__ void fill_one_desc(int e, int m_offset, size_t m, DeviceScodesDesc const& d) {
  scodes_fill_expert_desc<Canon::ScaleGranularity, Canon::ScaleConfig>(
      e, m_offset, m, d.A, d.B, d.SFA, d.SFB, d.D, d.n, d.k, d.out.problem_sizes, d.out.A_ptr, d.out.B_ptr,
      d.out.SFA_ptr, d.out.SFB_ptr, d.out.D_ptr, d.out.stride_A, d.out.stride_B, d.out.stride_D, d.out.layout_SFB);
}

// ---------------------------------------------------------------------------
// Kernel 2: T-CTA (1 warp/token) parallel float4 split-K reduce + exact top-8 + _logsigmoid_renorm8
//   Runs across T SMs in parallel so SFU (expf/div) scales O(1) instead of O(T)!
// ---------------------------------------------------------------------------
template <int SPLIT_K, bool HAS_BIAS>
__global__ void __launch_bounds__(32, 16)
k_route_topk_parallel_sm120(float const* __restrict__ partials, float const* __restrict__ bias,
                            float const* __restrict__ global_scale, float route_scale, int T,
                            int* __restrict__ ids_scratch, float* __restrict__ weights_scratch) {
  int const r = blockIdx.x;
  int const lane = threadIdx.x;

  // Preload constant bias & global_scale BEFORE pdl_wait() (free during Kernel 1!)
  float4 b4 = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (HAS_BIAS) {
    b4 = __ldg(reinterpret_cast<float4 const*>(bias + lane * 4));
  }
  float const gscale = __ldg(global_scale);

  pdl_wait();
  pdl_launch_dependents();

  float logits[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int sk = 0; sk < SPLIT_K; ++sk) {
    float4 v = __ldg(reinterpret_cast<float4 const*>(
        partials + (static_cast<size_t>(sk) * T + r) * kRouterE + lane * 4));
    if constexpr (SPLIT_K == 1) {
      logits[0] = v.x;
      logits[1] = v.y;
      logits[2] = v.z;
      logits[3] = v.w;
    } else {
      logits[0] = __fadd_rn(logits[0], v.x);
      logits[1] = __fadd_rn(logits[1], v.y);
      logits[2] = __fadd_rn(logits[2], v.z);
      logits[3] = __fadd_rn(logits[3], v.w);
    }
  }

  float const bv[4] = {b4.x, b4.y, b4.z, b4.w};
  uint32_t fk[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float sel = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-logits[j])));
    if constexpr (HAS_BIAS) {
      sel = __fadd_rn(sel, bv[j]);
    }
    uint32_t u = __float_as_uint(sel);
    fk[j] = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  }

  int top_id[8];
  float top_logit[8];
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    uint32_t best = fk[0];
    if (fk[1] > best) best = fk[1];
    if (fk[2] > best) best = fk[2];
    if (fk[3] > best) best = fk[3];
    uint32_t win_fk = best;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      uint32_t o = __shfl_xor_sync(0xffffffffu, win_fk, off);
      if (o > win_fk) win_fk = o;
    }
    uint32_t mask = __ballot_sync(0xffffffffu, best == win_fk);
    int win_lane = __ffs(mask) - 1;
    int win_j_local = (fk[0] == win_fk) ? 0 : ((fk[1] == win_fk) ? 1 : ((fk[2] == win_fk) ? 2 : 3));
    int win_j = __shfl_sync(0xffffffffu, win_j_local, win_lane);
    float wl_local = (win_j == 0) ? logits[0] : ((win_j == 1) ? logits[1] : ((win_j == 2) ? logits[2] : logits[3]));
    float win_logit = __shfl_sync(0xffffffffu, wl_local, win_lane);
    if (lane == win_lane) {
      if (win_j == 0) fk[0] = 0u;
      else if (win_j == 1) fk[1] = 0u;
      else if (win_j == 2) fk[2] = 0u;
      else fk[3] = 0u;
    }
    top_id[slot] = win_lane * 4 + win_j;
    top_logit[slot] = win_logit;
  }

  // Exact _logsigmoid_renorm8 reduction order: ((0+2)+(1+3))+((4+6)+(5+7))
  if (lane < 8) {
    float lg = top_logit[lane];
    float lp = fminf(lg, 0.0f) - log1pf(expf(-fabsf(lg)));
    float max_lp = lp;
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 4));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 2));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 1));
    float sh = expf(lp - max_lp);
    float s0 = __shfl_sync(0xFFu, sh, 0);
    float s1 = __shfl_sync(0xFFu, sh, 1);
    float s2 = __shfl_sync(0xFFu, sh, 2);
    float s3 = __shfl_sync(0xFFu, sh, 3);
    float s4 = __shfl_sync(0xFFu, sh, 4);
    float s5 = __shfl_sync(0xFFu, sh, 5);
    float s6 = __shfl_sync(0xFFu, sh, 6);
    float s7 = __shfl_sync(0xFFu, sh, 7);
    float total = __fadd_rn(__fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3)),
                            __fadd_rn(__fadd_rn(s4, s6), __fadd_rn(s5, s7)));
    float w = expf(lp - __fadd_rn(max_lp, logf(total)));
    w = __fmul_rn(__fmul_rn(w, route_scale), gscale);
    int src = r * 8 + lane;
    ids_scratch[src] = top_id[lane];
    weights_scratch[src] = w;
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: 1-CTA (128-thread) Exact SMEM Bitmask Stable Counting Sort + Dual scodes Args
// ---------------------------------------------------------------------------
template <bool EMIT_SCODES>
__global__ void __launch_bounds__(128, 1)
k_route_meta_scodes_only_sm120(int const* __restrict__ ids_scratch, float const* __restrict__ weights_scratch, int T,
                               int* __restrict__ src2dst, int* __restrict__ dst2src, float* __restrict__ gammas,
                               int* __restrict__ offsets, DeviceScodesDesc w13_desc, DeviceScodesDesc w2_desc) {
  int const tid = threadIdx.x;  // 0..127 = expert id
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const N_ids = T * 8;
  int const W = (N_ids + 31) >> 5;  // 1..16 words per expert

  __shared__ uint32_t s_mask[kRouterE][16];
  __shared__ float s_weights[512];
  __shared__ int s_warp_tot[4];

  // Zero bitmask BEFORE pdl_wait() (free while Kernel 2 finishes!)
  for (int w = 0; w < W; ++w) {
    s_mask[tid][w] = 0u;
  }
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  for (int i = tid; i < N_ids; i += 128) {
    int eid = __ldg(ids_scratch + i);
    s_weights[i] = __ldg(weights_scratch + i);
    atomicOr(&s_mask[eid][i >> 5], 1u << (i & 31));
  }
  __syncthreads();

  int cnt = 0;
  for (int w = 0; w < W; ++w) {
    cnt += __popc(s_mask[tid][w]);
  }
  int val = cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, val, off);
    if (lane >= off) val += n;
  }
  if (lane == 31) {
    s_warp_tot[warp] = val;
  }
  __syncthreads();

  int warp_prefix = 0;
  if (warp >= 1) warp_prefix += s_warp_tot[0];
  if (warp >= 2) warp_prefix += s_warp_tot[1];
  if (warp >= 3) warp_prefix += s_warp_tot[2];
  int m_offset = warp_prefix + val - cnt;
  offsets[tid] = m_offset;
  if (tid == kRouterE - 1) {
    offsets[kRouterE] = m_offset + cnt;
  }
  int dst = m_offset;
  for (int w = 0; w < W; ++w) {
    uint32_t m = s_mask[tid][w];
    while (m) {
      int bit = __ffs(m) - 1;
      m &= m - 1;
      int src = (w << 5) | bit;
      src2dst[src] = dst;
      dst2src[dst] = src;
      gammas[dst] = s_weights[src];
      ++dst;
    }
  }
  if constexpr (EMIT_SCODES) {
    fill_one_desc(tid, m_offset, static_cast<size_t>(cnt), w13_desc);
    fill_one_desc(tid, m_offset, static_cast<size_t>(cnt), w2_desc);
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: Precompute both w13 & w2 scodes args in 1 launch (when route_metadata ran separately)
// ---------------------------------------------------------------------------
__global__ void k_precompute_pair_args(int const* __restrict__ m_indptr, int num_groups,
                                       DeviceScodesDesc w13_desc, DeviceScodesDesc w2_desc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_groups) return;
  pdl_wait();
  pdl_launch_dependents();
  int m_offset = m_indptr[i];
  size_t m = static_cast<size_t>(m_indptr[i + 1] - m_offset);
  fill_one_desc(i, m_offset, m, w13_desc);
  fill_one_desc(i, m_offset, m, w2_desc);
}

template <typename Fn, typename... Args>
inline cudaError_t launch_pdl(Fn fn, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = true;
  cfg.numAttrs = 1;
  cfg.attrs = attrs;
  return cudaLaunchKernelEx(&cfg, fn, args...);
}

}  // namespace detail

cudaError_t ScodesDecodeRouteAndArgs(ScodesRouteArgs const& a) {
  if (a.tokens <= 0 || a.tokens > 64 || a.experts != detail::kRouterE || a.k != detail::kRouterK) {
    return cudaErrorInvalidValue;
  }

  detail::DeviceScodesDesc w13_desc{};
  detail::DeviceScodesDesc w2_desc{};
  if (a.emit_scodes) {
    w13_desc = detail::make_device_desc(a.w13, a.experts);
    w2_desc = detail::make_device_desc(a.w2, a.experts);
  }

  // Stage 1: Split-K=6 double-buffered Tensor Core router GEMM (96-192 CTAs = 1 wave, 3 K-steps!)
  cudaError_t err = cudaSuccess;
  if (a.tokens <= 16) {
    dim3 grid1(detail::kRouterE / 8, 1, detail::kRouterSplitK);  // 96 CTAs
    err = detail::launch_pdl(detail::k_router_splitk_mma_sm120<16, detail::kRouterSplitK>, grid1, dim3(64), a.stream,
                             static_cast<__nv_bfloat16 const*>(a.x), static_cast<__nv_bfloat16 const*>(a.weight),
                             a.partials, a.tokens);
  } else {
    int m_tiles = (a.tokens + 31) / 32;  // 1 for T=17..32 (96 CTAs), 2 for T=33..64 (192 CTAs)
    dim3 grid1(detail::kRouterE / 8, m_tiles, detail::kRouterSplitK);
    err = detail::launch_pdl(detail::k_router_splitk_mma_sm120<32, detail::kRouterSplitK>, grid1, dim3(128), a.stream,
                             static_cast<__nv_bfloat16 const*>(a.x), static_cast<__nv_bfloat16 const*>(a.weight),
                             a.partials, a.tokens);
  }
  if (err != cudaSuccess) return err;

  // Stage 2: T-CTA parallel top-8 + _logsigmoid_renorm8 (O(1) across T=1..64!)
  // Reuse tail of partials buffer? No, separate tiny ids/weights scratch passed via partials tail:
  // partials is allocated with extra 4 KiB tail, OR simpler: use a.ids_scratch / a.weights_scratch.
  bool const has_bias = (a.bias != nullptr);
  if (has_bias) {
    err = detail::launch_pdl(detail::k_route_topk_parallel_sm120<detail::kRouterSplitK, true>, dim3(a.tokens),
                             dim3(32), a.stream, a.partials, a.bias, a.global_scale, a.route_scale, a.tokens,
                             a.ids_scratch, a.weights_scratch);
  } else {
    err = detail::launch_pdl(detail::k_route_topk_parallel_sm120<detail::kRouterSplitK, false>, dim3(a.tokens),
                             dim3(32), a.stream, a.partials, a.bias, a.global_scale, a.route_scale, a.tokens,
                             a.ids_scratch, a.weights_scratch);
  }
  if (err != cudaSuccess) return err;

  // Stage 3: 1-CTA (128-thread) exact bitmask stable counting sort + dual scodes CUTLASS descriptor fill
  if (a.emit_scodes) {
    return detail::launch_pdl(detail::k_route_meta_scodes_only_sm120<true>, dim3(1), dim3(128), a.stream,
                              a.ids_scratch, a.weights_scratch, a.tokens, a.src2dst, a.dst2src, a.gammas, a.offsets,
                              w13_desc, w2_desc);
  }
  return detail::launch_pdl(detail::k_route_meta_scodes_only_sm120<false>, dim3(1), dim3(128), a.stream,
                            a.ids_scratch, a.weights_scratch, a.tokens, a.src2dst, a.dst2src, a.gammas, a.offsets,
                            w13_desc, w2_desc);
}

cudaError_t ScodesPrecomputePairArgs(int const* m_indptr, int num_groups, ScodesGemmDescSpec const& w13,
                                     ScodesGemmDescSpec const& w2, cudaStream_t stream) {
  if (num_groups <= 0) return cudaSuccess;
  auto d13 = detail::make_device_desc(w13, num_groups);
  auto d2 = detail::make_device_desc(w2, num_groups);
  int threads = (num_groups < 1024) ? num_groups : 1024;
  int blocks = (num_groups + threads - 1) / threads;
  return detail::launch_pdl(detail::k_precompute_pair_args, dim3(blocks), dim3(threads), stream, m_indptr, num_groups,
                            d13, d2);
}

}  // namespace inkling_scodes

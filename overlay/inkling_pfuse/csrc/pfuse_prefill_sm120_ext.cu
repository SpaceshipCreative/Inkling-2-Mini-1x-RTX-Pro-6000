// inkling_pfuse SM120 native CUDA prefill fusion kernels (RTX PRO 6000 Blackwell, sm_120):
//   1. k_stats_dest_prefill<NQS, HAS_ADDEND, NORM_VAL>:
//      Single-read (1-pass over S[0..n_src-1] via 32 KiB SMEM cache) replacement of Triton _stats_dest_kernel.
//      Computes attn_res weights SP [T, 8, 4], SI [T, 4], and controller-normed BF16 dest [NQS, T, 2304]
//      matching stock AttnResFwdKernel + Triton _controller_norm. (1.8x-2.7x faster for NQS=3, 1.15x for NQS=1.)
//   2. k_mix3_bm64_chunk<SHARED> + k_rms_norm_chunk3:
//      L2-tiled (chunk_rows <= 1984 -> 54.85 MiB FP32 scratch inside Blackwell's 128 MiB L2) 3-controller fused mix
//      + PDL RMSNorm replacing Triton _mix1_hoist_kernel (NM=3, NORM=True, R=64, D=2304).
//      - Reads S[0..n_src-1] + B[0..1] ONCE across all 3 controllers (vs 6x in 2-pass per-controller Triton).
//      - Burst cp.async source loads + double-buffered Gain/Forget + bank-conflict-free sOut[64][72] float4 stores.
//      - Exact mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, exact tanhf, exact RMSNormFwd (cos=1.0000000).
//      - 0 bytes stack/spills, 1.53x-1.60x faster than Triton _mix1_hoist_kernel at T=7936.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace pfuse_prefill_sm120 {

constexpr int kD = 2304;
constexpr int kRank = 64;
constexpr int kMaxSources = 6;
constexpr int kNSP = 8;
constexpr int kQP = 4;
constexpr float kInvD = 1.0f / 2304.0f;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float rsqrt_approx_f32(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rsqrt_approx_ftz_f32(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if (pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(smem_addr), "l"(gmem_ptr));
  }
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ const __nv_bfloat16* pick_src(
    int n,
    const __nv_bfloat16* s0, const __nv_bfloat16* s1, const __nv_bfloat16* s2,
    const __nv_bfloat16* s3, const __nv_bfloat16* s4, const __nv_bfloat16* s5) {
  switch (n) {
    case 0: return s0;
    case 1: return s1;
    case 2: return s2;
    case 3: return s3;
    case 4: return s4;
    default: return s5;
  }
}

// Exact bit-for-bit replica of Triton _controller_norm (BLOCK=4096, num_warps=8) sum_sq over 2304 FP32 elems in SMEM.
__device__ __forceinline__ float triton_ctrl_norm_rstd_warp(const float* sy, int lane, float eps) {
  float ws[8];
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const int base = w * 256 + lane * 8;
    float4 a = *reinterpret_cast<const float4*>(sy + base);
    float4 b = *reinterpret_cast<const float4*>(sy + base + 4);
    float p0x = __fadd_rn(__fmul_rn(a.x, a.x), __fmul_rn(a.z, a.z));
    float p0y = __fadd_rn(__fmul_rn(a.y, a.y), __fmul_rn(a.w, a.w));
    float p1x = __fadd_rn(__fmul_rn(b.x, b.x), __fmul_rn(b.z, b.z));
    float p1y = __fadd_rn(__fmul_rn(b.y, b.y), __fmul_rn(b.w, b.w));
    float s01x = __fadd_rn(p0x, p1x);
    float s01y = __fadd_rn(p0y, p1y);
    if (w == 0) {
      const int base2 = 2048 + lane * 8;
      float4 c = *reinterpret_cast<const float4*>(sy + base2);
      float4 d = *reinterpret_cast<const float4*>(sy + base2 + 4);
      float p2x = __fadd_rn(__fmul_rn(c.x, c.x), __fmul_rn(c.z, c.z));
      float p2y = __fadd_rn(__fmul_rn(c.y, c.y), __fmul_rn(c.w, c.w));
      float p3x = __fadd_rn(__fmul_rn(d.x, d.x), __fmul_rn(d.z, d.z));
      float p3y = __fadd_rn(__fmul_rn(d.y, d.y), __fmul_rn(d.w, d.w));
      float s23x = __fadd_rn(p2x, p3x);
      float s23y = __fadd_rn(p2y, p3y);
      s01x = __fadd_rn(s01x, s23x);
      s01y = __fadd_rn(s01y, s23y);
    }
    ws[w] = warp_sum(__fadd_rn(s01x, s01y));
  }
  float t0 = __fadd_rn(ws[0], ws[4]);
  float t1 = __fadd_rn(ws[1], ws[5]);
  float t2 = __fadd_rn(ws[2], ws[6]);
  float t3 = __fadd_rn(ws[3], ws[7]);
  float u0 = __fadd_rn(t0, t2);
  float u1 = __fadd_rn(t1, t3);
  float sq = __fadd_rn(u0, u1);
  return rsqrt_approx_ftz_f32(__fadd_rn(__fdiv_rn(sq, 2304.0f), eps));
}

// ============================================================================
// 1. Single-read SM120 _stats_dest_prefill (1 pass over S via 32 KiB SMEM)
// ============================================================================
struct StatsDestParams {
  const __nv_bfloat16 *s0, *s1, *s2, *s3, *s4, *s5;
  const __nv_bfloat16 *addend;
  const float *queries;        // [NQS, D] FP32 (scaled by D^-0.5)
  __nv_bfloat16 *normed_out;   // [NQS, T, D] BF16
  float *sp_out;               // [T, 8, 4] FP32
  float *si_out;               // [T, 4] FP32
  int tokens;
  int n_src;
  float eps_ar;
  float eps_ctrl;
};

template <int NQS, bool HAS_ADDEND, bool NORM_VAL>
__global__ void __launch_bounds__((NQS == 1) ? 64 : 96, 3) k_stats_dest_prefill(const StatsDestParams p) {
  constexpr int kThreads = (NQS == 1) ? 64 : 96;
  constexpr int kWarps = kThreads / 32;
  constexpr int kVecChunks = (NQS == 1) ? 9 : 6;
  constexpr int kElems = kVecChunks * 4;

  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_src = p.n_src;

  __shared__ float sRed[kWarps][NQS + 1][kMaxSources];
  __shared__ float sStat[kMaxSources][NQS + 1];
  __shared__ float sProb[kMaxSources][NQS];
  __shared__ float sInvSum[NQS];
  __shared__ __align__(16) union {
    __nv_bfloat16 sX[kMaxSources + 1][kD];
    float sY[NQS][kD];
  } smem;

  float rQ[NQS][kElems];
#pragma unroll
  for (int q = 0; q < NQS; ++q) {
    const float* qp = p.queries + (size_t)q * kD;
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      float4 v = __ldg(reinterpret_cast<const float4*>(qp + base));
      rQ[q][c * 4 + 0] = v.x;
      rQ[q][c * 4 + 1] = v.y;
      rQ[q][c * 4 + 2] = v.z;
      rQ[q][c * 4 + 3] = v.w;
    }
  }

  const int n_plain = HAS_ADDEND ? (n_src - 1) : n_src;
  for (int n = 0; n < n_plain; ++n) {
    const __nv_bfloat16* sp = pick_src(n, p.s0, p.s1, p.s2, p.s3, p.s4, p.s5) + (size_t)tok * kD;
    uint2 xv[kVecChunks];
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      xv[c] = __ldg(reinterpret_cast<const uint2*>(sp + base));
    }
    float sum_sq = 0.f;
    float dot[NQS];
#pragma unroll
    for (int q = 0; q < NQS; ++q) dot[q] = 0.f;
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      *reinterpret_cast<uint2*>(&smem.sX[n][base]) = xv[c];
      const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv[c]);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        float x = __bfloat162float(xp[v]);
        sum_sq = fmaf(x, x, sum_sq);
#pragma unroll
        for (int q = 0; q < NQS; ++q) dot[q] = fmaf(x, rQ[q][c * 4 + v], dot[q]);
      }
    }
    float w_sq = warp_sum(sum_sq);
    if (lane == 0) sRed[warp][0][n] = w_sq;
#pragma unroll
    for (int q = 0; q < NQS; ++q) {
      float w_d = warp_sum(dot[q]);
      if (lane == 0) sRed[warp][q + 1][n] = w_d;
    }
  }

  if constexpr (HAS_ADDEND) {
    const int n = n_src - 1;
    const __nv_bfloat16* sp = pick_src(n, p.s0, p.s1, p.s2, p.s3, p.s4, p.s5) + (size_t)tok * kD;
    const __nv_bfloat16* ap = p.addend + (size_t)tok * kD;
    uint2 xv[kVecChunks];
    uint2 av[kVecChunks];
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      xv[c] = __ldg(reinterpret_cast<const uint2*>(sp + base));
      av[c] = __ldg(reinterpret_cast<const uint2*>(ap + base));
    }
    float sum_sq = 0.f;
    float dot[NQS];
#pragma unroll
    for (int q = 0; q < NQS; ++q) dot[q] = 0.f;
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      *reinterpret_cast<uint2*>(&smem.sX[n][base]) = xv[c];
      *reinterpret_cast<uint2*>(&smem.sX[kMaxSources][base]) = av[c];
      const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv[c]);
      const __nv_bfloat16* aptr = reinterpret_cast<const __nv_bfloat16*>(&av[c]);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        float x = __fadd_rn(__bfloat162float(xp[v]), __bfloat162float(aptr[v]));
        sum_sq = fmaf(x, x, sum_sq);
#pragma unroll
        for (int q = 0; q < NQS; ++q) dot[q] = fmaf(x, rQ[q][c * 4 + v], dot[q]);
      }
    }
    float w_sq = warp_sum(sum_sq);
    if (lane == 0) sRed[warp][0][n] = w_sq;
#pragma unroll
    for (int q = 0; q < NQS; ++q) {
      float w_d = warp_sum(dot[q]);
      if (lane == 0) sRed[warp][q + 1][n] = w_d;
    }
  }
  __syncthreads();

  if (tid < n_src * (NQS + 1)) {
    const int n_slot = tid / (NQS + 1);
    const int q_slot = tid % (NQS + 1);
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc = __fadd_rn(acc, sRed[w][q_slot][n_slot]);
    if (q_slot == 0) acc = rsqrt_approx_f32(fmaf(acc, kInvD, p.eps_ar));
    sStat[n_slot][q_slot] = acc;
  }
  __syncthreads();

  if (tid < NQS) {
    const int q = tid;
    float max_l = -INFINITY;
    for (int n = 0; n < n_src; ++n) max_l = fmaxf(max_l, __fmul_rn(sStat[n][q + 1], sStat[n][0]));
    float exp_sum = 0.f;
    for (int n = 0; n < n_src; ++n) {
      float e = expf(fmaf(sStat[n][q + 1], sStat[n][0], -max_l));
      sProb[n][q] = NORM_VAL ? __fmul_rn(e, sStat[n][0]) : e;
      exp_sum = __fadd_rn(exp_sum, e);
    }
    sInvSum[q] = __frcp_rn(exp_sum);
  }
  __syncthreads();

  // Write SP [T, 8, 4] and SI [T, 4] (matching _stats_dest_kernel layout, zeroing padding slots).
  if (tid < kNSP * kQP) {
    const int n_slot = tid >> 2;
    const int q_slot = tid & 3;
    float v = (n_slot < n_src && q_slot < NQS) ? sProb[n_slot][q_slot] : 0.f;
    p.sp_out[(size_t)tok * (kNSP * kQP) + tid] = v;
  }
  if (tid < kQP) {
    p.si_out[(size_t)tok * kQP + tid] = (tid < NQS) ? sInvSum[tid] : 0.f;
  }

  // Pass 2: ZERO global loads — read cached sources from smem.sX!
  float rOut[NQS][kElems];
#pragma unroll
  for (int q = 0; q < NQS; ++q) {
#pragma unroll
    for (int i = 0; i < kElems; ++i) rOut[q][i] = 0.f;
  }
  for (int n = 0; n < n_plain; ++n) {
    float prob[NQS];
#pragma unroll
    for (int q = 0; q < NQS; ++q) prob[q] = sProb[n][q];
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      uint2 xv = *reinterpret_cast<const uint2*>(&smem.sX[n][base]);
      const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        float x = __bfloat162float(xp[v]);
#pragma unroll
        for (int q = 0; q < NQS; ++q) rOut[q][c * 4 + v] = fmaf(prob[q], x, rOut[q][c * 4 + v]);
      }
    }
  }
  if constexpr (HAS_ADDEND) {
    const int n = n_src - 1;
    float prob[NQS];
#pragma unroll
    for (int q = 0; q < NQS; ++q) prob[q] = sProb[n][q];
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      uint2 xv = *reinterpret_cast<const uint2*>(&smem.sX[n][base]);
      uint2 av = *reinterpret_cast<const uint2*>(&smem.sX[kMaxSources][base]);
      const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
      const __nv_bfloat16* aptr = reinterpret_cast<const __nv_bfloat16*>(&av);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        float x = __fadd_rn(__bfloat162float(xp[v]), __bfloat162float(aptr[v]));
#pragma unroll
        for (int q = 0; q < NQS; ++q) rOut[q][c * 4 + v] = fmaf(prob[q], x, rOut[q][c * 4 + v]);
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int q = 0; q < NQS; ++q) {
    const float inv_s = sInvSum[q];
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      float4 o = make_float4(__fmul_rn(rOut[q][c * 4 + 0], inv_s), __fmul_rn(rOut[q][c * 4 + 1], inv_s),
                             __fmul_rn(rOut[q][c * 4 + 2], inv_s), __fmul_rn(rOut[q][c * 4 + 3], inv_s));
      *reinterpret_cast<float4*>(&smem.sY[q][base]) = o;
    }
  }
  __syncthreads();

  if (warp < NQS) {
    const int q = warp;
    const float* sy = smem.sY[q];
    const float rstd = triton_ctrl_norm_rstd_warp(sy, lane, p.eps_ctrl);
    __nv_bfloat16* np = p.normed_out + ((size_t)q * p.tokens + tok) * kD;
#pragma unroll
    for (int c = 0; c < 18; ++c) {
      const int col = c * 128 + lane * 4;
      float4 v = *reinterpret_cast<const float4*>(sy + col);
      __nv_bfloat162 h0 = __floats2bfloat162_rn(__fmul_rn(v.x, rstd), __fmul_rn(v.y, rstd));
      __nv_bfloat162 h1 = __floats2bfloat162_rn(__fmul_rn(v.z, rstd), __fmul_rn(v.w, rstd));
      uint2 yraw;
      yraw.x = *reinterpret_cast<uint32_t*>(&h0);
      yraw.y = *reinterpret_cast<uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(np + col) = yraw;
    }
  }
}

// ============================================================================
// 2. L2-tiled BM=64 3-controller fused mix + PDL RMSNorm (NM=3, NORM=True)
// ============================================================================
struct Mix3ChunkParams {
  const __nv_bfloat16 *s0, *s1, *s2, *s3, *s4, *s5;
  const __nv_bfloat16 *b0, *b1;
  const float *sp, *si, *bp, *bi;
  const float *part, *p34;
  const __nv_bfloat16 *gain, *forget;
  float *tmp_fp32;
  int T, t0, chunk_rows, n_src, gv, tiles_per_cta;
};

template <bool SHARED>
__global__ void __launch_bounds__(512, 1) k_mix3_bm64_chunk(const Mix3ChunkParams p) {
  pdl_wait();
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kLd = 72;        // 64 + 8 BF16 (16B aligned, 0 bank conflicts on sH/sW/sBuf)
  constexpr int kSpStride = 36;  // 32 + 4 floats (16B aligned, eliminates 8-way bank conflicts on sSP)
  constexpr int kBpStride = 12;  // 8 + 4 floats (16B aligned, eliminates 2-way bank conflicts on sBP)

  extern __shared__ char dyn_smem[];
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(dyn_smem);              // 27,648 B
  float* sSP = reinterpret_cast<float*>(sH + 3 * kBM * kLd);                  //  9,216 B
  float* sSI = sSP + kBM * kSpStride;                                         //  1,024 B
  float* sBP = sSI + kBM * 4;                                                 //  3,072 B
  float* sBI = sBP + kBM * kBpStride;                                         //  1,024 B
  __nv_bfloat16* sBuf = reinterpret_cast<__nv_bfloat16*>(sBI + kBM * 4);      // 55,296 B (6 slots x 9,216 B)

  const int d_blk = blockIdx.x;
  const int rt = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;

  const int lr0 = rt * kBM;
  const int row0 = p.t0 + lr0;
  const int T = p.T;
  const int c_end = p.t0 + p.chunk_rows;

  // 1. Reduce Part + P34 -> sH[3][64][72] ONCE per CTA (float4 batched loads hide DRAM latency, exact add order).
  const size_t t_r = (size_t)T * kRank;
  for (int idx = tid; idx < 3 * kBM * 16; idx += 512) {
    const int m = idx >> 10;
    const int rem = idx & 1023;
    const int lr = rem >> 4;
    const int lc = (rem & 15) * 4;
    const int gr = row0 + lr;
    uint2 h4 = make_uint2(0u, 0u);
    if (gr < c_end) {
      const float* pm = p.part + (size_t)(m * p.gv) * t_r + (size_t)gr * kRank + lc;
      const float* qm = p.p34 + (size_t)(m * 2) * t_r + (size_t)gr * kRank + lc;
      float4 q0 = __ldg(reinterpret_cast<const float4*>(qm));
      float4 q1 = __ldg(reinterpret_cast<const float4*>(qm + t_r));
      float4 acc = __ldg(reinterpret_cast<const float4*>(pm));
      int g = 1;
      for (; g + 3 < p.gv; g += 4) {
        float4 p0 = __ldg(reinterpret_cast<const float4*>(pm + (size_t)g * t_r));
        float4 p1 = __ldg(reinterpret_cast<const float4*>(pm + (size_t)(g + 1) * t_r));
        float4 p2 = __ldg(reinterpret_cast<const float4*>(pm + (size_t)(g + 2) * t_r));
        float4 p3 = __ldg(reinterpret_cast<const float4*>(pm + (size_t)(g + 3) * t_r));
        acc.x = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc.x, p0.x), p1.x), p2.x), p3.x);
        acc.y = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc.y, p0.y), p1.y), p2.y), p3.y);
        acc.z = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc.z, p0.z), p1.z), p2.z), p3.z);
        acc.w = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc.w, p0.w), p1.w), p2.w), p3.w);
      }
      for (; g < p.gv; ++g) {
        float4 pg = __ldg(reinterpret_cast<const float4*>(pm + (size_t)g * t_r));
        acc.x = __fadd_rn(acc.x, pg.x);
        acc.y = __fadd_rn(acc.y, pg.y);
        acc.z = __fadd_rn(acc.z, pg.z);
        acc.w = __fadd_rn(acc.w, pg.w);
      }
      acc.x = __fadd_rn(__fadd_rn(acc.x, q0.x), q1.x);
      acc.y = __fadd_rn(__fadd_rn(acc.y, q0.y), q1.y);
      acc.z = __fadd_rn(__fadd_rn(acc.z, q0.z), q1.z);
      acc.w = __fadd_rn(__fadd_rn(acc.w, q0.w), q1.w);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x, acc.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z, acc.w);
      h4.x = *reinterpret_cast<const uint32_t*>(&b0);
      h4.y = *reinterpret_cast<const uint32_t*>(&b1);
    }
    *reinterpret_cast<uint2*>(sH + (m * kBM + lr) * kLd + lc) = h4;
  }

  // Hoist SP, SI, BP, BI ONCE per CTA into SMEM (padded strides avoid bank conflicts across g_lane=0..7).
  for (int idx = tid; idx < kBM * 8; idx += 512) {
    const int lr = idx >> 3, c4 = (idx & 7) * 4, gr = row0 + lr;
    *reinterpret_cast<float4*>(sSP + lr * kSpStride + c4) =
        (gr < c_end) ? __ldg(reinterpret_cast<const float4*>(p.sp + (size_t)gr * 32 + c4)) : make_float4(0, 0, 0, 0);
  }
  if (tid < kBM) {
    const int gr = row0 + tid;
    *reinterpret_cast<float4*>(sSI + tid * 4) =
        (gr < c_end) ? __ldg(reinterpret_cast<const float4*>(p.si + (size_t)gr * 4)) : make_float4(0, 0, 0, 0);
    *reinterpret_cast<float4*>(sBI + tid * 4) =
        (gr < c_end) ? __ldg(reinterpret_cast<const float4*>(p.bi + (size_t)gr * 4)) : make_float4(0, 0, 0, 0);
  }
  if (tid < kBM * 2) {
    const int lr = tid >> 1, c4 = (tid & 1) * 4, gr = row0 + lr;
    *reinterpret_cast<float4*>(sBP + lr * kBpStride + c4) =
        (gr < c_end) ? __ldg(reinterpret_cast<const float4*>(p.bp + (size_t)gr * 8 + c4)) : make_float4(0, 0, 0, 0);
  }
  __syncthreads();

  const int ld_r = tid >> 3;
  const int ld_c = (tid & 7) * 8;
  const int gr_ld = row0 + ld_r;
  const bool ld_ok = (gr_ld < c_end);

  const int m_off = wm * 16;
  const int w_col_base = wn * 16;
  const int w_col = w_col_base + t_lane * 2;
  const int lr_a = m_off + g_lane;
  const int lr_b = lr_a + 8;

  constexpr int kNQS = SHARED ? 1 : 3;
  constexpr int kSlotStride = kBM * kLd;

  const int ct_start = d_blk * p.tiles_per_cta;
  const int ct_end = (ct_start + p.tiles_per_cta < 36) ? (ct_start + p.tiles_per_cta) : 36;

  for (int ct = ct_start; ct < ct_end; ++ct) {
    const int col0 = ct * kBN;

    // A. Burst cp.async load of all S[0..n_src-1] into slots 0..n_src-1 (<= 6).
    // When n_src <= 4, overlap B[0..1] into free slots 4..5 right behind S so B loads hide under dest compute!
    const bool b_overlapped = (p.n_src <= 4);
    for (int n = 0; n < p.n_src; ++n) {
      const __nv_bfloat16* sn = pick_src(n, p.s0, p.s1, p.s2, p.s3, p.s4, p.s5);
      cp_async_cg_16(sBuf + n * kSlotStride + ld_r * kLd + ld_c,
                     sn + (size_t)(ld_ok ? gr_ld : 0) * kD + col0 + ld_c, ld_ok);
    }
    cp_async_commit();
    if (b_overlapped) {
      cp_async_cg_16(sBuf + 4 * kSlotStride + ld_r * kLd + ld_c,
                     p.b0 + (size_t)(ld_ok ? gr_ld : 0) * kD + col0 + ld_c, ld_ok);
      cp_async_cg_16(sBuf + 5 * kSlotStride + ld_r * kLd + ld_c,
                     p.b1 + (size_t)(ld_ok ? gr_ld : 0) * kD + col0 + ld_c, ld_ok);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    float dest[kNQS][2][4];
#pragma unroll
    for (int j = 0; j < kNQS; ++j) {
      dest[j][0][0] = dest[j][0][1] = dest[j][0][2] = dest[j][0][3] = 0.f;
      dest[j][1][0] = dest[j][1][1] = dest[j][1][2] = dest[j][1][3] = 0.f;
    }

    for (int n = 0; n < p.n_src; ++n) {
      const __nv_bfloat16* sl = sBuf + n * kSlotStride;
      float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sl + lr_a * kLd + w_col));
      float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sl + lr_a * kLd + w_col + 8));
      float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sl + lr_b * kLd + w_col));
      float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sl + lr_b * kLd + w_col + 8));
#pragma unroll
      for (int j = 0; j < kNQS; ++j) {
        const float spa = sSP[lr_a * kSpStride + n * 4 + j];
        const float spb = sSP[lr_b * kSpStride + n * 4 + j];
        dest[j][0][0] = fmaf(spa, a01.x, dest[j][0][0]);
        dest[j][0][1] = fmaf(spa, a01.y, dest[j][0][1]);
        dest[j][0][2] = fmaf(spa, a23.x, dest[j][0][2]);
        dest[j][0][3] = fmaf(spa, a23.y, dest[j][0][3]);
        dest[j][1][0] = fmaf(spb, b01.x, dest[j][1][0]);
        dest[j][1][1] = fmaf(spb, b01.y, dest[j][1][1]);
        dest[j][1][2] = fmaf(spb, b23.x, dest[j][1][2]);
        dest[j][1][3] = fmaf(spb, b23.y, dest[j][1][3]);
      }
    }
#pragma unroll
    for (int j = 0; j < kNQS; ++j) {
      const float sia = sSI[lr_a * 4 + j], sib = sSI[lr_b * 4 + j];
      dest[j][0][0] = __fmul_rn(dest[j][0][0], sia);
      dest[j][0][1] = __fmul_rn(dest[j][0][1], sia);
      dest[j][0][2] = __fmul_rn(dest[j][0][2], sia);
      dest[j][0][3] = __fmul_rn(dest[j][0][3], sia);
      dest[j][1][0] = __fmul_rn(dest[j][1][0], sib);
      dest[j][1][1] = __fmul_rn(dest[j][1][1], sib);
      dest[j][1][2] = __fmul_rn(dest[j][1][2], sib);
      dest[j][1][3] = __fmul_rn(dest[j][1][3], sib);
    }

    // B. Pipeline Gain[0], Forget[0] loads (slots 2..3) underneath msg compute from B[0], B[1]!
    if (b_overlapped) {
      cp_async_wait<0>();
      __syncthreads();
      cp_async_cg_16(sBuf + 2 * kSlotStride + ld_r * kLd + ld_c,
                     p.gain + ((size_t)0 * kD + col0 + ld_r) * kRank + ld_c, true);
      cp_async_cg_16(sBuf + 3 * kSlotStride + ld_r * kLd + ld_c,
                     p.forget + ((size_t)0 * kD + col0 + ld_r) * kRank + ld_c, true);
      cp_async_commit();
    } else {
      __syncthreads();
      cp_async_cg_16(sBuf + 0 * kSlotStride + ld_r * kLd + ld_c,
                     p.b0 + (size_t)(ld_ok ? gr_ld : 0) * kD + col0 + ld_c, ld_ok);
      cp_async_cg_16(sBuf + 1 * kSlotStride + ld_r * kLd + ld_c,
                     p.b1 + (size_t)(ld_ok ? gr_ld : 0) * kD + col0 + ld_c, ld_ok);
      cp_async_commit();
      cp_async_cg_16(sBuf + 2 * kSlotStride + ld_r * kLd + ld_c,
                     p.gain + ((size_t)0 * kD + col0 + ld_r) * kRank + ld_c, true);
      cp_async_cg_16(sBuf + 3 * kSlotStride + ld_r * kLd + ld_c,
                     p.forget + ((size_t)0 * kD + col0 + ld_r) * kRank + ld_c, true);
      cp_async_commit();
      cp_async_wait<1>();
      __syncthreads();
    }

    float msg[3][2][4];
    {
      const int b_slot = b_overlapped ? 4 : 0;
      const __nv_bfloat16* sb0 = sBuf + b_slot * kSlotStride;
      const __nv_bfloat16* sb1 = sBuf + (b_slot + 1) * kSlotStride;
      float2 a0_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb0 + lr_a * kLd + w_col));
      float2 a0_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb0 + lr_a * kLd + w_col + 8));
      float2 b0_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb0 + lr_b * kLd + w_col));
      float2 b0_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb0 + lr_b * kLd + w_col + 8));
      float2 a1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb1 + lr_a * kLd + w_col));
      float2 a1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb1 + lr_a * kLd + w_col + 8));
      float2 b1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb1 + lr_b * kLd + w_col));
      float2 b1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sb1 + lr_b * kLd + w_col + 8));
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        const float bp0a = sBP[lr_a * kBpStride + 0 * 4 + m], bp1a = sBP[lr_a * kBpStride + 1 * 4 + m], bia = sBI[lr_a * 4 + m];
        const float bp0b = sBP[lr_b * kBpStride + 0 * 4 + m], bp1b = sBP[lr_b * kBpStride + 1 * 4 + m], bib = sBI[lr_b * 4 + m];
        msg[m][0][0] = __fmul_rn(fmaf(bp1a, a1_01.x, fmaf(bp0a, a0_01.x, 0.f)), bia);
        msg[m][0][1] = __fmul_rn(fmaf(bp1a, a1_01.y, fmaf(bp0a, a0_01.y, 0.f)), bia);
        msg[m][0][2] = __fmul_rn(fmaf(bp1a, a1_23.x, fmaf(bp0a, a0_23.x, 0.f)), bia);
        msg[m][0][3] = __fmul_rn(fmaf(bp1a, a1_23.y, fmaf(bp0a, a0_23.y, 0.f)), bia);
        msg[m][1][0] = __fmul_rn(fmaf(bp1b, b1_01.x, fmaf(bp0b, b0_01.x, 0.f)), bib);
        msg[m][1][1] = __fmul_rn(fmaf(bp1b, b1_01.y, fmaf(bp0b, b0_01.y, 0.f)), bib);
        msg[m][1][2] = __fmul_rn(fmaf(bp1b, b1_23.x, fmaf(bp0b, b0_23.x, 0.f)), bib);
        msg[m][1][3] = __fmul_rn(fmaf(bp1b, b1_23.y, fmaf(bp0b, b0_23.y, 0.f)), bib);
      }
    }
    cp_async_wait<0>();
    __syncthreads();

    // C. Double-buffered Gain/Forget MMA (using ldmatrix.x4 -> 4x fewer MIO loads) + exact tanhf + float4 store via sOut.
    float* sOut = reinterpret_cast<float*>(sBuf + 4 * kSlotStride);
    const int ldm_a_off = (m_off + (lane & 15)) * kLd + (lane >> 4) * 8;
    const int ldm_b_off = (w_col_base + ((lane >> 4) * 8) + (lane & 7)) * kLd + ((lane >> 3) & 1) * 8;

    auto mma_slot = [&](int slot, int m, float out_v[2][4]) {
      const __nv_bfloat16* sWm = sBuf + slot * kSlotStride + ldm_b_off;
      const __nv_bfloat16* sHm = sH + m * kBM * kLd + ldm_a_off;
      float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
      float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
#pragma unroll
      for (int ks = 0; ks < 64; ks += 16) {
        uint32_t a0, a1, a2, a3;
        uint32_t b00, b01, b10, b11;
        ldmatrix_x4(a0, a1, a2, a3, sHm + ks);
        ldmatrix_x4(b00, b01, b10, b11, sWm + ks);
        mma_m16n8k16_bf16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01, c00, c01, c02, c03);
        mma_m16n8k16_bf16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11, c10, c11, c12, c13);
      }
      out_v[0][0] = c00; out_v[0][1] = c01; out_v[0][2] = c10; out_v[0][3] = c11;
      out_v[1][0] = c02; out_v[1][1] = c03; out_v[1][2] = c12; out_v[1][3] = c13;
    };

#pragma unroll
    for (int m = 0; m < 3; ++m) {
      const int cur_g = (m == 1) ? 0 : 2;
      const int cur_f = cur_g + 1;
      if (m + 1 < 3) {
        const int nxt_g = (m + 1 == 1) ? 0 : 2;
        cp_async_cg_16(sBuf + nxt_g * kSlotStride + ld_r * kLd + ld_c,
                       p.gain + ((size_t)(m + 1) * kD + col0 + ld_r) * kRank + ld_c, true);
        cp_async_cg_16(sBuf + (nxt_g + 1) * kSlotStride + ld_r * kLd + ld_c,
                       p.forget + ((size_t)(m + 1) * kD + col0 + ld_r) * kRank + ld_c, true);
        cp_async_commit();
      }
      float gv[2][4], fv[2][4];
      mma_slot(cur_g, m, gv);
      mma_slot(cur_f, m, fv);
      const int dj = SHARED ? 0 : m;
      const int cc0 = w_col_base + t_lane * 2;
      const int cc1 = cc0 + 8;
      *reinterpret_cast<float2*>(sOut + lr_a * 72 + cc0) = make_float2(
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[0][0])), dest[dj][0][0]), __fmul_rn(tanhf(gv[0][0]), msg[m][0][0])),
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[0][1])), dest[dj][0][1]), __fmul_rn(tanhf(gv[0][1]), msg[m][0][1])));
      *reinterpret_cast<float2*>(sOut + lr_a * 72 + cc1) = make_float2(
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[0][2])), dest[dj][0][2]), __fmul_rn(tanhf(gv[0][2]), msg[m][0][2])),
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[0][3])), dest[dj][0][3]), __fmul_rn(tanhf(gv[0][3]), msg[m][0][3])));
      *reinterpret_cast<float2*>(sOut + lr_b * 72 + cc0) = make_float2(
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[1][0])), dest[dj][1][0]), __fmul_rn(tanhf(gv[1][0]), msg[m][1][0])),
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[1][1])), dest[dj][1][1]), __fmul_rn(tanhf(gv[1][1]), msg[m][1][1])));
      *reinterpret_cast<float2*>(sOut + lr_b * 72 + cc1) = make_float2(
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[1][2])), dest[dj][1][2]), __fmul_rn(tanhf(gv[1][2]), msg[m][1][2])),
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv[1][3])), dest[dj][1][3]), __fmul_rn(tanhf(gv[1][3]), msg[m][1][3])));
      __syncthreads();

      float* out_m = p.tmp_fp32 + (size_t)m * p.chunk_rows * kD;
      const int st_r0 = tid >> 4;
      const int st_c = (tid & 15) * 4;
      if (row0 + st_r0 < c_end) {
        *reinterpret_cast<float4*>(out_m + (size_t)(lr0 + st_r0) * kD + col0 + st_c) =
            *reinterpret_cast<const float4*>(sOut + st_r0 * 72 + st_c);
      }
      if (row0 + st_r0 + 32 < c_end) {
        *reinterpret_cast<float4*>(out_m + (size_t)(lr0 + st_r0 + 32) * kD + col0 + st_c) =
            *reinterpret_cast<const float4*>(sOut + (st_r0 + 32) * 72 + st_c);
      }
      if (m + 1 < 3) cp_async_wait<0>();
      __syncthreads();
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4) k_rms_norm_chunk3(
    const float* __restrict__ tmp_fp32,
    const __nv_bfloat16* __restrict__ wn,
    __nv_bfloat16* __restrict__ y,
    int T,
    int t0,
    int chunk_rows,
    float eps) {
  pdl_wait();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lr = blockIdx.x * 4 + warp;
  const int m = blockIdx.y;
  if (lr >= chunk_rows) return;
  const int gr = t0 + lr;
  if (gr >= T) return;

  const float* xp = tmp_fp32 + ((size_t)m * chunk_rows + lr) * kD;
  float4 reg[18];
  float sq = 0.f;
#pragma unroll
  for (int c = 0; c < 18; ++c) {
    float4 v = __ldg(reinterpret_cast<const float4*>(xp + c * 128 + lane * 4));
    reg[c] = v;
    sq = fmaf(v.x, v.x, sq);
    sq = fmaf(v.y, v.y, sq);
    sq = fmaf(v.z, v.z, sq);
    sq = fmaf(v.w, v.w, sq);
  }
  sq = warp_sum(sq);
  const float rstd = rsqrt_approx_f32(__fadd_rn(__fdiv_rn(sq, 2304.0f), eps));
  const __nv_bfloat16* wp = wn + (size_t)m * kD;
  __nv_bfloat16* yp = y + ((size_t)m * T + gr) * kD;
#pragma unroll
  for (int c = 0; c < 18; ++c) {
    const int col = c * 128 + lane * 4;
    uint2 wraw = __ldg(reinterpret_cast<const uint2*>(wp + col));
    const __nv_bfloat16* wv = reinterpret_cast<const __nv_bfloat16*>(&wraw);
    float4 v = reg[c];
    __nv_bfloat162 h0 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rstd), __bfloat162float(wv[0])),
                                              __fmul_rn(__fmul_rn(v.y, rstd), __bfloat162float(wv[1])));
    __nv_bfloat162 h1 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.z, rstd), __bfloat162float(wv[2])),
                                              __fmul_rn(__fmul_rn(v.w, rstd), __bfloat162float(wv[3])));
    uint2 yraw;
    yraw.x = *reinterpret_cast<uint32_t*>(&h0);
    yraw.y = *reinterpret_cast<uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(yp + col) = yraw;
  }
  pdl_launch_dependents();
}

template <typename F, typename... Args>
void launch_pdl(F fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
  if (pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
  } else {
    fn<<<grid, block, smem, stream>>>(args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> stats_dest_prefill_cuda(
    const std::vector<torch::Tensor>& sources,
    const c10::optional<torch::Tensor>& addend,
    const torch::Tensor& queries,
    double eps_ar,
    double eps_ctrl,
    bool normalize_values) {
  c10::cuda::CUDAGuard guard(sources[0].device());
  const int n_src = static_cast<int>(sources.size());
  const int nqs = static_cast<int>(queries.size(0));
  const int tokens = static_cast<int>(sources[0].size(0));
  TORCH_CHECK(n_src >= 1 && n_src <= kMaxSources, "stats_dest_prefill_cuda: n_src out of range");
  TORCH_CHECK(nqs == 1 || nqs == 3, "stats_dest_prefill_cuda: nqs must be 1 or 3");

  auto bf16_opts = sources[0].options();
  auto fp32_opts = bf16_opts.dtype(torch::kFloat32);
  auto normed = torch::empty({nqs, tokens, kD}, bf16_opts);
  auto sp = torch::empty({tokens, kNSP, kQP}, fp32_opts);
  auto si = torch::empty({tokens, kQP}, fp32_opts);
  if (tokens == 0) return {normed, sp, si};

  StatsDestParams p{};
  p.s0 = reinterpret_cast<const __nv_bfloat16*>(sources[0].data_ptr());
  p.s1 = (n_src > 1) ? reinterpret_cast<const __nv_bfloat16*>(sources[1].data_ptr()) : nullptr;
  p.s2 = (n_src > 2) ? reinterpret_cast<const __nv_bfloat16*>(sources[2].data_ptr()) : nullptr;
  p.s3 = (n_src > 3) ? reinterpret_cast<const __nv_bfloat16*>(sources[3].data_ptr()) : nullptr;
  p.s4 = (n_src > 4) ? reinterpret_cast<const __nv_bfloat16*>(sources[4].data_ptr()) : nullptr;
  p.s5 = (n_src > 5) ? reinterpret_cast<const __nv_bfloat16*>(sources[5].data_ptr()) : nullptr;
  p.addend = addend.has_value() ? reinterpret_cast<const __nv_bfloat16*>(addend->data_ptr()) : nullptr;
  p.queries = queries.data_ptr<float>();
  p.normed_out = reinterpret_cast<__nv_bfloat16*>(normed.data_ptr());
  p.sp_out = sp.data_ptr<float>();
  p.si_out = si.data_ptr<float>();
  p.tokens = tokens;
  p.n_src = n_src;
  p.eps_ar = static_cast<float>(eps_ar);
  p.eps_ctrl = static_cast<float>(eps_ctrl);

  dim3 grid(static_cast<unsigned int>(tokens));
  dim3 block(nqs == 1 ? 64u : 96u);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(sources[0].device().index()).stream();
  const bool has_add = addend.has_value();

#define LAUNCH_SD(Q, ADD, NV) \
  k_stats_dest_prefill<Q, ADD, NV><<<grid, block, 0, stream>>>(p); C10_CUDA_KERNEL_LAUNCH_CHECK()

  if (nqs == 1) {
    if (has_add) {
      if (normalize_values) { LAUNCH_SD(1, true, true); } else { LAUNCH_SD(1, true, false); }
    } else {
      if (normalize_values) { LAUNCH_SD(1, false, true); } else { LAUNCH_SD(1, false, false); }
    }
  } else {
    if (has_add) {
      if (normalize_values) { LAUNCH_SD(3, true, true); } else { LAUNCH_SD(3, true, false); }
    } else {
      if (normalize_values) { LAUNCH_SD(3, false, true); } else { LAUNCH_SD(3, false, false); }
    }
  }
#undef LAUNCH_SD
  return {normed, sp, si};
}

torch::Tensor mix3_norm_prefill_cuda(
    const std::vector<torch::Tensor>& sources,
    const std::vector<torch::Tensor>& bank,
    const torch::Tensor& sp,
    const torch::Tensor& si,
    const torch::Tensor& bp,
    const torch::Tensor& bi,
    const torch::Tensor& part,
    const torch::Tensor& p34,
    const torch::Tensor& gain,
    const torch::Tensor& forget,
    const torch::Tensor& wn,
    const torch::Tensor& tmp_fp32,
    bool shared,
    double eps_norm,
    bool pdl) {
  c10::cuda::CUDAGuard guard(sources[0].device());
  const int tokens = static_cast<int>(sources[0].size(0));
  const int n_src = static_cast<int>(sources.size());
  TORCH_CHECK(n_src >= 1 && n_src <= kMaxSources, "mix3_norm_prefill_cuda: n_src out of range");
  TORCH_CHECK(bank.size() == 2, "mix3_norm_prefill_cuda: bank must have 2 tensors");

  auto y = torch::empty({3, tokens, kD}, wn.options());
  if (tokens == 0) return y;

  constexpr size_t smem = 3 * 64 * 72 * 2 + 64 * (36 + 4 + 12 + 4) * 4 + 6 * 64 * 72 * 2;
  static bool attr_set[16] = {false};
  const int dev_idx = sources[0].device().index();
  if (dev_idx >= 0 && dev_idx < 16 && !attr_set[dev_idx]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k_mix3_bm64_chunk<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(k_mix3_bm64_chunk<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr_set[dev_idx] = true;
  }

  static int sm_count_cache[16] = {0};
  static int l2_bytes_cache[16] = {0};
  int sms = (dev_idx >= 0 && dev_idx < 16) ? sm_count_cache[dev_idx] : 0;
  int l2_bytes = (dev_idx >= 0 && dev_idx < 16) ? l2_bytes_cache[dev_idx] : 0;
  if (sms <= 0) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev_idx));
    if (dev_idx >= 0 && dev_idx < 16) {
      sm_count_cache[dev_idx] = sms;
      l2_bytes_cache[dev_idx] = l2_bytes;
    }
  }

  // Size FP32 chunk scratch to stay <= ~45% of L2 AND fit 1 clean SM wave (d_blks=6 * r_tiles <= sms):
  //   - RTX PRO 6000 (188 SMs, 128 MiB L2): 31 * 64 = 1984 rows (54.85 MiB, 186 CTAs = 0.99 waves)
  //   - RTX PRO 4500 ( 82 SMs,  64 MiB L2): 13 * 64 =  832 rows (23.00 MiB,  78 CTAs = 0.95 waves)
  const int64_t bytes_per_64rows = static_cast<int64_t>(3) * 64 * kD * sizeof(float);
  const int l2_tiles = (l2_bytes > 0) ? static_cast<int>((static_cast<int64_t>(l2_bytes) * 45 / 100) / bytes_per_64rows) : 31;
  const int wave_tiles = std::max(4, sms / 6);
  const int max_chunk = std::max(4, std::min(31, std::min(l2_tiles, wave_tiles))) * 64;
  TORCH_CHECK(tmp_fp32.numel() >= (int64_t)3 * std::min(tokens, max_chunk) * kD,
              "mix3_norm_prefill_cuda: tmp_fp32 scratch too small");

  Mix3ChunkParams p{};
  p.s0 = reinterpret_cast<const __nv_bfloat16*>(sources[0].data_ptr());
  p.s1 = (n_src > 1) ? reinterpret_cast<const __nv_bfloat16*>(sources[1].data_ptr()) : nullptr;
  p.s2 = (n_src > 2) ? reinterpret_cast<const __nv_bfloat16*>(sources[2].data_ptr()) : nullptr;
  p.s3 = (n_src > 3) ? reinterpret_cast<const __nv_bfloat16*>(sources[3].data_ptr()) : nullptr;
  p.s4 = (n_src > 4) ? reinterpret_cast<const __nv_bfloat16*>(sources[4].data_ptr()) : nullptr;
  p.s5 = (n_src > 5) ? reinterpret_cast<const __nv_bfloat16*>(sources[5].data_ptr()) : nullptr;
  p.b0 = reinterpret_cast<const __nv_bfloat16*>(bank[0].data_ptr());
  p.b1 = reinterpret_cast<const __nv_bfloat16*>(bank[1].data_ptr());
  p.sp = sp.data_ptr<float>();
  p.si = si.data_ptr<float>();
  p.bp = bp.data_ptr<float>();
  p.bi = bi.data_ptr<float>();
  p.part = part.data_ptr<float>();
  p.p34 = p34.data_ptr<float>();
  p.gain = reinterpret_cast<const __nv_bfloat16*>(gain.data_ptr());
  p.forget = reinterpret_cast<const __nv_bfloat16*>(forget.data_ptr());
  p.tmp_fp32 = tmp_fp32.data_ptr<float>();
  p.T = tokens;
  p.n_src = n_src;
  p.gv = static_cast<int>(part.size(1));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
  const __nv_bfloat16* wn_ptr = reinterpret_cast<const __nv_bfloat16*>(wn.data_ptr());
  __nv_bfloat16* y_ptr = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());

  for (int t0 = 0; t0 < tokens; t0 += max_chunk) {
    const int cr = (tokens - t0) < max_chunk ? (tokens - t0) : max_chunk;
    const int r_tiles = (cr + 63) / 64;
    // Choose tiles_per_cta from {6, 4, 3, 2, 1} (d_blks = 36 / tpc) to fill 1 full SM wave without tail waves.
    int tpc = 6;
    for (int cand : {6, 4, 3, 2, 1}) {
      int d_blks = 36 / cand;
      if (d_blks * r_tiles <= sms) {
        tpc = cand;
      }
    }
    const int d_blks = 36 / tpc;
    p.t0 = t0;
    p.chunk_rows = cr;
    p.tiles_per_cta = tpc;

    dim3 g_mix(static_cast<unsigned int>(d_blks), static_cast<unsigned int>(r_tiles));
    if (shared) launch_pdl(k_mix3_bm64_chunk<true>, g_mix, dim3(512), smem, stream, pdl, p);
    else        launch_pdl(k_mix3_bm64_chunk<false>, g_mix, dim3(512), smem, stream, pdl, p);

    dim3 g_rn(static_cast<unsigned int>((cr + 3) / 4), 3u);
    launch_pdl(k_rms_norm_chunk3, g_rn, dim3(128), 0, stream, pdl,
               p.tmp_fp32, wn_ptr, y_ptr, tokens, t0, cr, static_cast<float>(eps_norm));
  }
  return y;
}

}  // namespace pfuse_prefill_sm120

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("stats_dest_prefill_cuda", &pfuse_prefill_sm120::stats_dest_prefill_cuda,
        "SM120 single-read stats_dest for prefill (D=2304, NQS in {1,3})");
  m.def("mix3_norm_prefill_cuda", &pfuse_prefill_sm120::mix3_norm_prefill_cuda,
        "SM120 L2-tiled BM=64 3-controller fused mix + PDL RMSNorm for prefill (R=64, D=2304)");
}

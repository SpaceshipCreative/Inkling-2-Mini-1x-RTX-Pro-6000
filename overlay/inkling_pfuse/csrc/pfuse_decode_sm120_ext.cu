// inkling_pfuse SM120 native CUDA decode fusion kernels (RTX PRO 6000 Blackwell, sm_120):
//   1. k_resnorm_decode<N_Q, HAS_ADDEND, NORM_VAL, PDL>:
//      Single-launch fused attn_res + rms_norm for T <= 64, D = 2304, N_Q in {1, 3}, n_src <= 6.
//      - Explicit scalar pointer params -> 0 bytes local stack frame, 0 bytes spills.
//      - Single-read global load into union SMEM buffer sX[7][2304] (0 global reload in Pass 2!).
//      - Matches stock AttnResFwdKernel (_FWD_TUNED: 64t vec4 for N_Q=1, 96t vec4 for N_Q=3) and
//        stock RMSNormFwd (32t/row vec4, parallel across warps 0..N_Q-1).
//   2. k_loop_prep_decode<NQS, NM, HAS_ADDEND, NORM_VAL, PDL>:
//      Single-launch fused attn_res(state) + attn_res(bank) + _controller_norm for T <= 64, D = 2304.
//      Grid = (T, 2): block (tok, 0) runs state attn_res + dest norm in parallel with block (tok, 1)
//      running bank attn_res + msg norm. Single-read union SMEM buffer -> 0 global reload!
//   3. k_rms_norm_multi3_bf16<PDL>:
//      Single-launch multi-weight RMSNorm (FP32 [3, T, 2304] -> BF16 [3, T, 2304], 3 distinct weights)
//      matching stock RMSNormFwd bit-for-bit (0 diffs).
// All kernels support Programmatic Dependent Launch (PDL) and have zero atomicAdd (100% deterministic).

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace pfuse_decode_sm120 {

constexpr int kD = 2304;
constexpr int kMaxSources = 6;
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

struct ResNormParams {
  const __nv_bfloat16* s0;
  const __nv_bfloat16* s1;
  const __nv_bfloat16* s2;
  const __nv_bfloat16* s3;
  const __nv_bfloat16* s4;
  const __nv_bfloat16* s5;
  const __nv_bfloat16* addend;
  const float* queries;        // [N_Q, D] FP32 (already scaled by D^-0.5)
  const __nv_bfloat16* w0;
  const __nv_bfloat16* w1;
  const __nv_bfloat16* w2;
  __nv_bfloat16* out;          // [N_Q, T, D] BF16
  int tokens;
  int n_src;
  float eps_ar;
  float eps_norm;
};

template <int N_Q, bool HAS_ADDEND, bool NORM_VAL, bool PDL>
__global__ void __launch_bounds__((N_Q == 1) ? 64 : 96, 3) k_resnorm_decode(const ResNormParams p) {
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }

  constexpr int kThreads = (N_Q == 1) ? 64 : 96;
  constexpr int kWarps = kThreads / 32;
  constexpr int kVecChunks = (N_Q == 1) ? 9 : 6;
  constexpr int kElems = kVecChunks * 4;  // 36 for N_Q=1, 24 for N_Q=3

  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_src = p.n_src;

  __shared__ float sRed[kWarps][N_Q + 1][kMaxSources];
  __shared__ float sStat[kMaxSources][N_Q + 1];
  __shared__ float sExp[kMaxSources][N_Q];
  __shared__ float sInvSum[N_Q];
  // Reuse SMEM between cached BF16 sources (Pass 1->2, max 7*4608 = 32,256 B) and FP32 sY (Pass 2->3, max 27,648 B)!
  __shared__ __align__(16) union {
    __nv_bfloat16 sX[kMaxSources + 1][kD];
    float sY[N_Q][kD];
  } smem;

  // Load queries into registers in exact AttnResFwdKernel layout.
  float rQ[N_Q][kElems];
#pragma unroll
  for (int q = 0; q < N_Q; ++q) {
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

  // Pass 1: single global load of each source + optional addend into smem.sX while computing sum_sq & Q.X!
  // Peel HAS_ADDEND out of the main loop so NVCC hoists all kVecChunks LDG.E.64 loads in a single burst.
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
    float dot[N_Q];
#pragma unroll
    for (int q = 0; q < N_Q; ++q) dot[q] = 0.f;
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
        for (int q = 0; q < N_Q; ++q) dot[q] = fmaf(x, rQ[q][c * 4 + v], dot[q]);
      }
    }
    float w_sq = warp_sum(sum_sq);
    if (lane == 0) sRed[warp][0][n] = w_sq;
#pragma unroll
    for (int q = 0; q < N_Q; ++q) {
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
    float dot[N_Q];
#pragma unroll
    for (int q = 0; q < N_Q; ++q) dot[q] = 0.f;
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
        for (int q = 0; q < N_Q; ++q) dot[q] = fmaf(x, rQ[q][c * 4 + v], dot[q]);
      }
    }
    float w_sq = warp_sum(sum_sq);
    if (lane == 0) sRed[warp][0][n] = w_sq;
#pragma unroll
    for (int q = 0; q < N_Q; ++q) {
      float w_d = warp_sum(dot[q]);
      if (lane == 0) sRed[warp][q + 1][n] = w_d;
    }
  }
  __syncthreads();

  if (tid < n_src * (N_Q + 1)) {
    const int n_slot = tid / (N_Q + 1);
    const int q_slot = tid % (N_Q + 1);
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc = __fadd_rn(acc, sRed[w][q_slot][n_slot]);
    if (q_slot == 0) acc = rsqrt_approx_f32(fmaf(acc, kInvD, p.eps_ar));
    sStat[n_slot][q_slot] = acc;
  }
  __syncthreads();

  if (tid < N_Q) {
    const int q = tid;
    float max_l = -INFINITY;
    for (int n = 0; n < n_src; ++n) max_l = fmaxf(max_l, __fmul_rn(sStat[n][q + 1], sStat[n][0]));
    float exp_sum = 0.f;
    for (int n = 0; n < n_src; ++n) {
      float e = expf(fmaf(sStat[n][q + 1], sStat[n][0], -max_l));
      sExp[n][q] = e;
      exp_sum = __fadd_rn(exp_sum, e);
    }
    sInvSum[q] = __frcp_rn(exp_sum);
  }
  __syncthreads();

  // Pass 2: ZERO global loads — read cached sources directly from smem.sX!
  float rOut[N_Q][kElems];
#pragma unroll
  for (int q = 0; q < N_Q; ++q) {
#pragma unroll
    for (int i = 0; i < kElems; ++i) rOut[q][i] = 0.f;
  }

  for (int n = 0; n < n_plain; ++n) {
    float prob[N_Q];
#pragma unroll
    for (int q = 0; q < N_Q; ++q) prob[q] = NORM_VAL ? __fmul_rn(sExp[n][q], sStat[n][0]) : sExp[n][q];
#pragma unroll
    for (int c = 0; c < kVecChunks; ++c) {
      const int base = c * (kThreads * 4) + tid * 4;
      uint2 xv = *reinterpret_cast<const uint2*>(&smem.sX[n][base]);
      const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        float x = __bfloat162float(xp[v]);
#pragma unroll
        for (int q = 0; q < N_Q; ++q) rOut[q][c * 4 + v] = fmaf(prob[q], x, rOut[q][c * 4 + v]);
      }
    }
  }
  if constexpr (HAS_ADDEND) {
    const int n = n_src - 1;
    float prob[N_Q];
#pragma unroll
    for (int q = 0; q < N_Q; ++q) prob[q] = NORM_VAL ? __fmul_rn(sExp[n][q], sStat[n][0]) : sExp[n][q];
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
        for (int q = 0; q < N_Q; ++q) rOut[q][c * 4 + v] = fmaf(prob[q], x, rOut[q][c * 4 + v]);
      }
    }
  }
  // Barrier before overwriting union smem.sX with smem.sY.
  __syncthreads();

#pragma unroll
  for (int q = 0; q < N_Q; ++q) {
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

  // Pass 3: Exact RMSNormFwd (1 warp per query q = 0..N_Q-1, vecsize = 4, 18 chunks of 128).
  if (warp < N_Q) {
    const int q = warp;
    const float* sy = smem.sY[q];
    float sq = 0.f;
#pragma unroll
    for (int c = 0; c < 18; ++c) {
      float4 v = *reinterpret_cast<const float4*>(sy + c * 128 + lane * 4);
      sq = fmaf(v.x, v.x, sq);
      sq = fmaf(v.y, v.y, sq);
      sq = fmaf(v.z, v.z, sq);
      sq = fmaf(v.w, v.w, sq);
    }
    sq = warp_sum(sq);
    const float rstd = rsqrt_approx_f32(__fadd_rn(__fdiv_rn(sq, 2304.0f), p.eps_norm));
    const __nv_bfloat16* wp = (q == 0) ? p.w0 : (q == 1) ? p.w1 : p.w2;
    __nv_bfloat16* yp = p.out + ((size_t)q * p.tokens + tok) * kD;
#pragma unroll
    for (int c = 0; c < 18; ++c) {
      const int col = c * 128 + lane * 4;
      float4 v = *reinterpret_cast<const float4*>(sy + col);
      uint2 wraw = __ldg(reinterpret_cast<const uint2*>(wp + col));
      const __nv_bfloat16* wv = reinterpret_cast<const __nv_bfloat16*>(&wraw);
      __nv_bfloat162 h0 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rstd), __bfloat162float(wv[0])),
                                                __fmul_rn(__fmul_rn(v.y, rstd), __bfloat162float(wv[1])));
      __nv_bfloat162 h1 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.z, rstd), __bfloat162float(wv[2])),
                                                __fmul_rn(__fmul_rn(v.w, rstd), __bfloat162float(wv[3])));
      uint2 yraw;
      yraw.x = *reinterpret_cast<uint32_t*>(&h0);
      yraw.y = *reinterpret_cast<uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(yp + col) = yraw;
    }
  }
}

struct LoopPrepParams {
  const __nv_bfloat16* s0;
  const __nv_bfloat16* s1;
  const __nv_bfloat16* s2;
  const __nv_bfloat16* s3;
  const __nv_bfloat16* s4;
  const __nv_bfloat16* s5;
  const __nv_bfloat16* addend;
  const float* state_q;        // [NQS, D]
  const __nv_bfloat16* b0;
  const __nv_bfloat16* b1;
  const float* bank_q;         // [NM, D]
  float* dest_out;             // [NQS, T, D] FP32
  float* msg_out;              // [NM, T, D] FP32
  __nv_bfloat16* normed_out;   // [NM, T, 2*D] BF16
  int tokens;
  int n_state;
  float eps_ar;
  float eps_ctrl;
};

template <int NQS, int NM, bool HAS_ADDEND, bool NORM_VAL, bool PDL>
__global__ void __launch_bounds__((NM == 3 || NQS == 3) ? 96 : 64, 3) k_loop_prep_decode(const LoopPrepParams p) {
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }

  const int tok = blockIdx.x;
  const int side = blockIdx.y;  // 0 = state -> dest + normed[:, :D], 1 = bank -> msg + normed[:, D:]
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sRed[3][4][kMaxSources];
  __shared__ float sStat[kMaxSources][4];
  __shared__ float sExp[kMaxSources][3];
  __shared__ float sInvSum[3];
  __shared__ __align__(16) union {
    __nv_bfloat16 sX[kMaxSources + 1][kD];
    float sY[3][kD];
  } smem;

  auto run_side = [&](auto nq_tag, auto add_tag,
                      const __nv_bfloat16* x0, const __nv_bfloat16* x1, const __nv_bfloat16* x2,
                      const __nv_bfloat16* x3, const __nv_bfloat16* x4, const __nv_bfloat16* x5,
                      int n_src, const __nv_bfloat16* add_ptr,
                      const float* q_ptr, float* fp32_out, int out_copies, int norm_col_off) {
    constexpr int NQ = decltype(nq_tag)::value;
    constexpr bool SIDE_ADD = decltype(add_tag)::value;
    constexpr int kActive = (NQ == 1) ? 64 : 96;
    constexpr int kActiveWarps = kActive / 32;
    constexpr int kVecChunks = (NQ == 1) ? 9 : 6;
    constexpr int kElems = kVecChunks * 4;
    const int n_plain = SIDE_ADD ? (n_src - 1) : n_src;

    if (tid < kActive) {
      float rQ[NQ][kElems];
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        const float* qp = q_ptr + (size_t)q * kD;
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          float4 v = __ldg(reinterpret_cast<const float4*>(qp + base));
          rQ[q][c * 4 + 0] = v.x;
          rQ[q][c * 4 + 1] = v.y;
          rQ[q][c * 4 + 2] = v.z;
          rQ[q][c * 4 + 3] = v.w;
        }
      }

      for (int n = 0; n < n_plain; ++n) {
        const __nv_bfloat16* sp = pick_src(n, x0, x1, x2, x3, x4, x5) + (size_t)tok * kD;
        uint2 xv[kVecChunks];
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          xv[c] = __ldg(reinterpret_cast<const uint2*>(sp + base));
        }
        float sum_sq = 0.f;
        float dot[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) dot[q] = 0.f;
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          *reinterpret_cast<uint2*>(&smem.sX[n][base]) = xv[c];
          const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv[c]);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            float x = __bfloat162float(xp[v]);
            sum_sq = fmaf(x, x, sum_sq);
#pragma unroll
            for (int q = 0; q < NQ; ++q) dot[q] = fmaf(x, rQ[q][c * 4 + v], dot[q]);
          }
        }
        float w_sq = warp_sum(sum_sq);
        if (lane == 0) sRed[warp][0][n] = w_sq;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
          float w_d = warp_sum(dot[q]);
          if (lane == 0) sRed[warp][q + 1][n] = w_d;
        }
      }

      if constexpr (SIDE_ADD) {
        const int n = n_src - 1;
        const __nv_bfloat16* sp = pick_src(n, x0, x1, x2, x3, x4, x5) + (size_t)tok * kD;
        const __nv_bfloat16* ap = add_ptr + (size_t)tok * kD;
        uint2 xv[kVecChunks];
        uint2 av[kVecChunks];
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          xv[c] = __ldg(reinterpret_cast<const uint2*>(sp + base));
          av[c] = __ldg(reinterpret_cast<const uint2*>(ap + base));
        }
        float sum_sq = 0.f;
        float dot[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) dot[q] = 0.f;
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          *reinterpret_cast<uint2*>(&smem.sX[n][base]) = xv[c];
          *reinterpret_cast<uint2*>(&smem.sX[kMaxSources][base]) = av[c];
          const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv[c]);
          const __nv_bfloat16* aptr = reinterpret_cast<const __nv_bfloat16*>(&av[c]);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            float x = __fadd_rn(__bfloat162float(xp[v]), __bfloat162float(aptr[v]));
            sum_sq = fmaf(x, x, sum_sq);
#pragma unroll
            for (int q = 0; q < NQ; ++q) dot[q] = fmaf(x, rQ[q][c * 4 + v], dot[q]);
          }
        }
        float w_sq = warp_sum(sum_sq);
        if (lane == 0) sRed[warp][0][n] = w_sq;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
          float w_d = warp_sum(dot[q]);
          if (lane == 0) sRed[warp][q + 1][n] = w_d;
        }
      }
    }
    __syncthreads();

    if (tid < n_src * (NQ + 1)) {
      const int n_slot = tid / (NQ + 1);
      const int q_slot = tid % (NQ + 1);
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < kActiveWarps; ++w) acc = __fadd_rn(acc, sRed[w][q_slot][n_slot]);
      if (q_slot == 0) acc = rsqrt_approx_f32(fmaf(acc, kInvD, p.eps_ar));
      sStat[n_slot][q_slot] = acc;
    }
    __syncthreads();

    if (tid < NQ) {
      const int q = tid;
      float max_l = -INFINITY;
      for (int n = 0; n < n_src; ++n) max_l = fmaxf(max_l, __fmul_rn(sStat[n][q + 1], sStat[n][0]));
      float exp_sum = 0.f;
      for (int n = 0; n < n_src; ++n) {
        float e = expf(fmaf(sStat[n][q + 1], sStat[n][0], -max_l));
        sExp[n][q] = e;
        exp_sum = __fadd_rn(exp_sum, e);
      }
      sInvSum[q] = __frcp_rn(exp_sum);
    }
    __syncthreads();

    float rOut[NQ][kElems];
    if (tid < kActive) {
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int i = 0; i < kElems; ++i) rOut[q][i] = 0.f;
      }
      for (int n = 0; n < n_plain; ++n) {
        float prob[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) prob[q] = NORM_VAL ? __fmul_rn(sExp[n][q], sStat[n][0]) : sExp[n][q];
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          uint2 xv = *reinterpret_cast<const uint2*>(&smem.sX[n][base]);
          const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            float x = __bfloat162float(xp[v]);
#pragma unroll
            for (int q = 0; q < NQ; ++q) rOut[q][c * 4 + v] = fmaf(prob[q], x, rOut[q][c * 4 + v]);
          }
        }
      }
      if constexpr (SIDE_ADD) {
        const int n = n_src - 1;
        float prob[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) prob[q] = NORM_VAL ? __fmul_rn(sExp[n][q], sStat[n][0]) : sExp[n][q];
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          uint2 xv = *reinterpret_cast<const uint2*>(&smem.sX[n][base]);
          uint2 av = *reinterpret_cast<const uint2*>(&smem.sX[kMaxSources][base]);
          const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
          const __nv_bfloat16* aptr = reinterpret_cast<const __nv_bfloat16*>(&av);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            float x = __fadd_rn(__bfloat162float(xp[v]), __bfloat162float(aptr[v]));
#pragma unroll
            for (int q = 0; q < NQ; ++q) rOut[q][c * 4 + v] = fmaf(prob[q], x, rOut[q][c * 4 + v]);
          }
        }
      }
    }
    __syncthreads();

    if (tid < kActive) {
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        const float inv_s = sInvSum[q];
        float* gp = fp32_out + ((size_t)q * p.tokens + tok) * kD;
#pragma unroll
        for (int c = 0; c < kVecChunks; ++c) {
          const int base = c * (kActive * 4) + tid * 4;
          float4 o = make_float4(__fmul_rn(rOut[q][c * 4 + 0], inv_s), __fmul_rn(rOut[q][c * 4 + 1], inv_s),
                                 __fmul_rn(rOut[q][c * 4 + 2], inv_s), __fmul_rn(rOut[q][c * 4 + 3], inv_s));
          *reinterpret_cast<float4*>(&smem.sY[q][base]) = o;
          *reinterpret_cast<float4*>(gp + base) = o;
        }
      }
    }
    __syncthreads();

    if (warp < NQ) {
      const int q = warp;
      const float* sy = smem.sY[q];
      const float rstd = triton_ctrl_norm_rstd_warp(sy, lane, p.eps_ctrl);
#pragma unroll
      for (int c = 0; c < 18; ++c) {
        const int col = c * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(sy + col);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(__fmul_rn(v.x, rstd), __fmul_rn(v.y, rstd));
        __nv_bfloat162 h1 = __floats2bfloat162_rn(__fmul_rn(v.z, rstd), __fmul_rn(v.w, rstd));
        uint2 yraw;
        yraw.x = *reinterpret_cast<uint32_t*>(&h0);
        yraw.y = *reinterpret_cast<uint32_t*>(&h1);
        if (out_copies == 1) {
          *reinterpret_cast<uint2*>(p.normed_out + ((size_t)q * p.tokens + tok) * (2 * kD) + norm_col_off + col) = yraw;
        } else {
#pragma unroll
          for (int m = 0; m < NM; ++m) {
            *reinterpret_cast<uint2*>(p.normed_out + ((size_t)m * p.tokens + tok) * (2 * kD) + norm_col_off + col) = yraw;
          }
        }
      }
    }
  };

  if (side == 0) {
    run_side(std::integral_constant<int, NQS>{}, std::integral_constant<bool, HAS_ADDEND>{},
             p.s0, p.s1, p.s2, p.s3, p.s4, p.s5, p.n_state,
             HAS_ADDEND ? p.addend : nullptr, p.state_q, p.dest_out,
             (NQS == 1 && NM == 3) ? 3 : 1, 0);
  } else {
    run_side(std::integral_constant<int, NM>{}, std::integral_constant<bool, false>{},
             p.b0, p.b1, nullptr, nullptr, nullptr, nullptr, 2,
             nullptr, p.bank_q, p.msg_out, 1, kD);
  }
}

struct MultiRmsParams {
  const float* x;              // [3, T, D] FP32 contiguous
  const __nv_bfloat16* w0;
  const __nv_bfloat16* w1;
  const __nv_bfloat16* w2;
  __nv_bfloat16* out;          // [3, T, D] BF16 contiguous
  int tokens;
  float eps;
};

template <bool PDL>
__global__ void __launch_bounds__(32) k_rms_norm_multi3_bf16(const MultiRmsParams p) {
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }
  const int tok = blockIdx.x;
  const int q = blockIdx.y;
  const int lane = threadIdx.x;

  const float* xp = p.x + ((size_t)q * p.tokens + tok) * kD;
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
  const float rstd = rsqrt_approx_f32(__fadd_rn(__fdiv_rn(sq, 2304.0f), p.eps));
  const __nv_bfloat16* wp = (q == 0) ? p.w0 : (q == 1) ? p.w1 : p.w2;
  __nv_bfloat16* yp = p.out + ((size_t)q * p.tokens + tok) * kD;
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
}

template <typename KernelFn, typename P>
void launch_with_pdl(KernelFn fn, const P& p, dim3 grid, dim3 block, cudaStream_t stream, bool pdl) {
  if (pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, p));
  } else {
    fn<<<grid, block, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

torch::Tensor resnorm_decode_cuda(
    const std::vector<torch::Tensor>& sources,
    const c10::optional<torch::Tensor>& addend,
    const torch::Tensor& queries,
    const std::vector<torch::Tensor>& norm_weights,
    double eps_ar,
    double eps_norm,
    bool normalize_values,
    bool pdl) {
  c10::cuda::CUDAGuard guard(sources[0].device());
  const int n_src = static_cast<int>(sources.size());
  const int nq = static_cast<int>(queries.size(0));
  const int tokens = static_cast<int>(sources[0].size(0));
  TORCH_CHECK(n_src >= 1 && n_src <= kMaxSources, "resnorm_decode_cuda: n_src out of range");
  TORCH_CHECK(nq == 1 || nq == 3, "resnorm_decode_cuda: nq must be 1 or 3");
  TORCH_CHECK(static_cast<int>(norm_weights.size()) == nq, "resnorm_decode_cuda: norm_weights mismatch");

  auto out = torch::empty({nq, tokens, kD}, sources[0].options());
  if (tokens == 0) return out;

  ResNormParams p{};
  p.s0 = reinterpret_cast<const __nv_bfloat16*>(sources[0].data_ptr());
  p.s1 = (n_src > 1) ? reinterpret_cast<const __nv_bfloat16*>(sources[1].data_ptr()) : nullptr;
  p.s2 = (n_src > 2) ? reinterpret_cast<const __nv_bfloat16*>(sources[2].data_ptr()) : nullptr;
  p.s3 = (n_src > 3) ? reinterpret_cast<const __nv_bfloat16*>(sources[3].data_ptr()) : nullptr;
  p.s4 = (n_src > 4) ? reinterpret_cast<const __nv_bfloat16*>(sources[4].data_ptr()) : nullptr;
  p.s5 = (n_src > 5) ? reinterpret_cast<const __nv_bfloat16*>(sources[5].data_ptr()) : nullptr;
  p.addend = addend.has_value() ? reinterpret_cast<const __nv_bfloat16*>(addend->data_ptr()) : nullptr;
  p.queries = queries.data_ptr<float>();
  p.w0 = reinterpret_cast<const __nv_bfloat16*>(norm_weights[0].data_ptr());
  p.w1 = (nq > 1) ? reinterpret_cast<const __nv_bfloat16*>(norm_weights[1].data_ptr()) : nullptr;
  p.w2 = (nq > 2) ? reinterpret_cast<const __nv_bfloat16*>(norm_weights[2].data_ptr()) : nullptr;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.tokens = tokens;
  p.n_src = n_src;
  p.eps_ar = static_cast<float>(eps_ar);
  p.eps_norm = static_cast<float>(eps_norm);

  dim3 grid(static_cast<unsigned int>(tokens));
  dim3 block((nq == 1) ? 64 : 96);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(sources[0].device().index()).stream();
  const bool has_add = addend.has_value();

#define DISPATCH_RN(NQ, ADD, NV)                                                                      \
  do {                                                                                                \
    if (pdl) launch_with_pdl(k_resnorm_decode<NQ, ADD, NV, true>, p, grid, block, stream, true);      \
    else     launch_with_pdl(k_resnorm_decode<NQ, ADD, NV, false>, p, grid, block, stream, false);    \
  } while (0)

  if (nq == 1) {
    if (has_add) {
      if (normalize_values) DISPATCH_RN(1, true, true);
      else                  DISPATCH_RN(1, true, false);
    } else {
      if (normalize_values) DISPATCH_RN(1, false, true);
      else                  DISPATCH_RN(1, false, false);
    }
  } else {
    if (has_add) {
      if (normalize_values) DISPATCH_RN(3, true, true);
      else                  DISPATCH_RN(3, true, false);
    } else {
      if (normalize_values) DISPATCH_RN(3, false, true);
      else                  DISPATCH_RN(3, false, false);
    }
  }
#undef DISPATCH_RN
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> loop_prep_decode_cuda(
    const std::vector<torch::Tensor>& state_sources,
    const c10::optional<torch::Tensor>& addend,
    const torch::Tensor& state_queries,
    const std::vector<torch::Tensor>& bank_sources,
    const torch::Tensor& bank_queries,
    double eps_ar,
    double eps_ctrl,
    bool normalize_values,
    bool pdl) {
  c10::cuda::CUDAGuard guard(state_sources[0].device());
  const int n_state = static_cast<int>(state_sources.size());
  const int nqs = static_cast<int>(state_queries.size(0));
  const int nm = static_cast<int>(bank_queries.size(0));
  const int tokens = static_cast<int>(state_sources[0].size(0));
  TORCH_CHECK(n_state >= 1 && n_state <= kMaxSources, "loop_prep_decode_cuda: n_state out of range");
  TORCH_CHECK(bank_sources.size() == 2, "loop_prep_decode_cuda: bank must have 2 tensors");
  TORCH_CHECK((nqs == 1 || nqs == 3) && (nm == 1 || nm == 3) && (nqs == 1 || nqs == nm), "invalid NQS/NM");

  auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(state_sources[0].device());
  auto dest_out = torch::empty({nqs, tokens, kD}, fopt);
  auto msg_out = torch::empty({nm, tokens, kD}, fopt);
  auto normed_out = torch::empty({nm, tokens, 2 * kD}, state_sources[0].options());
  if (tokens == 0) return {dest_out, msg_out, normed_out};

  LoopPrepParams p{};
  p.s0 = reinterpret_cast<const __nv_bfloat16*>(state_sources[0].data_ptr());
  p.s1 = (n_state > 1) ? reinterpret_cast<const __nv_bfloat16*>(state_sources[1].data_ptr()) : nullptr;
  p.s2 = (n_state > 2) ? reinterpret_cast<const __nv_bfloat16*>(state_sources[2].data_ptr()) : nullptr;
  p.s3 = (n_state > 3) ? reinterpret_cast<const __nv_bfloat16*>(state_sources[3].data_ptr()) : nullptr;
  p.s4 = (n_state > 4) ? reinterpret_cast<const __nv_bfloat16*>(state_sources[4].data_ptr()) : nullptr;
  p.s5 = (n_state > 5) ? reinterpret_cast<const __nv_bfloat16*>(state_sources[5].data_ptr()) : nullptr;
  p.addend = addend.has_value() ? reinterpret_cast<const __nv_bfloat16*>(addend->data_ptr()) : nullptr;
  p.state_q = state_queries.data_ptr<float>();
  p.b0 = reinterpret_cast<const __nv_bfloat16*>(bank_sources[0].data_ptr());
  p.b1 = reinterpret_cast<const __nv_bfloat16*>(bank_sources[1].data_ptr());
  p.bank_q = bank_queries.data_ptr<float>();
  p.dest_out = dest_out.data_ptr<float>();
  p.msg_out = msg_out.data_ptr<float>();
  p.normed_out = reinterpret_cast<__nv_bfloat16*>(normed_out.data_ptr());
  p.tokens = tokens;
  p.n_state = n_state;
  p.eps_ar = static_cast<float>(eps_ar);
  p.eps_ctrl = static_cast<float>(eps_ctrl);

  dim3 grid(static_cast<unsigned int>(tokens), 2u);
  dim3 block((nm == 3 || nqs == 3) ? 96 : 64);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(state_sources[0].device().index()).stream();
  const bool has_add = addend.has_value();

#define DISPATCH_LP(NQS_, NM_, ADD, NV)                                                                      \
  do {                                                                                                       \
    if (pdl) launch_with_pdl(k_loop_prep_decode<NQS_, NM_, ADD, NV, true>, p, grid, block, stream, true);    \
    else     launch_with_pdl(k_loop_prep_decode<NQS_, NM_, ADD, NV, false>, p, grid, block, stream, false);  \
  } while (0)

  if (nqs == 1 && nm == 1) {
    if (has_add) {
      if (normalize_values) DISPATCH_LP(1, 1, true, true);
      else                  DISPATCH_LP(1, 1, true, false);
    } else {
      if (normalize_values) DISPATCH_LP(1, 1, false, true);
      else                  DISPATCH_LP(1, 1, false, false);
    }
  } else if (nqs == 1 && nm == 3) {
    if (normalize_values) DISPATCH_LP(1, 3, false, true);
    else                  DISPATCH_LP(1, 3, false, false);
  } else {
    if (normalize_values) DISPATCH_LP(3, 3, false, true);
    else                  DISPATCH_LP(3, 3, false, false);
  }
#undef DISPATCH_LP
  return {dest_out, msg_out, normed_out};
}

torch::Tensor rms_norm_multi3_bf16_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w0,
    const torch::Tensor& w1,
    const torch::Tensor& w2,
    double eps,
    bool pdl) {
  c10::cuda::CUDAGuard guard(x.device());
  const int tokens = static_cast<int>(x.size(1));
  auto out = torch::empty({3, tokens, kD}, w0.options());
  if (tokens == 0) return out;
  MultiRmsParams p{};
  p.x = x.data_ptr<float>();
  p.w0 = reinterpret_cast<const __nv_bfloat16*>(w0.data_ptr());
  p.w1 = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr());
  p.w2 = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.tokens = tokens;
  p.eps = static_cast<float>(eps);
  dim3 grid(static_cast<unsigned int>(tokens), 3u);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
  if (pdl) launch_with_pdl(k_rms_norm_multi3_bf16<true>, p, grid, dim3(32), stream, true);
  else     launch_with_pdl(k_rms_norm_multi3_bf16<false>, p, grid, dim3(32), stream, false);
  return out;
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

struct ControllerMixParams {
  const float* partials;       // [NM, 5, T, 64] FP32
  const __nv_bfloat16* gain;   // [NM, 2304, 64] BF16
  const __nv_bfloat16* forget; // [NM, 2304, 64] BF16
  const float* dest;           // [NQS, T, 2304] FP32
  const float* msg;            // [NM, T, 2304] FP32
  float* out;                  // [NM, T, 2304] FP32
  int tokens;
  int dest_stride;
};

// SM120 native CUDA _controller_mix for R=64, D=2304, T<=64 (5 split-K groups).
// Uses exact mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 accumulation order (0 differing bits vs Triton),
// 100% coalesced 128B/row gain & forget loads, single __syncthreads(), and PDL overlap.
// Grid = (36, ceil(T/16), NM), Block = 128 (4 warps; each warp owns 16 cols x 16 rows).
template <bool PDL>
__global__ void __launch_bounds__(128, 4) k_controller_mix_decode(const ControllerMixParams p) {
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }
  constexpr int kRank = 64;
  constexpr int kBM = 16;
  constexpr int kLd = 72;  // 64 + 8 BF16 padding (16B aligned, 0 SMEM bank conflicts)

  const int ct = blockIdx.x;  // 0..35
  const int rt = blockIdx.y;  // 0..ceil(T/16)-1
  const int m = blockIdx.z;   // 0..NM-1
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;
  const int T = p.tokens;
  const int row0 = rt * kBM;
  const int col0 = ct * 64;

  __shared__ __align__(16) __nv_bfloat16 sH[kBM][kLd];
  __shared__ __align__(16) __nv_bfloat16 sG[64][kLd];
  __shared__ __align__(16) __nv_bfloat16 sF[64][kLd];

  // 1. Reduce partials[m, 0..4, row0..row0+15, 0..63] -> BF16 sH in exact ascending group order.
  const float* p_m = p.partials + (size_t)(m * 5) * T * kRank;
  const size_t p_grp_stride = (size_t)T * kRank;
  for (int idx = tid; idx < kBM * 32; idx += 128) {
    const int lr = idx >> 5;
    const int lc = (idx & 31) * 2;
    const int gr = row0 + lr;
    __nv_bfloat162 h2 = __floats2bfloat162_rn(0.f, 0.f);
    if (gr < T) {
      const size_t off = (size_t)gr * kRank + lc;
      float2 acc = __ldg(reinterpret_cast<const float2*>(p_m + off));
#pragma unroll
      for (int g = 1; g < 5; ++g) {
        float2 pg = __ldg(reinterpret_cast<const float2*>(p_m + g * p_grp_stride + off));
        acc.x = __fadd_rn(acc.x, pg.x);
        acc.y = __fadd_rn(acc.y, pg.y);
      }
      h2 = __floats2bfloat162_rn(acc.x, acc.y);
    }
    *reinterpret_cast<__nv_bfloat162*>(&sH[lr][lc]) = h2;
  }

  // 2. Load gain & forget tiles [64, 64] BF16 (4 x uint4/thread, 100% coalesced 128B/row).
  const __nv_bfloat16* gain_mc = p.gain + ((size_t)m * kD + col0) * kRank;
  const __nv_bfloat16* forget_mc = p.forget + ((size_t)m * kD + col0) * kRank;
  const int ld_r0 = tid >> 3;
  const int ld_c = (tid & 7) * 8;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int r = s * 16 + ld_r0;
    *reinterpret_cast<uint4*>(&sG[r][ld_c]) =
        __ldg(reinterpret_cast<const uint4*>(gain_mc + (size_t)r * kRank + ld_c));
    *reinterpret_cast<uint4*>(&sF[r][ld_c]) =
        __ldg(reinterpret_cast<const uint4*>(forget_mc + (size_t)r * kRank + ld_c));
  }
  __syncthreads();

  // 3. Exact m16n8k16 MMA across R=64 (4 K-steps), then (1 - tanh(forget))*dest + tanh(gain)*msg.
  const int w_col_base = warp * 16;
  float g00 = 0.f, g01 = 0.f, g02 = 0.f, g03 = 0.f;
  float g10 = 0.f, g11 = 0.f, g12 = 0.f, g13 = 0.f;
  float f00 = 0.f, f01 = 0.f, f02 = 0.f, f03 = 0.f;
  float f10 = 0.f, f11 = 0.f, f12 = 0.f, f13 = 0.f;
#pragma unroll
  for (int ks = 0; ks < 64; ks += 16) {
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sH[g_lane + 0][ks + t_lane * 2]);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sH[g_lane + 8][ks + t_lane * 2]);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sH[g_lane + 0][ks + 8 + t_lane * 2]);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sH[g_lane + 8][ks + 8 + t_lane * 2]);

    uint32_t bg00 = *reinterpret_cast<const uint32_t*>(&sG[w_col_base + 0 + g_lane][ks + t_lane * 2]);
    uint32_t bg01 = *reinterpret_cast<const uint32_t*>(&sG[w_col_base + 0 + g_lane][ks + 8 + t_lane * 2]);
    mma_m16n8k16_bf16(g00, g01, g02, g03, a0, a1, a2, a3, bg00, bg01, g00, g01, g02, g03);

    uint32_t bg10 = *reinterpret_cast<const uint32_t*>(&sG[w_col_base + 8 + g_lane][ks + t_lane * 2]);
    uint32_t bg11 = *reinterpret_cast<const uint32_t*>(&sG[w_col_base + 8 + g_lane][ks + 8 + t_lane * 2]);
    mma_m16n8k16_bf16(g10, g11, g12, g13, a0, a1, a2, a3, bg10, bg11, g10, g11, g12, g13);

    uint32_t bf00 = *reinterpret_cast<const uint32_t*>(&sF[w_col_base + 0 + g_lane][ks + t_lane * 2]);
    uint32_t bf01 = *reinterpret_cast<const uint32_t*>(&sF[w_col_base + 0 + g_lane][ks + 8 + t_lane * 2]);
    mma_m16n8k16_bf16(f00, f01, f02, f03, a0, a1, a2, a3, bf00, bf01, f00, f01, f02, f03);

    uint32_t bf10 = *reinterpret_cast<const uint32_t*>(&sF[w_col_base + 8 + g_lane][ks + t_lane * 2]);
    uint32_t bf11 = *reinterpret_cast<const uint32_t*>(&sF[w_col_base + 8 + g_lane][ks + 8 + t_lane * 2]);
    mma_m16n8k16_bf16(f10, f11, f12, f13, a0, a1, a2, a3, bf10, bf11, f10, f11, f12, f13);
  }

  const float* dest_m = p.dest + (size_t)m * p.dest_stride;
  const float* msg_m = p.msg + (size_t)m * T * kD;
  float* out_m = p.out + (size_t)m * T * kD;

  auto write_pair = [&](int gr, int gc, float gx, float gy, float fx, float fy) {
    if (gr < T) {
      const size_t off = (size_t)gr * kD + gc;
      float2 dv = __ldg(reinterpret_cast<const float2*>(dest_m + off));
      float2 mv = __ldg(reinterpret_cast<const float2*>(msg_m + off));
      float2 ov;
      ov.x = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fx)), dv.x), __fmul_rn(tanhf(gx), mv.x));
      ov.y = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fy)), dv.y), __fmul_rn(tanhf(gy), mv.y));
      *reinterpret_cast<float2*>(out_m + off) = ov;
    }
  };
  const int rr0 = row0 + g_lane;
  const int rr1 = rr0 + 8;
  const int cc0 = col0 + w_col_base + t_lane * 2;
  const int cc1 = cc0 + 8;
  write_pair(rr0, cc0, g00, g01, f00, f01);
  write_pair(rr1, cc0, g02, g03, f02, f03);
  write_pair(rr0, cc1, g10, g11, f10, f11);
  write_pair(rr1, cc1, g12, g13, f12, f13);
}

torch::Tensor controller_mix_decode_cuda(
    const torch::Tensor& partials,
    const torch::Tensor& gain,
    const torch::Tensor& forget,
    const torch::Tensor& dest,
    const torch::Tensor& msg,
    bool pdl) {
  c10::cuda::CUDAGuard guard(partials.device());
  const int nm = static_cast<int>(gain.size(0));
  const int tokens = static_cast<int>(msg.size(1));
  TORCH_CHECK(gain.size(1) == kD && gain.size(2) == 64 && partials.size(1) == 5,
              "controller_mix_decode_cuda: requires D=2304, R=64, groups=5");
  auto out = torch::empty({nm, tokens, kD}, msg.options());
  if (tokens == 0) return out;

  ControllerMixParams p{};
  p.partials = partials.data_ptr<float>();
  p.gain = reinterpret_cast<const __nv_bfloat16*>(gain.data_ptr());
  p.forget = reinterpret_cast<const __nv_bfloat16*>(forget.data_ptr());
  p.dest = dest.data_ptr<float>();
  p.msg = msg.data_ptr<float>();
  p.out = out.data_ptr<float>();
  p.tokens = tokens;
  p.dest_stride = (dest.size(0) == 1) ? 0 : (tokens * kD);

  dim3 grid(36u, static_cast<unsigned int>((tokens + 15) / 16), static_cast<unsigned int>(nm));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(partials.device().index()).stream();
  if (pdl) launch_with_pdl(k_controller_mix_decode<true>, p, grid, dim3(128), stream, true);
  else     launch_with_pdl(k_controller_mix_decode<false>, p, grid, dim3(128), stream, false);
  return out;
}

torch::Tensor rms_norm_decode_bf16_cuda(
    const torch::Tensor& x,
    const std::vector<torch::Tensor>& norm_weights,
    double eps,
    bool pdl) {
  c10::cuda::CUDAGuard guard(x.device());
  const int nm = static_cast<int>(x.size(0));
  const int tokens = static_cast<int>(x.size(1));
  TORCH_CHECK((nm == 1 || nm == 3) && x.size(2) == kD, "rms_norm_decode_bf16_cuda: expects [1|3, T, 2304]");
  TORCH_CHECK(static_cast<int>(norm_weights.size()) == nm, "rms_norm_decode_bf16_cuda: norm_weights mismatch");
  auto out = (nm == 1) ? torch::empty({tokens, kD}, norm_weights[0].options())
                       : torch::empty({nm, tokens, kD}, norm_weights[0].options());
  if (tokens == 0) return out;
  MultiRmsParams p{};
  p.x = x.data_ptr<float>();
  p.w0 = reinterpret_cast<const __nv_bfloat16*>(norm_weights[0].data_ptr());
  p.w1 = (nm > 1) ? reinterpret_cast<const __nv_bfloat16*>(norm_weights[1].data_ptr()) : nullptr;
  p.w2 = (nm > 2) ? reinterpret_cast<const __nv_bfloat16*>(norm_weights[2].data_ptr()) : nullptr;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.tokens = tokens;
  p.eps = static_cast<float>(eps);
  dim3 grid(static_cast<unsigned int>(tokens), static_cast<unsigned int>(nm));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
  if (pdl) launch_with_pdl(k_rms_norm_multi3_bf16<true>, p, grid, dim3(32), stream, true);
  else     launch_with_pdl(k_rms_norm_multi3_bf16<false>, p, grid, dim3(32), stream, false);
  return out;
}

}  // namespace pfuse_decode_sm120

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("resnorm_decode_cuda", &pfuse_decode_sm120::resnorm_decode_cuda,
        "SM120 fused attn_res + rms_norm for decode (D=2304, N_Q in {1,3})");
  m.def("loop_prep_decode_cuda", &pfuse_decode_sm120::loop_prep_decode_cuda,
        "SM120 fused attn_res(state) + attn_res(bank) + controller_norm (D=2304)");
  m.def("rms_norm_multi3_bf16_cuda", &pfuse_decode_sm120::rms_norm_multi3_bf16_cuda,
        "SM120 fused 3-weight RMSNorm FP32->BF16 (D=2304)");
  m.def("rms_norm_decode_bf16_cuda", &pfuse_decode_sm120::rms_norm_decode_bf16_cuda,
        "SM120 1-warp PDL RMSNorm FP32->BF16 for NM in {1,3} (D=2304)");
  m.def("controller_mix_decode_cuda", &pfuse_decode_sm120::controller_mix_decode_cuda,
        "SM120 m16n8k16 PDL _controller_mix for R=64, D=2304, T<=64");
}

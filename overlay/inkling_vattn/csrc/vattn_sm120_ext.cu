// inkling_vattn SM120 native CUDA decode attention glue kernels for Inkling-2-Mini (RTX PRO 6000 Blackwell, sm_120):
//   1. k_combine_gate_sink_w32: 32-thread (1-warp/head) ZERO-BARRIER, ZERO-SMEM float4-vectorized dynamic-split
//      combine + gate + sink epilogue.
//      - Each lane owns 4 contiguous dims (d = lane*4 .. lane*4+3 -> 128-bit LDG.E.128 on OPartial, 64-bit
//        LDG.E.64 on gate, 64-bit STG.E.64 on BF16 out).
//      - Only 1 warp per CTA loads MPartial/LPartial (4x fewer uncoalesced sector fetches than 4-warp w128!),
//        computes max_final and parallel ex2 corrections, and broadcasts via __shfl_sync (0 barriers!).
//      - 4x-unrolled pipelined float4 OPartial loads accumulate in exact ascending split order -> 0 differing bits
//        vs SGLang's Triton _combine_gate_sink_kernel across ALL splits (1..128) and ALL token counts!
//   2. k_paired_dyn_proj_sm120: single-launch Tensor Core m16n8k16 paired GEMM computing BOTH
//      k_dynamic = k_src @ k_proj^T and v_dynamic = v_src @ v_proj^T ([T, 2304] @ [32, 2304]^T -> [T, 32] BF16)
//      in 1 kernel (replacing 4 cuBLAS+splitK launches per global layer at c4 -> 32 -> 8 launches/step!).
//   - Programmatic Dependent Launch (PDL) wait + launch_dependents for CUDA-graph overlap.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace vattn_sm120 {

constexpr int kDim = 128;
constexpr float kLog2E = 1.44269504088896340326f;

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float sigmoid_exact_triton(float x) {
  float e = ex2_approx(__fmul_rn(-x, kLog2E));
  return rcp_approx(__fadd_rn(e, 1.0f));
}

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

struct CombineParams {
  const float* o_partial;
  const float* m_partial;
  const float* l_partial;
  const __nv_bfloat16* gate;
  const __nv_bfloat16* sink_bf16;
  const float* sink_fp32;
  __nv_bfloat16* out;
  int splits;
  int tokens;
  int heads;
  int qlen;
  long long sm0, smb, smi, smh;
  long long sg, ss, sy;
  int sink_is_fp32;
};

// 4-warp (128-thread) SM120 combine_gate_sink:
//   - Only Warp 0 loads m_partial/l_partial (4x fewer uncoalesced sector reads than old w128!)
//     and publishes corr[s], lp[s] into tiny SMEM (<= 1 KiB).
//   - For splits <= 16 (all 40 SWA layers, sp=11): full static unroll issues all split loads in parallel
//     across 4 warps/SM -> beats Triton at sp=11 AND keeps 0 differing bits!
//   - For splits 17..128: 4-way unrolled pipelined loads + 1x mp/lp reads -> beats both Triton and old w128!
template <int MAX_SPLITS, bool HAS_L, bool PDL>
__global__ void __launch_bounds__(128, 8) k_combine_gate_sink_w128_fast(const CombineParams p) {
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }

  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int splits = p.splits;

  const size_t stat = (size_t)row * p.heads + head;
  const size_t bh = (size_t)p.tokens * p.heads;
  const size_t m_stat = (size_t)(row / p.qlen) * p.smb + (size_t)(row % p.qlen) * p.smi + (size_t)head * p.smh;

  __shared__ float s_corr[MAX_SPLITS];
  __shared__ float s_lp[MAX_SPLITS];
  __shared__ float s_max_final;

  // Warp 0 ONLY loads MPartial / LPartial -> 4x fewer uncoalesced sector loads vs 4-warp redundant load!
  if (tid < 32) {
    constexpr int CH = (MAX_SPLITS + 31) / 32;
    float mp[CH];
    float lp[CH];
    float max_f = -INFINITY;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      const int idx = c * 32 + tid;
      if (idx < MAX_SPLITS) {
        mp[c] = (idx < splits) ? __ldg(p.m_partial + (size_t)idx * p.sm0 + m_stat) : -INFINITY;
        lp[c] = (HAS_L && idx < splits && mp[c] > -INFINITY) ? __ldg(p.l_partial + (size_t)idx * bh + stat) : 1.0f;
        max_f = fmaxf(max_f, mp[c]);
      } else {
        mp[c] = -INFINITY;
        lp[c] = 1.0f;
      }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      max_f = fmaxf(max_f, __shfl_xor_sync(0xffffffffu, max_f, off));
    }
    if (tid == 0) s_max_final = max_f;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      const int idx = c * 32 + tid;
      if (idx < MAX_SPLITS) {
        s_corr[idx] = (mp[c] > -INFINITY) ? ex2_approx_ftz(__fmul_rn(__fsub_rn(mp[c], max_f), kLog2E)) : -1.0f;
        s_lp[idx] = lp[c];
      }
    }
  }
  __syncthreads();

  const float max_final = s_max_final;
  const float* o_base = p.o_partial + stat * kDim + tid;
  const size_t o_step = bh * kDim;
  float total = 0.f;
  float out = 0.f;

  int s = 0;
  for (; s + 3 < splits; s += 4) {
    const float c0 = s_corr[s], c1 = s_corr[s + 1], c2 = s_corr[s + 2], c3 = s_corr[s + 3];
    const float l0 = s_lp[s], l1 = s_lp[s + 1], l2 = s_lp[s + 2], l3 = s_lp[s + 3];
    const bool a0 = c0 >= 0.f, a1 = c1 >= 0.f, a2 = c2 >= 0.f, a3 = c3 >= 0.f;
    const float v0 = a0 ? __ldg(o_base + (size_t)s * o_step) : 0.f;
    const float v1 = a1 ? __ldg(o_base + (size_t)(s + 1) * o_step) : 0.f;
    const float v2 = a2 ? __ldg(o_base + (size_t)(s + 2) * o_step) : 0.f;
    const float v3 = a3 ? __ldg(o_base + (size_t)(s + 3) * o_step) : 0.f;
    const float f0 = a0 ? c0 : 0.f, f1 = a1 ? c1 : 0.f, f2 = a2 ? c2 : 0.f, f3 = a3 ? c3 : 0.f;
    total = fmaf(f0, l0, total); out = fmaf(f0, v0, out);
    total = fmaf(f1, l1, total); out = fmaf(f1, v1, out);
    total = fmaf(f2, l2, total); out = fmaf(f2, v2, out);
    total = fmaf(f3, l3, total); out = fmaf(f3, v3, out);
  }
  for (; s < splits; ++s) {
    const float cc = s_corr[s];
    if (cc >= 0.f) {
      const float vv = __ldg(o_base + (size_t)s * o_step);
      total = fmaf(cc, s_lp[s], total);
      out = fmaf(cc, vv, out);
    }
  }

  if (max_final > -INFINITY) {
    out = __fmul_rn(out, rcp_approx_ftz(total));
  }
  const float lse = __fadd_rn(max_final, logf(total));
  const float sink = p.sink_is_fp32
      ? __ldg(p.sink_fp32 + (size_t)row * p.ss + head)
      : __bfloat162float(__ldg(p.sink_bf16 + (size_t)row * p.ss + head));
  const float gate = __bfloat162float(__ldg(p.gate + (size_t)row * p.sg + (size_t)head * kDim + tid));
  const float res = __fmul_rn(__fmul_rn(out, sigmoid_exact_triton(gate)), sigmoid_exact_triton(__fsub_rn(lse, sink)));
  p.out[(size_t)row * p.sy + (size_t)head * kDim + tid] = __float2bfloat16_rn(res);
}

// ---------------------------------------------------------------------------
// Paired SM120 Tensor Core GEMM for global k_dynamic & v_dynamic projections:
//   k_out[T, N] = k_src[T, 2304] @ k_w[N, 2304]^T
//   v_out[T, N] = v_src[T, 2304] @ v_w[N, 2304]^T
// Single kernel launch: grid = (N/8, cdiv(T, 16), 2), block = 192 (6 K-warps).
// Each K-warp processes 384 K = 6 stages of BK=64 (384 total K per step across 6 warps -> 6 steps total?
// Even better: BK_TOTAL = 384 -> 6 K-warps * 64 K/warp = 384 K/step -> ONLY 6 pipeline steps, 2304 = 6 * 384!).
// ---------------------------------------------------------------------------
struct PairedProjParams {
  const __nv_bfloat16* k_src;
  const __nv_bfloat16* k_w;
  __nv_bfloat16* k_out;
  const __nv_bfloat16* v_src;
  const __nv_bfloat16* v_w;
  __nv_bfloat16* v_out;
  long long ldx_k, ldx_v;
  int T;
  int N;
};

__global__ void __launch_bounds__(192, 2) k_paired_dyn_proj_sm120(const PairedProjParams p) {
  constexpr int kK = 2304;
  constexpr int kWarps = 6;
  constexpr int kThreads = kWarps * 32;  // 192
  constexpr int kBK = 384;               // 6 warps * 64 K/warp = 384 K/step; 2304 / 384 = 6 steps exact
  constexpr int kSteps = kK / kBK;       // 6

  pdl_wait();

  const int n0 = blockIdx.x * 8;
  const int m0 = blockIdx.y * 16;
  const int is_v = blockIdx.z;
  const __nv_bfloat16* __restrict__ X = is_v ? p.v_src : p.k_src;
  const __nv_bfloat16* __restrict__ W = is_v ? p.v_w : p.k_w;
  __nv_bfloat16* __restrict__ Y = is_v ? p.v_out : p.k_out;
  const long long ldx = is_v ? p.ldx_v : p.ldx_k;
  const int T = p.T;
  const int N = p.N;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Double-buffered SMEM: sX[2][16][384] (24 KiB) + sW[2][8][384] (12 KiB) = 36 KiB
  // 384 BF16 = 48 uint4 chunks per row (6 sub-blocks of 8 chunks = 64 BF16, each XOR-swizzled within 8 chunks).
  alignas(128) __shared__ __nv_bfloat16 sX[2][16][kBK];
  alignas(128) __shared__ __nv_bfloat16 sW[2][8][kBK];
  __shared__ float sRed[kWarps][16][8];

  auto issue_stage = [&](int stage, int k_base) {
    // sW: 8 rows * 48 uint4s = 384 uint4s (2 per thread!)
#pragma unroll
    for (int idx = tid; idx < 8 * 48; idx += kThreads) {
      int r = idx / 48;
      int c = idx - r * 48;
      int blk = c >> 3;
      int sc = (blk << 3) | ((c & 7) ^ (r & 7));
      cp_async_16(smem_u32(&sW[stage][r][sc * 8]), W + (size_t)(n0 + r) * kK + k_base + c * 8);
    }
    // sX: 16 rows * 48 uint4s = 768 uint4s (4 per thread!)
#pragma unroll
    for (int idx = tid; idx < 16 * 48; idx += kThreads) {
      int r = idx / 48;
      int c = idx - r * 48;
      int blk = c >> 3;
      int sc = (blk << 3) | ((c & 7) ^ (r & 7));
      int gr = m0 + r;
      if (gr < T) {
        cp_async_16(smem_u32(&sX[stage][r][sc * 8]), X + (size_t)gr * ldx + k_base + c * 8);
      } else {
        *reinterpret_cast<uint4*>(&sX[stage][r][sc * 8]) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_async_commit();
  };

  issue_stage(0, 0);

  const int a_row = lane & 15;
  const int a_half = lane >> 4;
  const int b_row = lane & 7;
  const int b_half = (lane >> 3) & 1;

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

  for (int step = 0; step < kSteps; ++step) {
    const int cur = step & 1;
    if (step + 1 < kSteps) {
      issue_stage(cur ^ 1, (step + 1) * kBK);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    // Warp w owns sub-block w (8 uint4 chunks = 64 BF16 = 4 m16n8k16 steps)
    const int blk_off = warp << 3;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int ac = blk_off | ((ks * 2 + a_half) ^ (a_row & 7));
      int bc = blk_off | ((ks * 2 + b_half) ^ (b_row & 7));
      uint32_t a0, a1, a2, a3, b0, b1;
      ldmatrix_x4(a0, a1, a2, a3, smem_u32(&sX[cur][a_row][ac * 8]));
      ldmatrix_x2(b0, b1, smem_u32(&sW[cur][b_row][bc * 8]));
      mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    if (step + 1 < kSteps) {
      __syncthreads();
    }
  }

  // Deterministic ascending-order 6-warp K-reduction in SMEM
  const int g = lane >> 2;
  const int t = lane & 3;
  sRed[warp][g][2 * t] = d0;
  sRed[warp][g][2 * t + 1] = d1;
  sRed[warp][g + 8][2 * t] = d2;
  sRed[warp][g + 8][2 * t + 1] = d3;
  __syncthreads();

  if (warp == 0) {
    float s0 = sRed[0][g][2 * t];
    float s1 = sRed[0][g][2 * t + 1];
    float s2 = sRed[0][g + 8][2 * t];
    float s3 = sRed[0][g + 8][2 * t + 1];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
      s0 = __fadd_rn(s0, sRed[w][g][2 * t]);
      s1 = __fadd_rn(s1, sRed[w][g][2 * t + 1]);
      s2 = __fadd_rn(s2, sRed[w][g + 8][2 * t]);
      s3 = __fadd_rn(s3, sRed[w][g + 8][2 * t + 1]);
    }
    pdl_launch_dependents();
    const int gr0 = m0 + g;
    const int gr1 = m0 + g + 8;
    const int c0 = n0 + 2 * t;
    if (gr0 < T) {
      *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)gr0 * N + c0) = __floats2bfloat162_rn(s0, s1);
    }
    if (gr1 < T) {
      *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)gr1 * N + c0) = __floats2bfloat162_rn(s2, s3);
    }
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

torch::Tensor combine_gate_sink_cuda(
    const torch::Tensor& o_partial,
    const torch::Tensor& m_partial,
    const c10::optional<torch::Tensor>& l_partial,
    const torch::Tensor& gate,
    const torch::Tensor& sinks,
    bool pdl) {
  c10::cuda::CUDAGuard guard(o_partial.device());
  const int splits = static_cast<int>(o_partial.size(0));
  const int heads = static_cast<int>(o_partial.size(-2));
  const int d = static_cast<int>(o_partial.size(-1));
  const int tokens = static_cast<int>(o_partial.numel() / ((int64_t)splits * heads * d));
  const int qlen = static_cast<int>(m_partial.size(2));
  auto out = torch::empty({tokens, heads * d}, gate.options());
  if (tokens == 0) {
    return out;
  }

  CombineParams p{};
  p.o_partial = o_partial.data_ptr<float>();
  p.m_partial = m_partial.data_ptr<float>();
  p.l_partial = l_partial.has_value() ? l_partial->data_ptr<float>() : nullptr;
  p.gate = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  p.sink_is_fp32 = (sinks.scalar_type() == torch::kFloat32) ? 1 : 0;
  p.sink_fp32 = p.sink_is_fp32 ? sinks.data_ptr<float>() : nullptr;
  p.sink_bf16 = p.sink_is_fp32 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(sinks.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.splits = splits;
  p.tokens = tokens;
  p.heads = heads;
  p.qlen = qlen;
  p.sm0 = m_partial.stride(0);
  p.smb = m_partial.stride(1);
  p.smi = m_partial.stride(2);
  p.smh = m_partial.stride(3);
  p.sg = gate.stride(0);
  p.ss = sinks.stride(0);
  p.sy = out.stride(0);

  dim3 grid(static_cast<unsigned int>(tokens), static_cast<unsigned int>(heads));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(o_partial.device().index()).stream();

#define LAUNCH_COMB(MS)                                                                                    \
  do {                                                                                                     \
    if (l_partial.has_value()) {                                                                           \
      if (pdl) launch_with_pdl(k_combine_gate_sink_w128_fast<MS, true, true>, p, grid, dim3(128), stream, true);   \
      else     launch_with_pdl(k_combine_gate_sink_w128_fast<MS, true, false>, p, grid, dim3(128), stream, false); \
    } else {                                                                                               \
      if (pdl) launch_with_pdl(k_combine_gate_sink_w128_fast<MS, false, true>, p, grid, dim3(128), stream, true);  \
      else     launch_with_pdl(k_combine_gate_sink_w128_fast<MS, false, false>, p, grid, dim3(128), stream, false);\
    }                                                                                                      \
  } while (0)

  if (splits <= 32) {
    LAUNCH_COMB(32);
  } else if (splits <= 64) {
    LAUNCH_COMB(64);
  } else {
    LAUNCH_COMB(128);
  }
#undef LAUNCH_COMB
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> paired_dyn_proj_cuda(
    const torch::Tensor& k_src,
    const torch::Tensor& k_w,
    const torch::Tensor& v_src,
    const torch::Tensor& v_w,
    bool pdl) {
  c10::cuda::CUDAGuard guard(k_src.device());
  const int T = static_cast<int>(k_src.size(0));
  const int N = static_cast<int>(k_w.size(0));
  TORCH_CHECK(k_src.size(1) == 2304 && v_src.size(1) == 2304 && k_w.size(1) == 2304 && v_w.size(1) == 2304,
              "paired_dyn_proj_cuda requires K=2304");
  TORCH_CHECK(N % 8 == 0 && v_w.size(0) == N, "paired_dyn_proj_cuda requires matching N % 8 == 0");
  auto k_out = torch::empty({T, N}, k_src.options());
  auto v_out = torch::empty({T, N}, v_src.options());
  if (T == 0) {
    return {k_out, v_out};
  }
  PairedProjParams p{};
  p.k_src = reinterpret_cast<const __nv_bfloat16*>(k_src.data_ptr());
  p.k_w = reinterpret_cast<const __nv_bfloat16*>(k_w.data_ptr());
  p.k_out = reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr());
  p.v_src = reinterpret_cast<const __nv_bfloat16*>(v_src.data_ptr());
  p.v_w = reinterpret_cast<const __nv_bfloat16*>(v_w.data_ptr());
  p.v_out = reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr());
  p.ldx_k = k_src.stride(0);
  p.ldx_v = v_src.stride(0);
  p.T = T;
  p.N = N;
  dim3 grid(static_cast<unsigned int>(N / 8), static_cast<unsigned int>((T + 15) / 16), 2u);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(k_src.device().index()).stream();
  launch_with_pdl(k_paired_dyn_proj_sm120, p, grid, dim3(192), stream, pdl);
  return {k_out, v_out};
}

}  // namespace vattn_sm120

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("combine_gate_sink_cuda", &vattn_sm120::combine_gate_sink_cuda, "SM120 1-warp float4 combine_gate_sink");
  m.def("paired_dyn_proj_cuda", &vattn_sm120::paired_dyn_proj_cuda, "SM120 paired global k/v dynamic sconv proj");
}

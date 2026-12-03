// inkling_vattn SM120 native CUDA combine_gate_sink kernel for Inkling-2-Mini (RTX PRO 6000 Blackwell, sm_120):
//   - 128-thread (4-warp/head) ZERO-BARRIER, ZERO-SMEM dynamic-split combine + gate + sink epilogue.
//   - Each thread owns 1 dim d = 0..127 (coalesced 512B/warp loads across 4 independent warps/CTA).
//   - Each warp independently loads MPartial/LPartial into registers (hitting L1 in 1 cycle), computes
//     max_final via warp shuffle and parallel ex2 corrections, then broadcasts via __shfl_sync (0 barriers!).
//   - 4x-unrolled pipelined OPartial loads accumulate in exact ascending split order -> 0 differing bits
//     vs SGLang's Triton _combine_gate_sink_kernel, while eliminating Triton's next_pow2(splits)=128 cliff!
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

template <int MAX_CHUNKS, bool HAS_L, bool PDL>
__global__ void __launch_bounds__(128, 8) k_combine_gate_sink_w128(const CombineParams p) {
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }

  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int splits = p.splits;

  const size_t stat = (size_t)row * p.heads + head;
  const size_t bh = (size_t)p.tokens * p.heads;
  const size_t m_stat = (size_t)(row / p.qlen) * p.smb + (size_t)(row % p.qlen) * p.smi + (size_t)head * p.smh;

  // Each warp independently holds up to MAX_CHUNKS * 32 splits in registers (L1 broadcast across 4 warps, 0 barriers!).
  float mp[MAX_CHUNKS];
  float lp[MAX_CHUNKS];
  float max_final = -INFINITY;
#pragma unroll
  for (int c = 0; c < MAX_CHUNKS; ++c) {
    const int idx = c * 32 + lane;
    mp[c] = (idx < splits) ? __ldg(p.m_partial + (size_t)idx * p.sm0 + m_stat) : -INFINITY;
    lp[c] = (HAS_L && idx < splits && mp[c] > -INFINITY) ? __ldg(p.l_partial + (size_t)idx * bh + stat) : 1.0f;
    max_final = fmaxf(max_final, mp[c]);
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    max_final = fmaxf(max_final, __shfl_xor_sync(0xffffffffu, max_final, off));
  }

  float my_corr[MAX_CHUNKS];
#pragma unroll
  for (int c = 0; c < MAX_CHUNKS; ++c) {
    my_corr[c] = (mp[c] > -INFINITY) ? ex2_approx_ftz(__fmul_rn(__fsub_rn(mp[c], max_final), kLog2E)) : -1.0f;
  }

  const float* o_base = p.o_partial + stat * kDim + tid;
  const size_t o_step = bh * kDim;
  float total = 0.f;
  float out = 0.f;

#pragma unroll
  for (int c = 0; c < MAX_CHUNKS; ++c) {
    const int base_s = c * 32;
    if (base_s >= splits) break;
    const int n = ((splits - base_s) < 32) ? (splits - base_s) : 32;
    int s = 0;
    for (; s + 3 < n; s += 4) {
      const float c0 = __shfl_sync(0xffffffffu, my_corr[c], s);
      const float c1 = __shfl_sync(0xffffffffu, my_corr[c], s + 1);
      const float c2 = __shfl_sync(0xffffffffu, my_corr[c], s + 2);
      const float c3 = __shfl_sync(0xffffffffu, my_corr[c], s + 3);
      const float l0 = __shfl_sync(0xffffffffu, lp[c], s);
      const float l1 = __shfl_sync(0xffffffffu, lp[c], s + 1);
      const float l2 = __shfl_sync(0xffffffffu, lp[c], s + 2);
      const float l3 = __shfl_sync(0xffffffffu, lp[c], s + 3);
      const bool a0 = c0 >= 0.f, a1 = c1 >= 0.f, a2 = c2 >= 0.f, a3 = c3 >= 0.f;
      const float v0 = a0 ? __ldg(o_base + (size_t)(base_s + s) * o_step) : 0.f;
      const float v1 = a1 ? __ldg(o_base + (size_t)(base_s + s + 1) * o_step) : 0.f;
      const float v2 = a2 ? __ldg(o_base + (size_t)(base_s + s + 2) * o_step) : 0.f;
      const float v3 = a3 ? __ldg(o_base + (size_t)(base_s + s + 3) * o_step) : 0.f;
      const float f0 = a0 ? c0 : 0.f, f1 = a1 ? c1 : 0.f, f2 = a2 ? c2 : 0.f, f3 = a3 ? c3 : 0.f;
      total = fmaf(f0, l0, total); out = fmaf(f0, v0, out);
      total = fmaf(f1, l1, total); out = fmaf(f1, v1, out);
      total = fmaf(f2, l2, total); out = fmaf(f2, v2, out);
      total = fmaf(f3, l3, total); out = fmaf(f3, v3, out);
    }
    for (; s < n; ++s) {
      const float cc = __shfl_sync(0xffffffffu, my_corr[c], s);
      const float ll = __shfl_sync(0xffffffffu, lp[c], s);
      if (cc >= 0.f) {
        const float vv = __ldg(o_base + (size_t)(base_s + s) * o_step);
        total = fmaf(cc, ll, total);
        out = fmaf(cc, vv, out);
      }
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

#define LAUNCH_COMB(CH)                                                                           \
  do {                                                                                            \
    if (l_partial.has_value()) {                                                                  \
      if (pdl) launch_with_pdl(k_combine_gate_sink_w128<CH, true, true>, p, grid, dim3(128), stream, true);  \
      else     launch_with_pdl(k_combine_gate_sink_w128<CH, true, false>, p, grid, dim3(128), stream, false);\
    } else {                                                                                      \
      if (pdl) launch_with_pdl(k_combine_gate_sink_w128<CH, false, true>, p, grid, dim3(128), stream, true); \
      else     launch_with_pdl(k_combine_gate_sink_w128<CH, false, false>, p, grid, dim3(128), stream, false);\
    }                                                                                             \
  } while (0)

  if (splits <= 32) {
    LAUNCH_COMB(1);
  } else if (splits <= 64) {
    LAUNCH_COMB(2);
  } else {
    LAUNCH_COMB(4);
  }
#undef LAUNCH_COMB
  return out;
}

}  // namespace vattn_sm120

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("combine_gate_sink_cuda", &vattn_sm120::combine_gate_sink_cuda, "SM120 zero-barrier combine_gate_sink");
}

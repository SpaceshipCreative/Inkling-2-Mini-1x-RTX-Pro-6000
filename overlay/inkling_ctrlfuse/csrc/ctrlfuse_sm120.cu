// SM120 single-launch small-M fused loop controller:
//   _controller_norm + _controller_down + _controller_mix -> 1 CUDA kernel launch.
//
// Target shapes (Inkling-2-Mini decode/verify):
//   M in [1, 64], D = 2304, R = 64, K = 2*D = 4608, NUM in {1, 3}.
//   dests[i]: [M, D] FP32 contiguous (tuple of NUM tensors, may alias)
//   msgs[i]:  [M, D] FP32 contiguous (tuple of NUM tensors or [NUM, M, D])
//   down:     [NUM, R, 2*D] BF16 contiguous
//   gain:     [NUM, D, R]   BF16 contiguous
//   forget:   [NUM, D, R]   BF16 contiguous
//   out:      [NUM, M, D]   FP32 contiguous
//
// Each controller i runs across kG = D / kC co-resident CTAs (kG * NUM <= sm_count),
// synchronized via two L2-resident release/acquire arrival counters. Every byte of
// dest, msg, down, gain, and forget is read exactly once, zeroing the tiny static
// workspace on the last-arriving CTA of Phase 3 (100% CUDA-graph safe, zero memset).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace inkling_ctrlfuse {

constexpr int kD = 2304;
constexpr int kR = 64;
constexpr int kK = 2 * kD;
constexpr int kMaxM = 64;
constexpr int kMaxNum = 3;
constexpr int kThreads = 256;

struct PtrTriple {
  const float* p[kMaxNum];
};

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <int kC>
__global__ void __launch_bounds__(kThreads, 1) ctrlfuse_small_m_kernel(
    PtrTriple dest_ptrs,
    PtrTriple msg_ptrs,
    const __nv_bfloat16* __restrict__ down,
    const __nv_bfloat16* __restrict__ gain,
    const __nv_bfloat16* __restrict__ forget,
    float* __restrict__ out,
    float* __restrict__ ws_ss,    // [kMaxNum * kMaxM * 2]
    float* __restrict__ ws_h,     // [kMaxNum * kMaxM * kR]
    uint32_t* __restrict__ ws_cnt, // [kMaxNum * 3]
    int M,
    float eps) {
  constexpr int kG = kD / kC;
  constexpr int kVec = kC >> 2;         // float4s per row per CTA (4, 8, 12)
  constexpr int kColsPerLane = kC >> 2; // cols per thread in Phase 2 (4, 8, 12)

  const int g = blockIdx.x;
  const int ci = blockIdx.y;
  const int d0 = g * kC;
  const int tid = threadIdx.x;

  __shared__ float s_dest[kMaxM][kC];
  __shared__ float s_msg[kMaxM][kC];
  __shared__ __nv_bfloat16 s_nd[kMaxM][kC];
  __shared__ __nv_bfloat16 s_nm[kMaxM][kC];
  __shared__ __nv_bfloat16 s_h[kMaxM][kR];
  __shared__ float s_rstd[kMaxM][2];
  __shared__ float s_red[kMaxM][2];
  __shared__ int s_is_last;

  float* ss_base = ws_ss + ci * kMaxM * 2;
  float* h_base = ws_h + ci * kMaxM * kR;
  uint32_t* cnt_base = ws_cnt + ci * 3;

  // ---- Phase 1: load dest & msg once into SMEM, compute partial sum-of-squares ----
  if (tid < M * 2) {
    s_red[tid >> 1][tid & 1] = 0.f;
  }
  __syncthreads();

  const float* d_ptr = dest_ptrs.p[ci];
  const float* m_ptr = msg_ptrs.p[ci];
  const int total_vecs = M * kVec;
  for (int idx = tid; idx < total_vecs; idx += kThreads) {
    const int m = idx / kVec;
    const int vc = idx - m * kVec;
    const int c = vc << 2;
    const float4 dv = *reinterpret_cast<const float4*>(d_ptr + static_cast<size_t>(m) * kD + d0 + c);
    const float4 mv = *reinterpret_cast<const float4*>(m_ptr + static_cast<size_t>(m) * kD + d0 + c);
    *reinterpret_cast<float4*>(&s_dest[m][c]) = dv;
    *reinterpret_cast<float4*>(&s_msg[m][c]) = mv;
    const float d2 = __fadd_rn(__fadd_rn(__fmul_rn(dv.x, dv.x), __fmul_rn(dv.y, dv.y)),
                               __fadd_rn(__fmul_rn(dv.z, dv.z), __fmul_rn(dv.w, dv.w)));
    const float m2 = __fadd_rn(__fadd_rn(__fmul_rn(mv.x, mv.x), __fmul_rn(mv.y, mv.y)),
                               __fadd_rn(__fmul_rn(mv.z, mv.z), __fmul_rn(mv.w, mv.w)));
    atomicAdd(&s_red[m][0], d2);
    atomicAdd(&s_red[m][1], m2);
  }
  __syncthreads();

  if (tid < M) {
    atomicAdd(ss_base + tid * 2 + 0, s_red[tid][0]);
    atomicAdd(ss_base + tid * 2 + 1, s_red[tid][1]);
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    atomicAdd(cnt_base + 0, 1u);
    while (ld_acquire_u32(cnt_base + 0) < static_cast<uint32_t>(kG)) {
    }
  }
  __syncthreads();

  // ---- Phase 2: RMS-norm -> BF16 in SMEM + partial down projection -> ws_h ----
  if (tid < M) {
    const float ssd = ss_base[tid * 2 + 0];
    const float ssm = ss_base[tid * 2 + 1];
    s_rstd[tid][0] = rsqrtf(__fadd_rn(__fdiv_rn(ssd, static_cast<float>(kD)), eps));
    s_rstd[tid][1] = rsqrtf(__fadd_rn(__fdiv_rn(ssm, static_cast<float>(kD)), eps));
  }
  __syncthreads();

  for (int idx = tid; idx < total_vecs; idx += kThreads) {
    const int m = idx / kVec;
    const int vc = idx - m * kVec;
    const int c = vc << 2;
    const float dr = s_rstd[m][0];
    const float mr = s_rstd[m][1];
    const float4 dv = *reinterpret_cast<const float4*>(&s_dest[m][c]);
    const float4 mv = *reinterpret_cast<const float4*>(&s_msg[m][c]);
    s_nd[m][c + 0] = __float2bfloat16(__fmul_rn(dv.x, dr));
    s_nd[m][c + 1] = __float2bfloat16(__fmul_rn(dv.y, dr));
    s_nd[m][c + 2] = __float2bfloat16(__fmul_rn(dv.z, dr));
    s_nd[m][c + 3] = __float2bfloat16(__fmul_rn(dv.w, dr));
    s_nm[m][c + 0] = __float2bfloat16(__fmul_rn(mv.x, mr));
    s_nm[m][c + 1] = __float2bfloat16(__fmul_rn(mv.y, mr));
    s_nm[m][c + 2] = __float2bfloat16(__fmul_rn(mv.z, mr));
    s_nm[m][c + 3] = __float2bfloat16(__fmul_rn(mv.w, mr));
  }
  __syncthreads();

  // 256 threads = 64 rank rows (r = tid >> 2) x 4 threads/row (lane4 = tid & 3).
  // Load down weights once into registers, reuse across all M rows.
  {
    const int r = tid >> 2;
    const int lane4 = tid & 3;
    const int c0 = lane4 * kColsPerLane;
    const __nv_bfloat16* wd_ptr = down + (static_cast<size_t>(ci) * kR + r) * kK + d0 + c0;
    const __nv_bfloat16* wm_ptr = wd_ptr + kD;

    float wd[kColsPerLane];
    float wm[kColsPerLane];
#pragma unroll
    for (int j = 0; j < kColsPerLane; j += 4) {
      const uint2 ud = *reinterpret_cast<const uint2*>(wd_ptr + j);
      const uint2 um = *reinterpret_cast<const uint2*>(wm_ptr + j);
      const __nv_bfloat16* bd = reinterpret_cast<const __nv_bfloat16*>(&ud);
      const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(&um);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        wd[j + q] = bf16_to_f32(bd[q]);
        wm[j + q] = bf16_to_f32(bm[q]);
      }
    }

    for (int m = 0; m < M; ++m) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < kColsPerLane; j += 4) {
        const uint2 u_nd = *reinterpret_cast<const uint2*>(&s_nd[m][c0 + j]);
        const uint2 u_nm = *reinterpret_cast<const uint2*>(&s_nm[m][c0 + j]);
        const __nv_bfloat16* b_nd = reinterpret_cast<const __nv_bfloat16*>(&u_nd);
        const __nv_bfloat16* b_nm = reinterpret_cast<const __nv_bfloat16*>(&u_nm);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          acc = __fadd_rn(acc, __fmul_rn(bf16_to_f32(b_nd[q]), wd[j + q]));
          acc = __fadd_rn(acc, __fmul_rn(bf16_to_f32(b_nm[q]), wm[j + q]));
        }
      }
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
      if (lane4 == 0) {
        atomicAdd(h_base + m * kR + r, acc);
      }
    }
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    atomicAdd(cnt_base + 1, 1u);
    while (ld_acquire_u32(cnt_base + 1) < static_cast<uint32_t>(kG)) {
    }
  }
  __syncthreads();

  // ---- Phase 3: copy h -> BF16 SMEM, last CTA resets workspace, up-project + mix ----
  const int total_h = M * kR;
  for (int idx = tid; idx < total_h; idx += kThreads) {
    const int m = idx >> 6;
    const int r = idx & 63;
    s_h[m][r] = __float2bfloat16(h_base[idx]);
  }
  __syncthreads();

  // All threads of this CTA are now done reading ws_ss and ws_h.
  if (tid == 0) {
    const uint32_t done = atomicAdd(cnt_base + 2, 1u) + 1u;
    s_is_last = (done == static_cast<uint32_t>(kG)) ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    for (int idx = tid; idx < M * 2; idx += kThreads) {
      ss_base[idx] = 0.f;
    }
    for (int idx = tid; idx < total_h; idx += kThreads) {
      h_base[idx] = 0.f;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      cnt_base[0] = 0u;
      cnt_base[1] = 0u;
      cnt_base[2] = 0u;
    }
  }

  // Up-projection & mix: 4 threads per output col c (16 ranks per thread = 2x uint4).
  {
    const int c = tid >> 2;
    const int lane4 = tid & 3;
    if (c < kC) {
      const int r0 = lane4 << 4;
      const size_t w_off = (static_cast<size_t>(ci) * kD + d0 + c) * kR + r0;
      const uint4 ug0 = *reinterpret_cast<const uint4*>(gain + w_off);
      const uint4 ug1 = *reinterpret_cast<const uint4*>(gain + w_off + 8);
      const uint4 uf0 = *reinterpret_cast<const uint4*>(forget + w_off);
      const uint4 uf1 = *reinterpret_cast<const uint4*>(forget + w_off + 8);
      const __nv_bfloat16* bg0 = reinterpret_cast<const __nv_bfloat16*>(&ug0);
      const __nv_bfloat16* bg1 = reinterpret_cast<const __nv_bfloat16*>(&ug1);
      const __nv_bfloat16* bf0 = reinterpret_cast<const __nv_bfloat16*>(&uf0);
      const __nv_bfloat16* bf1 = reinterpret_cast<const __nv_bfloat16*>(&uf1);

      float wg[16], wf[16];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        wg[q] = bf16_to_f32(bg0[q]);
        wg[8 + q] = bf16_to_f32(bg1[q]);
        wf[q] = bf16_to_f32(bf0[q]);
        wf[8 + q] = bf16_to_f32(bf1[q]);
      }

      float* out_ci = out + static_cast<size_t>(ci) * M * kD + d0 + c;
      for (int m = 0; m < M; ++m) {
        const uint4 uh0 = *reinterpret_cast<const uint4*>(&s_h[m][r0]);
        const uint4 uh1 = *reinterpret_cast<const uint4*>(&s_h[m][r0 + 8]);
        const __nv_bfloat16* bh0 = reinterpret_cast<const __nv_bfloat16*>(&uh0);
        const __nv_bfloat16* bh1 = reinterpret_cast<const __nv_bfloat16*>(&uh1);

        float g_acc = 0.f;
        float f_acc = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          const float h0 = bf16_to_f32(bh0[q]);
          const float h1 = bf16_to_f32(bh1[q]);
          g_acc = __fadd_rn(g_acc, __fmul_rn(h0, wg[q]));
          g_acc = __fadd_rn(g_acc, __fmul_rn(h1, wg[8 + q]));
          f_acc = __fadd_rn(f_acc, __fmul_rn(h0, wf[q]));
          f_acc = __fadd_rn(f_acc, __fmul_rn(h1, wf[8 + q]));
        }
        g_acc = __fadd_rn(g_acc, __shfl_xor_sync(0xffffffffu, g_acc, 1));
        g_acc = __fadd_rn(g_acc, __shfl_xor_sync(0xffffffffu, g_acc, 2));
        f_acc = __fadd_rn(f_acc, __shfl_xor_sync(0xffffffffu, f_acc, 1));
        f_acc = __fadd_rn(f_acc, __shfl_xor_sync(0xffffffffu, f_acc, 2));

        if (lane4 == 0) {
          const float dv = s_dest[m][c];
          const float mv = s_msg[m][c];
          const float keep = __fsub_rn(1.f, tanhf(f_acc));
          const float take = tanhf(g_acc);
          out_ci[static_cast<size_t>(m) * kD] = __fadd_rn(__fmul_rn(keep, dv), __fmul_rn(take, mv));
        }
      }
    }
  }
}

torch::Tensor ctrlfuse_forward(
    std::vector<torch::Tensor> dests,
    std::vector<torch::Tensor> msgs,
    torch::Tensor down,
    torch::Tensor gain,
    torch::Tensor forget,
    torch::Tensor ws_ss,
    torch::Tensor ws_h,
    torch::Tensor ws_cnt,
    double eps,
    int64_t cols_per_cta) {
  const int num = static_cast<int>(dests.size());
  TORCH_CHECK(num == 1 || num == 3, "inkling_ctrlfuse: num must be 1 or 3, got ", num);
  TORCH_CHECK(static_cast<int>(msgs.size()) == num, "inkling_ctrlfuse: msgs count mismatch");
  const int M = static_cast<int>(dests[0].size(0));
  TORCH_CHECK(M >= 1 && M <= kMaxM, "inkling_ctrlfuse: M must be in [1, 64], got ", M);
  TORCH_CHECK(dests[0].size(1) == kD, "inkling_ctrlfuse: D must be 2304");
  TORCH_CHECK(down.sizes() == torch::IntArrayRef({num, kR, kK}), "inkling_ctrlfuse: bad down shape");
  TORCH_CHECK(gain.sizes() == torch::IntArrayRef({num, kD, kR}), "inkling_ctrlfuse: bad gain shape");
  TORCH_CHECK(forget.sizes() == torch::IntArrayRef({num, kD, kR}), "inkling_ctrlfuse: bad forget shape");
  TORCH_CHECK(down.is_contiguous() && gain.is_contiguous() && forget.is_contiguous(),
              "inkling_ctrlfuse: weights must be contiguous");

  PtrTriple dp{}, mp{};
  for (int i = 0; i < num; ++i) {
    TORCH_CHECK(dests[i].is_cuda() && dests[i].is_contiguous() && dests[i].scalar_type() == at::kFloat,
                "inkling_ctrlfuse: dest must be contiguous CUDA FP32");
    TORCH_CHECK(msgs[i].is_cuda() && msgs[i].is_contiguous() && msgs[i].scalar_type() == at::kFloat,
                "inkling_ctrlfuse: msg must be contiguous CUDA FP32");
    dp.p[i] = dests[i].data_ptr<float>();
    mp.p[i] = msgs[i].data_ptr<float>();
  }

  const c10::cuda::CUDAGuard guard(down.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty({num, M, kD}, dests[0].options());

  float* ss_ptr = ws_ss.data_ptr<float>();
  float* h_ptr = ws_h.data_ptr<float>();
  uint32_t* cnt_ptr = reinterpret_cast<uint32_t*>(ws_cnt.data_ptr<int32_t>());
  const auto* down_ptr = reinterpret_cast<const __nv_bfloat16*>(down.data_ptr());
  const auto* gain_ptr = reinterpret_cast<const __nv_bfloat16*>(gain.data_ptr());
  const auto* forget_ptr = reinterpret_cast<const __nv_bfloat16*>(forget.data_ptr());
  float* out_ptr = out.data_ptr<float>();
  const float eps_f = static_cast<float>(eps);

  if (cols_per_cta == 16) {
    ctrlfuse_small_m_kernel<16><<<dim3(kD / 16, num), kThreads, 0, stream>>>(
        dp, mp, down_ptr, gain_ptr, forget_ptr, out_ptr, ss_ptr, h_ptr, cnt_ptr, M, eps_f);
  } else if (cols_per_cta == 32) {
    ctrlfuse_small_m_kernel<32><<<dim3(kD / 32, num), kThreads, 0, stream>>>(
        dp, mp, down_ptr, gain_ptr, forget_ptr, out_ptr, ss_ptr, h_ptr, cnt_ptr, M, eps_f);
  } else if (cols_per_cta == 48) {
    ctrlfuse_small_m_kernel<48><<<dim3(kD / 48, num), kThreads, 0, stream>>>(
        dp, mp, down_ptr, gain_ptr, forget_ptr, out_ptr, ss_ptr, h_ptr, cnt_ptr, M, eps_f);
  } else {
    TORCH_CHECK(false, "inkling_ctrlfuse: cols_per_cta must be 16, 32, or 48, got ", cols_per_cta);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace inkling_ctrlfuse

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ctrlfuse_forward", &inkling_ctrlfuse::ctrlfuse_forward,
        "SM120 single-launch small-M fused loop controller (norm + down + mix)");
}

// Fused SM120 CUDA q_l2_clip (D=128) + rel_l2_clip (D=16) for Inkling-2-Mini prefill attention prologues.
//
// Matches sglang.kernels.ops.layernorm.inkling2_qk_l2_clip.QKL2ClipFwd bit-for-bit (0 differing bits):
//   - Q (D=128): 8 threads/head x 2 contiguous 16-byte (8x BF16) chunks (cols 8t..8t+7 and 64+8t..64+8t+7),
//                sequential non-FMA sum of squares, descending butterfly XOR (4, 2, 1).
//   - R (D=16):  2 threads/head x 1 contiguous 16-byte (8x BF16) chunk (cols 0..7 and 8..15),
//                sequential non-FMA sum of squares, 2-lane XOR (1) — exact match to CuTe's 8-thread layout
//                where lanes 2..7 are predicated 0.0f, with zero idle threads in warp 0.
//   - Supports arbitrary 16-byte aligned row strides (strided qkvr slices), optional BF16 scales (rank 0/1/2),
//     and optional per-token FP32 output_scale (tau) with exact BF16 intermediate rounding.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace qr_clip_sm120 {

__device__ __forceinline__ float rsqrt_approx_f32(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float min_nan_f32(float a, float b) {
  float y;
  asm("min.NaN.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float (&f)[8]) {
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
  const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
  const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  const float2 f2 = __bfloat1622float2(b2);
  const float2 f3 = __bfloat1622float2(b3);
  f[0] = f0.x; f[1] = f0.y;
  f[2] = f1.x; f[3] = f1.y;
  f[4] = f2.x; f[5] = f2.y;
  f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&f)[8]) {
  __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2),
                    *reinterpret_cast<const uint32_t*>(&b3));
}

template <int Q_SRANK, int R_SRANK, bool HAS_TAU>
__global__ void __launch_bounds__(160) k_fused_qr_l2_clip_sm120(
    const __nv_bfloat16* __restrict__ q_in, int64_t q_s0, int64_t q_s1,
    const __nv_bfloat16* __restrict__ q_scale, float q_thr, float q_eps,
    __nv_bfloat16* __restrict__ q_out,
    const __nv_bfloat16* __restrict__ r_in, int64_t r_s0, int64_t r_s1,
    const __nv_bfloat16* __restrict__ r_scale, float r_thr, float r_eps,
    __nv_bfloat16* __restrict__ r_out,
    const float* __restrict__ out_scale,
    int T, int H) {
  const int tid = threadIdx.x;

  // ---- Warps 0..3 (tid 0..127): Q L2 clip (D = 128), 16 heads per CTA (2 tokens x 8 heads), 8 threads/head.
  if (tid < 128) {
    const int g = tid >> 3;       // 0..15
    const int t = tid & 7;        // 0..7
    const int tok = static_cast<int>(blockIdx.y) * 2 + (g >> 3);
    const int head = static_cast<int>(blockIdx.x) * 8 + (g & 7);
    const bool valid = (tok < T) && (head < H);

    float x0[8], x1[8];
    float ss = 0.f;
    if (valid) {
      const __nv_bfloat16* qp = q_in + static_cast<int64_t>(tok) * q_s0 + static_cast<int64_t>(head) * q_s1 + t * 8;
      const uint4 v0 = *reinterpret_cast<const uint4*>(qp);
      const uint4 v1 = *reinterpret_cast<const uint4*>(qp + 64);
      unpack_bf16x8(v0, x0);
      unpack_bf16x8(v1, x1);
      if constexpr (Q_SRANK > 0) {
        const __nv_bfloat16* sp = q_scale + (Q_SRANK == 2 ? static_cast<int64_t>(head) * 128 : 0) + t * 8;
        float sc0[8], sc1[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sp), sc0);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sp + 64), sc1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          x0[i] = __fmul_rn(x0[i], sc0[i]);
          x1[i] = __fmul_rn(x1[i], sc1[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x0[i], x0[i], ss);
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x1[i], x1[i], ss);
    }
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));

    if (valid) {
      const float norm = (ss > 0.f) ? __fmul_rn(ss, rsqrt_approx_f32(ss)) : 0.f;
      const float coeff = min_nan_f32(1.0f, __fdiv_rn(q_thr, __fadd_rn(norm, q_eps)));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        x0[i] = __fmul_rn(x0[i], coeff);
        x1[i] = __fmul_rn(x1[i], coeff);
      }
      uint4 out0 = pack_bf16x8(x0);
      uint4 out1 = pack_bf16x8(x1);
      if constexpr (HAS_TAU) {
        const float tau = __ldg(out_scale + tok);
        unpack_bf16x8(out0, x0);
        unpack_bf16x8(out1, x1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          x0[i] = __fmul_rn(x0[i], tau);
          x1[i] = __fmul_rn(x1[i], tau);
        }
        out0 = pack_bf16x8(x0);
        out1 = pack_bf16x8(x1);
      }
      __nv_bfloat16* dst = q_out + (static_cast<int64_t>(tok) * H + head) * 128 + t * 8;
      *reinterpret_cast<uint4*>(dst) = out0;
      *reinterpret_cast<uint4*>(dst + 64) = out1;
    }
  } else {
    // ---- Warp 4 (tid 128..159): Rel L2 clip (D = 16) in parallel with Q, 2 lanes/head (100% active warp).
    const int lid = tid - 128;    // 0..31
    const int rg = lid >> 1;      // 0..15
    const int rt = lid & 1;       // 0: cols 0..7, 1: cols 8..15
    const int tok = static_cast<int>(blockIdx.y) * 2 + (rg >> 3);
    const int head = static_cast<int>(blockIdx.x) * 8 + (rg & 7);
    const bool valid = (tok < T) && (head < H);

    float rx[8];
    float rss = 0.f;
    if (valid) {
      const __nv_bfloat16* rp = r_in + static_cast<int64_t>(tok) * r_s0 + static_cast<int64_t>(head) * r_s1 + rt * 8;
      unpack_bf16x8(*reinterpret_cast<const uint4*>(rp), rx);
      if constexpr (R_SRANK > 0) {
        const __nv_bfloat16* sp = r_scale + (R_SRANK == 2 ? static_cast<int64_t>(head) * 16 : 0) + rt * 8;
        float rsc[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(sp), rsc);
#pragma unroll
        for (int i = 0; i < 8; ++i) rx[i] = __fmul_rn(rx[i], rsc[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) rss = fmaf(rx[i], rx[i], rss);
    }
    rss = __fadd_rn(rss, __shfl_xor_sync(0xffffffffu, rss, 1));

    if (valid) {
      const float rnorm = (rss > 0.f) ? __fmul_rn(rss, rsqrt_approx_f32(rss)) : 0.f;
      const float rcoeff = min_nan_f32(1.0f, __fdiv_rn(r_thr, __fadd_rn(rnorm, r_eps)));
#pragma unroll
      for (int i = 0; i < 8; ++i) rx[i] = __fmul_rn(rx[i], rcoeff);
      uint4 rout = pack_bf16x8(rx);
      if constexpr (HAS_TAU) {
        const float tau = __ldg(out_scale + tok);
        unpack_bf16x8(rout, rx);
#pragma unroll
        for (int i = 0; i < 8; ++i) rx[i] = __fmul_rn(rx[i], tau);
        rout = pack_bf16x8(rx);
      }
      __nv_bfloat16* rdst = r_out + (static_cast<int64_t>(tok) * H + head) * 16 + rt * 8;
      *reinterpret_cast<uint4*>(rdst) = rout;
    }
  }
}

void fused_qr_l2_clip_cuda(const torch::Tensor& q_in,
                           const c10::optional<torch::Tensor>& q_scale,
                           double q_thr,
                           double q_eps,
                           const torch::Tensor& q_out,
                           const torch::Tensor& r_in,
                           const c10::optional<torch::Tensor>& r_scale,
                           double r_thr,
                           double r_eps,
                           const torch::Tensor& r_out,
                           const c10::optional<torch::Tensor>& out_scale) {
  TORCH_CHECK(q_in.is_cuda() && r_in.is_cuda() && q_out.is_cuda() && r_out.is_cuda(),
              "fused_qr_l2_clip_cuda: inputs/outputs must be CUDA tensors");
  TORCH_CHECK(q_in.scalar_type() == at::kBFloat16 && r_in.scalar_type() == at::kBFloat16 &&
                  q_out.scalar_type() == at::kBFloat16 && r_out.scalar_type() == at::kBFloat16,
              "fused_qr_l2_clip_cuda: expects BF16 tensors");
  TORCH_CHECK(q_in.dim() == 3 && r_in.dim() == 3 && q_in.size(2) == 128 && r_in.size(2) == 16 &&
                  q_in.size(0) == r_in.size(0) && q_in.size(1) == r_in.size(1),
              "fused_qr_l2_clip_cuda: expects q [T, H, 128] and r [T, H, 16]");
  TORCH_CHECK(q_in.stride(2) == 1 && r_in.stride(2) == 1 && q_out.is_contiguous() && r_out.is_contiguous(),
              "fused_qr_l2_clip_cuda: contiguous last dim and outputs required");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q_in.data_ptr()) & 15u) == 0u &&
                  (reinterpret_cast<uintptr_t>(r_in.data_ptr()) & 15u) == 0u &&
                  (q_in.stride(0) & 7) == 0 && (q_in.stride(1) & 7) == 0 &&
                  (r_in.stride(0) & 7) == 0 && (r_in.stride(1) & 7) == 0,
              "fused_qr_l2_clip_cuda: 16-byte alignment required");

  const int T = static_cast<int>(q_in.size(0));
  const int H = static_cast<int>(q_in.size(1));
  if (T == 0 || H == 0) return;

  const __nv_bfloat16* qsp = nullptr;
  int q_srank = 0;
  if (q_scale.has_value() && q_scale->defined()) {
    TORCH_CHECK(q_scale->is_cuda() && q_scale->scalar_type() == at::kBFloat16 && q_scale->is_contiguous());
    q_srank = static_cast<int>(q_scale->dim());
    TORCH_CHECK(q_srank == 1 || q_srank == 2);
    qsp = reinterpret_cast<const __nv_bfloat16*>(q_scale->data_ptr());
  }
  const __nv_bfloat16* rsp = nullptr;
  int r_srank = 0;
  if (r_scale.has_value() && r_scale->defined()) {
    TORCH_CHECK(r_scale->is_cuda() && r_scale->scalar_type() == at::kBFloat16 && r_scale->is_contiguous());
    r_srank = static_cast<int>(r_scale->dim());
    TORCH_CHECK(r_srank == 1 || r_srank == 2);
    rsp = reinterpret_cast<const __nv_bfloat16*>(r_scale->data_ptr());
  }
  const float* taup = nullptr;
  const bool has_tau = out_scale.has_value() && out_scale->defined();
  if (has_tau) {
    TORCH_CHECK(out_scale->is_cuda() && out_scale->scalar_type() == at::kFloat && out_scale->is_contiguous() &&
                    out_scale->numel() >= T);
    taup = out_scale->data_ptr<float>();
  }

  c10::cuda::CUDAGuard guard(q_in.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_in.device().index()).stream();
  dim3 grid(static_cast<unsigned int>((H + 7) / 8), static_cast<unsigned int>((T + 1) / 2));
  dim3 block(160u);

  const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q_in.data_ptr());
  auto* qop = reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr());
  const auto* rp = reinterpret_cast<const __nv_bfloat16*>(r_in.data_ptr());
  auto* rop = reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr());
  const float qt = static_cast<float>(q_thr), qe = static_cast<float>(q_eps);
  const float rt = static_cast<float>(r_thr), re = static_cast<float>(r_eps);

#define LAUNCH_QR(QS, RS, HT)                                                                         \
  k_fused_qr_l2_clip_sm120<QS, RS, HT><<<grid, block, 0, stream>>>(                                   \
      qp, q_in.stride(0), q_in.stride(1), qsp, qt, qe, qop,                                           \
      rp, r_in.stride(0), r_in.stride(1), rsp, rt, re, rop, taup, T, H)

  if (!has_tau) {
    if (q_srank == 0 && r_srank == 0)      LAUNCH_QR(0, 0, false);
    else if (q_srank == 2 && r_srank == 2) LAUNCH_QR(2, 2, false);
    else if (q_srank == 2 && r_srank == 0) LAUNCH_QR(2, 0, false);
    else if (q_srank == 0 && r_srank == 2) LAUNCH_QR(0, 2, false);
    else if (q_srank == 1 && r_srank == 1) LAUNCH_QR(1, 1, false);
    else if (q_srank == 1 && r_srank == 0) LAUNCH_QR(1, 0, false);
    else if (q_srank == 0 && r_srank == 1) LAUNCH_QR(0, 1, false);
    else if (q_srank == 2 && r_srank == 1) LAUNCH_QR(2, 1, false);
    else                                   LAUNCH_QR(1, 2, false);
  } else {
    if (q_srank == 0 && r_srank == 0)      LAUNCH_QR(0, 0, true);
    else if (q_srank == 2 && r_srank == 2) LAUNCH_QR(2, 2, true);
    else if (q_srank == 2 && r_srank == 0) LAUNCH_QR(2, 0, true);
    else if (q_srank == 0 && r_srank == 2) LAUNCH_QR(0, 2, true);
    else if (q_srank == 1 && r_srank == 1) LAUNCH_QR(1, 1, true);
    else if (q_srank == 1 && r_srank == 0) LAUNCH_QR(1, 0, true);
    else if (q_srank == 0 && r_srank == 1) LAUNCH_QR(0, 1, true);
    else if (q_srank == 2 && r_srank == 1) LAUNCH_QR(2, 1, true);
    else                                   LAUNCH_QR(1, 2, true);
  }
#undef LAUNCH_QR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace qr_clip_sm120

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_qr_l2_clip_cuda", &qr_clip_sm120::fused_qr_l2_clip_cuda,
        "Fused SM120 CUDA q_l2_clip (D=128) + rel_l2_clip (D=16), bit-exact with CuTe QKL2ClipFwd");
}

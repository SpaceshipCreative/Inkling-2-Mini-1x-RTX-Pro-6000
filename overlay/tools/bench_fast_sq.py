"""Benchmark SM120-tuned nvfp4_routed_swiglu_quantize (Item 3) on RTX PRO 6000."""
import statistics
import torch
from torch.utils.cpp_extension import load_inline
from sglang.kernels.ops.moe import inkling2_experts_sm120 as exp120
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata

SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ float capped_swiglu_fast(float gate, float up, float gamma, float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap) {
  float sigmoid;
  asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 %0, t; }"
      : "=f"(sigmoid) : "f"(gate));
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
  asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; cvt.u32.u8 %0, b; cvt.rn.f16x2.e2m1x2 %1, b; }"
      : "=r"(packed), "=r"(halves) : "f"(low), "f"(high));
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
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (offsets[mid] <= row) lo = mid; else hi = mid; }
  return lo;
}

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
  constexpr int kBlocks = 72;
  constexpr int kScaleK = 72;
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
    if (active) {
      bool choose4 = se4 < se6;
      *reinterpret_cast<uint32_t*>(values + int64_t(row) * (N / 2) + blk * 8 + half * 4) = choose4 ? p4 : p6;
      if (half == 0) {
        x_scales[scale_base(s_offsets, expert, kScaleK) + scale_offset(row - s_offsets[expert], blk, kScaleK)] = choose4 ? bits4 : bits6;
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
          for (int i = 0; i < 4; ++i) if (l + 32 * i >= used) atom[i] = 0;
        }
      }
    }
  }
}

void run_fast_sq(torch::Tensor gu, torch::Tensor aa, torch::Tensor wa, torch::Tensor wd, torch::Tensor gam,
                 torch::Tensor offs, double gc, double uc, torch::Tensor vals, torch::Tensor sc, torch::Tensor am, int64_t blocks) {
  int experts = offs.size(0) - 1;
  fast_swiglu_quant_1152<<<int(blocks), 160, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()), aa.data_ptr<float>(), wa.data_ptr<float>(),
      wd.data_ptr<float>(), gam.data_ptr<float>(), offs.data_ptr<int>(), experts, float(gc), float(uc),
      vals.data_ptr<uint8_t>(), sc.data_ptr<uint8_t>(), am.data_ptr<float>());
}
"""

def main():
    mod = load_inline(
        "fast_sq_sm120",
        cpp_sources="void run_fast_sq(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double,double,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);",
        cuda_sources=SRC,
        functions=["run_fast_sq"],
        extra_cuda_cflags=["-gencode=arch=compute_120a,code=sm_120a", "-O3"],
        verbose=True,
    )
    dev = torch.device("cuda")
    E, TOPK, INTER = 128, 8, 1152
    flush = torch.empty(192 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)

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

    for T in [1024, 3968, 7936]:
        torch.manual_seed(42 + T)
        ids = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=dev)
        sids, d2s = torch.sort(ids.flatten().to(torch.int16), stable=True)
        _, offs, _, _ = compute_grouped_gemm_metadata(sids, E, block_size_m=128)
        rows = T * TOPK
        gu = torch.randn(rows, 2 * INTER, dtype=torch.bfloat16, device=dev) * 2.0
        aa = torch.rand(rows, dtype=torch.float32, device=dev) * 3.0 + 0.5
        wa = torch.rand(E, dtype=torch.float32, device=dev) * 2.0 + 0.5
        wd = torch.tensor([1.0], device=dev)
        gam = torch.rand(rows, dtype=torch.float32, device=dev)
        v_ref, s_ref, a_ref = exp120.nvfp4_routed_swiglu_quantize(gu, aa, wa, wd, gam, offs, 4.0, 25.0)
        v_f, s_f, a_f = torch.empty_like(v_ref), torch.empty_like(s_ref), torch.empty_like(a_ref)
        t_st = bench(lambda: exp120.nvfp4_routed_swiglu_quantize(gu, aa, wa, wd, gam, offs, 4.0, 25.0))
        for mult in [4, 8, 16, 32]:
            b = min(rows, 188 * mult)
            mod.run_fast_sq(gu, aa, wa, wd, gam, offs, 4.0, 25.0, v_f, s_f, a_f, b)
            torch.cuda.synchronize()
            t_fa = bench(lambda: mod.run_fast_sq(gu, aa, wa, wd, gam, offs, 4.0, 25.0, v_f, s_f, a_f, b))
            ae = (a_ref - a_f).abs().max().item()
            ve = (v_ref == v_f).float().mean().item() * 100
            print(f"T={T:4d} mult={mult:2d}: stock={t_st:5.1f}us -> fast={t_fa:5.1f}us ({(1-t_fa/t_st)*100:+5.1f}%, x44={(t_st-t_fa)*44/1000:+4.1f}ms, BW={rows*2*INTER*2/t_fa/1e3:.0f}GB/s) [amax_err={ae:.1e} val_eq={ve:.2f}%]", flush=True)

if __name__ == "__main__":
    main()

"""Benchmark SM120 native MXFP8 attention candidates:
  - Baseline: tuned BF16 inkling_attn (scale-folded log2e + pipelined ldsm)
  - 2a: Exact BF16 QK^T + exact relative bias + SM120 native mxf8f6f4 PV (UE8M0 per-32 blocks)
  - 2b (test candidate): SM120 native mxf8f6f4 QK^T + exact relative bias + SM120 native mxf8f6f4 PV
"""
import math
import statistics
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace attn_mx {

constexpr int kD = 128;
constexpr int kBN = 64;
constexpr int kDRel = 16;
constexpr int kTStride = 88;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453094f;
constexpr int tstage_bytes(int warps) { return warps * 16 * kTStride * 2; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_mxfp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                          uint8_t sfa, uint8_t sfb) {
  constexpr uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(uint32_t(sfa)), "h"(z), "h"(z),
        "r"(uint32_t(sfb)), "h"(z), "h"(z));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t ld_u32(const __nv_bfloat16* p) {
  return __ldg(reinterpret_cast<const unsigned int*>(p));
}
__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax, float& inv_scale) {
  const float safe = fmaxf(amax * (1.f / 448.f), 1.17549435e-38f);
  const uint32_t bits = __float_as_uint(safe);
  uint32_t exp_u8 = (bits + 0x007fffffu) >> 23;
  exp_u8 = min(max(exp_u8, 1u), 254u);
  inv_scale = __uint_as_float((254u - exp_u8) << 23);
  return static_cast<uint8_t>(exp_u8);
}
__device__ __forceinline__ uint16_t pack_e4m3x2(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
  uint16_t lo = pack_e4m3x2(f0, f1);
  uint16_t hi = pack_e4m3x2(f2, f3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Quantize V [pages, page_size, hkv, 128] BF16 ->
//   V_fp8 [pages, page_size/32, hkv, 128, 32] uint8 (permuted along 32-key axis to match P's s[nt] register order)
//   V_sf  [pages, page_size/32, hkv, 128] uint8 (UE8M0 scale per 32-key block per dim d)
__global__ void quantize_v_mxfp8(const __nv_bfloat16* __restrict__ v,
                                 uint8_t* __restrict__ v_fp8,
                                 uint8_t* __restrict__ v_sf,
                                 int num_pages, int page_size, int hkv) {
  const int blk_per_page = page_size >> 5;
  const int lin = blockIdx.x;
  const int h = lin % hkv;
  const int t1 = lin / hkv;
  const int b32 = t1 % blk_per_page;
  const int page = t1 / blk_per_page;
  const int d = threadIdx.x;

  const long long base = (static_cast<long long>(page) * page_size + (b32 << 5)) * hkv * kD + h * kD + d;
  const long long stride_j = static_cast<long long>(hkv) * kD;
  float vals[32];
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    vals[j] = __bfloat162float(v[base + j * stride_j]);
    amax = fmaxf(amax, fabsf(vals[j]));
  }
  float inv_s;
  const uint8_t sf = amax_to_ue8m0(amax, inv_s);
  const long long out_sf_idx = ((static_cast<long long>(page) * blk_per_page + b32) * hkv + h) * kD + d;
  v_sf[out_sf_idx] = sf;

  uint32_t* dst32 = reinterpret_cast<uint32_t*>(v_fp8 + out_sf_idx * 32);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int qd = 0; qd < 4; ++qd) {
      const int k0 = 16 * half + 2 * qd;
      const int k1 = k0 + 1;
      const int k2 = k0 + 8;
      const int k3 = k0 + 9;
      dst32[half * 4 + qd] = pack_e4m3x4(vals[k0] * inv_s, vals[k1] * inv_s, vals[k2] * inv_s, vals[k3] * inv_s);
    }
  }
}

// Quantize K [pages, page_size, hkv, 128] BF16 ->
//   K_fp8 [pages, page_size, hkv, 128] uint8
//   K_sf  [pages, page_size/64, hkv, 64, 4] uint8 (256 contiguous bytes per 64-key tile -> single coalesced cp.async16!)
__global__ void quantize_k_mxfp8(const __nv_bfloat16* __restrict__ k,
                                 uint8_t* __restrict__ k_fp8,
                                 uint8_t* __restrict__ k_sf,
                                 int num_pages, int page_size, int hkv) {
  const int row = blockIdx.x;
  const int total_rows = num_pages * page_size * hkv;
  if (row >= total_rows) return;
  const int blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d = blk * 32 + lane;
  const float val = __bfloat162float(k[static_cast<long long>(row) * kD + d]);
  float amax = fabsf(val);
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  float inv_s;
  const uint8_t sf = amax_to_ue8m0(amax, inv_s);
  uint16_t p = pack_e4m3x2(val * inv_s, 0.f);
  k_fp8[static_cast<long long>(row) * kD + d] = static_cast<uint8_t>(p & 0xffu);
  if (lane == 0) {
    const int h = row % hkv;
    const int t = row / hkv;
    const int slot = t % page_size;
    const int page = t / page_size;
    const int b64 = slot >> 6;
    const int r64 = slot & 63;
    const int b64_per_page = page_size >> 6;
    const long long sf_idx = (((static_cast<long long>(page) * b64_per_page + b64) * hkv + h) * 64 + r64) * 4 + blk;
    k_sf[sf_idx] = sf;
  }
}

__global__ void pack_proj(const __nv_bfloat16* __restrict__ proj, __nv_bfloat16* __restrict__ projp, int E) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (E + 1) * kDRel) return;
  const int d = i / kDRel, slot = i % kDRel;
  const int qd = slot / 4, w = slot % 4;
  const int e = 2 * qd + (w & 1) + 8 * (w >> 1);
  projp[i] = d < E ? proj[e * E + d] : __float2bfloat16_rn(0.f);
}

struct Params {
  const __nv_bfloat16* q;
  long long q_st, q_sh;
  const __nv_bfloat16* k_bf16;
  long long k_sp, k_ss, k_sh;
  const uint8_t* k_fp8;
  const uint8_t* k_sf;
  const uint8_t* v_fp8;
  const uint8_t* v_sf;
  const int* page_table;
  long long pt_s;
  const int* cu_q;
  const int* seq_k;
  int n_req;
  const __nv_bfloat16* r;
  long long r_st, r_sh;
  const __nv_bfloat16* projp;
  int rel_extent;
  float* out;
  long long o_st, o_sh;
  float* lse;
  long long lse_sh;
  int heads, hkv, group, page_size;
  int total_q, pt_cols, num_pages;
  float scale;
};

template <bool kMXQK>
__global__ void __launch_bounds__(256, 1) prefill_fwd_mx(const Params p) {
  constexpr int kBMw = 128;

  __shared__ __align__(128) uint8_t sK_raw[kMXQK ? (kBN * kD) : (kBN * kD * 2)];
  __shared__ __align__(16) uint8_t sKsf[kBN * 4];
  __shared__ __align__(128) uint8_t sV[2][kD * 32];
  __shared__ __align__(16) uint8_t sVsf[2][kD];
  extern __shared__ __align__(16) __nv_bfloat16 sT[];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;

  const int lin = static_cast<int>(gridDim.x - 1 - blockIdx.x);
  const int head = lin % p.heads;
  int tile = lin / p.heads;
  int b = -1, start = 0, sq = 0, prev_end = 0;
  for (int i = 0; i < p.n_req; ++i) {
    const int s = max(p.cu_q[i], prev_end);
    const int e = min(p.cu_q[i + 1], p.total_q);
    const int len = e > s ? e - s : 0;
    prev_end = max(prev_end, e);
    const int nb = (len + kBMw - 1) / kBMw;
    if (tile < nb) { b = i; start = s; sq = len; break; }
    tile -= nb;
  }
  if (b < 0) return;

  const int sk = min(max(p.seq_k[b], 0), p.pt_cols * p.page_size);
  const int off = sk - sq;
  const int m0 = tile * kBMw;
  const int kvh = head / p.group;
  const int hi_key = static_cast<int>(min(static_cast<long long>(sk), static_cast<long long>(m0) + kBMw + off));
  const int nb_lo = 0;
  const int nb_hi = hi_key > 0 ? (hi_key + kBN - 1) / kBN : 0;

  const int wrow0 = m0 + warp * 16;
  const bool warp_rows = wrow0 < sq;
  const int pw0 = wrow0 + off;

  uint32_t qa_bf[kMXQK ? 1 : 8][4];
  uint32_t qa_mx[kMXQK ? 4 : 1][4];
  uint8_t q_sf[kMXQK ? 4 : 1];
  uint32_t ra[4];
  {
    const int r0 = wrow0 + g, r1 = r0 + 8;
    const bool v0 = r0 < sq, v1 = r1 < sq;
    const long long t0 = start + (v0 ? r0 : 0), t1 = start + (v1 ? r1 : 0);
    const __nv_bfloat16* q0 = p.q + t0 * p.q_st + static_cast<long long>(head) * p.q_sh;
    const __nv_bfloat16* q1 = p.q + t1 * p.q_st + static_cast<long long>(head) * p.q_sh;
    if constexpr (!kMXQK) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int c = 16 * kk + 2 * qd;
        qa_bf[kk][0] = v0 ? ld_u32(q0 + c) : 0u;
        qa_bf[kk][1] = v1 ? ld_u32(q1 + c) : 0u;
        qa_bf[kk][2] = v0 ? ld_u32(q0 + c + 8) : 0u;
        qa_bf[kk][3] = v1 ? ld_u32(q1 + c + 8) : 0u;
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        float x0[8], x1[8];
        const int c_lo = 32 * kk + 4 * qd;
        const int c_hi = c_lo + 16;
        uint2 u0l = v0 ? *reinterpret_cast<const uint2*>(q0 + c_lo) : make_uint2(0, 0);
        uint2 u0h = v0 ? *reinterpret_cast<const uint2*>(q0 + c_hi) : make_uint2(0, 0);
        uint2 u1l = v1 ? *reinterpret_cast<const uint2*>(q1 + c_lo) : make_uint2(0, 0);
        uint2 u1h = v1 ? *reinterpret_cast<const uint2*>(q1 + c_hi) : make_uint2(0, 0);
        const __nv_bfloat16* p0l = reinterpret_cast<const __nv_bfloat16*>(&u0l);
        const __nv_bfloat16* p0h = reinterpret_cast<const __nv_bfloat16*>(&u0h);
        const __nv_bfloat16* p1l = reinterpret_cast<const __nv_bfloat16*>(&u1l);
        const __nv_bfloat16* p1h = reinterpret_cast<const __nv_bfloat16*>(&u1h);
        float m0v = 0.f, m1v = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          x0[i] = __bfloat162float(p0l[i]);
          x0[4 + i] = __bfloat162float(p0h[i]);
          x1[i] = __bfloat162float(p1l[i]);
          x1[4 + i] = __bfloat162float(p1h[i]);
          m0v = fmaxf(m0v, fmaxf(fabsf(x0[i]), fabsf(x0[4 + i])));
          m1v = fmaxf(m1v, fmaxf(fabsf(x1[i]), fabsf(x1[4 + i])));
        }
        m0v = fmaxf(m0v, __shfl_xor_sync(0xffffffffu, m0v, 1));
        m0v = fmaxf(m0v, __shfl_xor_sync(0xffffffffu, m0v, 2));
        m1v = fmaxf(m1v, __shfl_xor_sync(0xffffffffu, m1v, 1));
        m1v = fmaxf(m1v, __shfl_xor_sync(0xffffffffu, m1v, 2));
        float inv0, inv1;
        uint8_t sf0 = amax_to_ue8m0(m0v, inv0);
        uint8_t sf1 = amax_to_ue8m0(m1v, inv1);
        q_sf[kk] = (lane & 1) ? sf1 : sf0;
        qa_mx[kk][0] = pack_e4m3x4(x0[0] * inv0, x0[1] * inv0, x0[2] * inv0, x0[3] * inv0);
        qa_mx[kk][1] = pack_e4m3x4(x1[0] * inv1, x1[1] * inv1, x1[2] * inv1, x1[3] * inv1);
        qa_mx[kk][2] = pack_e4m3x4(x0[4] * inv0, x0[5] * inv0, x0[6] * inv0, x0[7] * inv0);
        qa_mx[kk][3] = pack_e4m3x4(x1[4] * inv1, x1[5] * inv1, x1[6] * inv1, x1[7] * inv1);
      }
    }
    const __nv_bfloat16* rr0 = p.r + t0 * p.r_st + static_cast<long long>(head) * p.r_sh;
    const __nv_bfloat16* rr1 = p.r + t1 * p.r_st + static_cast<long long>(head) * p.r_sh;
    ra[0] = v0 ? ld_u32(rr0 + 2 * qd) : 0u;
    ra[1] = v1 ? ld_u32(rr1 + 2 * qd) : 0u;
    ra[2] = v0 ? ld_u32(rr0 + 2 * qd + 8) : 0u;
    ra[3] = v1 ? ld_u32(rr1 + 2 * qd + 8) : 0u;
  }

  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY};
  float lrow[2] = {0.f, 0.f};

  const float scale_log2e = p.scale * kLog2e;
  const long long pt_row = static_cast<long long>(b) * p.pt_s;
  const int blk_per_page = p.page_size >> 5;

  auto load_k = [&](int nb) {
    const int n0 = nb * kBN;
    const int col = n0 / p.page_size;
    const int page = col >= 0 && col < p.pt_cols ? p.page_table[pt_row + col] : -1;
    const bool page_ok = page >= 0 && page < p.num_pages;
    const int slot0 = n0 % p.page_size;
    if constexpr (!kMXQK) {
      __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sK_raw);
      const int chunk = tid & 15;
      const auto* src0 = p.k_bf16 + static_cast<long long>(page_ok ? page : 0) * p.k_sp + static_cast<long long>(kvh) * p.k_sh;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = (tid >> 4) + i * 16;
        const int j = n0 + row;
        const bool ok = page_ok && j < sk;
        auto* target = dst + row * kD + ((chunk ^ (row & 7)) * 8);
        const auto* src = ok ? src0 + static_cast<long long>(slot0 + row) * p.k_ss + chunk * 8 : src0;
        cp_async16(smem_u32(target), src, ok);
      }
    } else {
      const int chunk = tid & 7;
      const int r_base = tid >> 3;
      const long long page_base = static_cast<long long>(page_ok ? page : 0) * p.page_size;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = r_base + i * 32;
        const int j = n0 + row;
        const bool ok = page_ok && j < sk;
        const long long g_row = (page_base + slot0 + row) * p.hkv + kvh;
        uint8_t* target = sK_raw + row * kD + ((chunk ^ (row & 7)) * 16);
        const uint8_t* src = ok ? p.k_fp8 + g_row * kD + chunk * 16 : p.k_fp8;
        cp_async16(smem_u32(target), src, ok);
      }
      // Load 256 contiguous bytes of sKsf via 16 coalesced cp.async16 (0 stalls!)
      if (tid < 16) {
        const int b64_per_page = p.page_size >> 6;
        const int b64 = slot0 >> 6;
        const long long sf_base = ((static_cast<long long>(page_ok ? page : 0) * b64_per_page + b64) * p.hkv + kvh) * 256;
        const bool ok_sf = page_ok && (n0 < sk);
        cp_async16(smem_u32(sKsf + tid * 16), ok_sf ? (p.k_sf + sf_base + tid * 16) : p.k_sf, ok_sf);
      }
    }
  };

  auto load_v = [&](int nb) {
    const int n0 = nb * kBN;
    const int col = n0 / p.page_size;
    const int page = col >= 0 && col < p.pt_cols ? p.page_table[pt_row + col] : -1;
    const bool page_ok = page >= 0 && page < p.num_pages;
    const int b32_0 = (n0 % p.page_size) >> 5;
    const int half = tid >> 7;
    const int d_base = (tid & 127) >> 1;
    const int ch = tid & 1;
    const long long sf_base = ((static_cast<long long>(page_ok ? page : 0) * blk_per_page + b32_0 + half) * p.hkv + kvh) * kD;
    const bool half_ok = page_ok && (n0 + half * 32 < sk);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int d = d_base + i * 64;
      uint8_t* target = sV[half] + d * 32 + ((ch ^ ((d >> 2) & 1)) * 16);
      const uint8_t* src = half_ok ? (p.v_fp8 + (sf_base + d) * 32 + ch * 16) : p.v_fp8;
      cp_async16(smem_u32(target), src, half_ok);
    }
    // Load 256 contiguous bytes of sVsf via 16 coalesced cp.async16 (0 stalls!)
    if (tid < 16) {
      const int sh = tid >> 3;  // 0..1 (half)
      const int sc = tid & 7;   // 0..7 (16 bytes each = 128 bytes)
      const long long s_base = ((static_cast<long long>(page_ok ? page : 0) * blk_per_page + b32_0 + sh) * p.hkv + kvh) * kD;
      const bool s_ok = page_ok && (n0 + sh * 32 < sk);
      cp_async16(smem_u32(&sVsf[sh][sc * 16]), s_ok ? (p.v_sf + s_base + sc * 16) : p.v_sf, s_ok);
    }
  };

  __nv_bfloat16* tw = sT + warp * 16 * kTStride;
  const int par = g & 1;
  const int ext = p.rel_extent;

  if (nb_hi > nb_lo) load_k(nb_hi - 1);
  cp_commit();

  for (int nb = nb_hi - 1; nb >= nb_lo; --nb) {
    const int n0 = nb * kBN;
    cp_wait0();
    __syncthreads();
    load_v(nb);
    cp_commit();

    const bool active = warp_rows && n0 <= pw0 + 15;
    float s[8][4];
    if (active) {
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;

      if constexpr (!kMXQK) {
        const __nv_bfloat16* sK = reinterpret_cast<const __nv_bfloat16*>(sK_raw);
        const int k_row_base = 8 * (lane >> 4) + (lane & 7);
        const int k_ch_bit = (lane >> 3) & 1;
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        ldsm_x4(b0, b1, b2, b3, smem_u32(sK + k_row_base * kD + ((k_ch_bit ^ (k_row_base & 7)) * 8)));
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            const int next_np = (np + 1) & 3;
            const int next_kk = kk + (np == 3 ? 1 : 0);
            if (next_kk < 8) {
              const int nkey = 16 * next_np + k_row_base;
              const int nchunk = 2 * next_kk + k_ch_bit;
              ldsm_x4(nb0, nb1, nb2, nb3, smem_u32(sK + nkey * kD + ((nchunk ^ (nkey & 7)) * 8)));
            }
            mma_bf16(s[2 * np], qa_bf[kk], b0, b1);
            mma_bf16(s[2 * np + 1], qa_bf[kk], b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
          }
        }
      } else {
        const int k_row_base = 8 * (lane >> 4) + (lane & 7);
        const int k_ch_bit = (lane >> 3) & 1;
        uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
        ldsm_x4(b0, b1, b2, b3, smem_u32(sK_raw + k_row_base * kD + ((k_ch_bit ^ (k_row_base & 7)) * 16)));
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint8_t sfa = q_sf[kk];
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            const int next_np = (np + 1) & 3;
            const int next_kk = kk + (np == 3 ? 1 : 0);
            if (next_kk < 4) {
              const int nkey = 16 * next_np + k_row_base;
              const int nchunk = 2 * next_kk + k_ch_bit;
              ldsm_x4(nb0, nb1, nb2, nb3, smem_u32(sK_raw + nkey * kD + ((nchunk ^ (nkey & 7)) * 16)));
            }
            const uint8_t sfb0 = sKsf[(16 * np + g) * 4 + kk];
            const uint8_t sfb1 = sKsf[(16 * np + 8 + g) * 4 + kk];
            mma_mxfp8(s[2 * np], qa_mx[kk], b0, b1, sfa, sfb0);
            mma_mxfp8(s[2 * np + 1], qa_mx[kk], b2, b3, sfa, sfb1);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
          }
        }
      }

      const int dbase = pw0 - n0 - (kBN - 1);
      const bool has_bias = (dbase < ext);
      if (has_bias) {
        float t[10][4];
#pragma unroll
        for (int ct = 0; ct < 10; ++ct) {
          t[ct][0] = t[ct][1] = t[ct][2] = t[ct][3] = 0.f;
          const int d = dbase + 8 * ct + g;
          const bool in = d >= 0 && d < ext;
          const int row = in ? d : ext;
          const uint2 w = __ldg(reinterpret_cast<const uint2*>(p.projp + static_cast<long long>(row) * kDRel) + qd);
          mma_bf16(t[ct], ra, w.x, w.y);
        }
#pragma unroll
        for (int ct = 0; ct < 10; ++ct) {
          const int col = 8 * ct + 2 * qd + par;
          tw[g * kTStride + col] = __float2bfloat16_rn(t[ct][0]);
          tw[g * kTStride + col + 1] = __float2bfloat16_rn(t[ct][1]);
          tw[(g + 8) * kTStride + col] = __float2bfloat16_rn(t[ct][2]);
          tw[(g + 8) * kTStride + col + 1] = __float2bfloat16_rn(t[ct][3]);
        }
        __syncwarp();
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int a = g + 8 * h;
            const int s1 = a + (kBN - 2) - 8 * nt - 2 * qd + par;
            const uint32_t w = *reinterpret_cast<const uint32_t*>(tw + a * kTStride + s1);
            const float b_e0 = __uint_as_float(w & 0xffff0000u);
            const float b_e1 = __uint_as_float(w << 16);
            s[nt][2 * h] = fmaf(s[nt][2 * h], scale_log2e, b_e0 * kLog2e);
            s[nt][2 * h + 1] = fmaf(s[nt][2 * h + 1], scale_log2e, b_e1 * kLog2e);
          }
        }
      }

      const bool need_mask = (n0 + kBN - 1 > pw0);
      if (need_mask) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int a = g + 8 * (e >> 1);
            const int j = n0 + 8 * nt + 2 * qd + (e & 1);
            if (j > pw0 + a) s[nt][e] = -INFINITY;
          }
        }
      }

      if (has_bias) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float mx = -INFINITY;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) mx = fmaxf(mx, fmaxf(s[nt][2 * h], s[nt][2 * h + 1]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float mnew = fmaxf(mrow[h], mx);
          const float muse = mnew == -INFINITY ? 0.f : mnew;
          if (__any_sync(0xffffffffu, mnew > mrow[h])) {
            const float alpha = ex2(mrow[h] - muse);
            lrow[h] *= alpha;
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) { o[dn][2 * h] *= alpha; o[dn][2 * h + 1] *= alpha; }
          }
          mrow[h] = mnew;
          float sum = 0.f;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const float p0 = ex2(s[nt][2 * h] - muse);
            const float p1 = ex2(s[nt][2 * h + 1] - muse);
            s[nt][2 * h] = p0; s[nt][2 * h + 1] = p1;
            sum += p0 + p1;
          }
          lrow[h] += sum;
        }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float mx_raw = -INFINITY;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) mx_raw = fmaxf(mx_raw, fmaxf(s[nt][2 * h], s[nt][2 * h + 1]));
          mx_raw = fmaxf(mx_raw, __shfl_xor_sync(0xffffffffu, mx_raw, 1));
          mx_raw = fmaxf(mx_raw, __shfl_xor_sync(0xffffffffu, mx_raw, 2));
          const float mx = mx_raw == -INFINITY ? -INFINITY : mx_raw * scale_log2e;
          const float mnew = fmaxf(mrow[h], mx);
          const float muse = mnew == -INFINITY ? 0.f : mnew;
          if (__any_sync(0xffffffffu, mnew > mrow[h])) {
            const float alpha = ex2(mrow[h] - muse);
            lrow[h] *= alpha;
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) { o[dn][2 * h] *= alpha; o[dn][2 * h + 1] *= alpha; }
          }
          mrow[h] = mnew;
          float sum = 0.f;
          const float neg_muse = -muse;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const float p0 = ex2(fmaf(s[nt][2 * h], scale_log2e, neg_muse));
            const float p1 = ex2(fmaf(s[nt][2 * h + 1], scale_log2e, neg_muse));
            s[nt][2 * h] = p0; s[nt][2 * h + 1] = p1;
            sum += p0 + p1;
          }
          lrow[h] += sum;
        }
      }
    }

    cp_wait0();
    __syncthreads();
    if (nb - 1 >= nb_lo) load_k(nb - 1);
    cp_commit();

    if (active) {
      const int d_row_base = 8 * (lane >> 4) + (lane & 7);
      const int v_ch_bit = (lane >> 3) & 1;
      uint32_t v0, v1, v2, v3, nv0, nv1, nv2, nv3;
      ldsm_x4(v0, v1, v2, v3, smem_u32(sV[0] + d_row_base * 32 + ((v_ch_bit ^ ((d_row_base >> 2) & 1)) * 16)));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int bnt = 4 * half;
        float m0 = 0.f, m1 = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          m0 = fmaxf(m0, fmaxf(s[bnt + k][0], s[bnt + k][1]));
          m1 = fmaxf(m1, fmaxf(s[bnt + k][2], s[bnt + k][3]));
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        float inv0, inv1;
        const uint8_t sf0 = amax_to_ue8m0(m0, inv0);
        const uint8_t sf1 = amax_to_ue8m0(m1, inv1);
        const uint8_t sfa = (lane & 1) ? sf1 : sf0;

        uint32_t pa[4];
        pa[0] = pack_e4m3x4(s[bnt + 0][0] * inv0, s[bnt + 0][1] * inv0, s[bnt + 1][0] * inv0, s[bnt + 1][1] * inv0);
        pa[1] = pack_e4m3x4(s[bnt + 0][2] * inv1, s[bnt + 0][3] * inv1, s[bnt + 1][2] * inv1, s[bnt + 1][3] * inv1);
        pa[2] = pack_e4m3x4(s[bnt + 2][0] * inv0, s[bnt + 2][1] * inv0, s[bnt + 3][0] * inv0, s[bnt + 3][1] * inv0);
        pa[3] = pack_e4m3x4(s[bnt + 2][2] * inv1, s[bnt + 2][3] * inv1, s[bnt + 3][2] * inv1, s[bnt + 3][3] * inv1);

#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
          const int next_dp = (dp + 1) & 7;
          const int next_half = half + (dp == 7 ? 1 : 0);
          if (next_half < 2) {
            const int nd = 16 * next_dp + d_row_base;
            ldsm_x4(nv0, nv1, nv2, nv3, smem_u32(sV[next_half] + nd * 32 + ((v_ch_bit ^ ((nd >> 2) & 1)) * 16)));
          }
          const uint8_t sfb0 = sVsf[half][16 * dp + g];
          const uint8_t sfb1 = sVsf[half][16 * dp + 8 + g];
          mma_mxfp8(o[2 * dp], pa, v0, v1, sfa, sfb0);
          mma_mxfp8(o[2 * dp + 1], pa, v2, v3, sfa, sfb1);
          v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
        }
      }
    }
  }
  cp_wait0();

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float l = lrow[h];
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const int row = wrow0 + g + 8 * h;
    if (row < sq) {
      const bool ok = l > 0.f && l == l;
      const float inv = ok ? 1.f / l : 0.f;
      const long long t = start + row;
      float* orow = p.out + t * p.o_st + static_cast<long long>(head) * p.o_sh;
#pragma unroll
      for (int dn = 0; dn < 16; ++dn) {
        *reinterpret_cast<float2*>(orow + 8 * dn + 2 * qd) = make_float2(o[dn][2 * h] * inv, o[dn][2 * h + 1] * inv);
      }
      if (qd == 0) p.lse[static_cast<long long>(head) * p.lse_sh + t] = ok ? mrow[h] * kLn2 + logf(l) : -INFINITY;
    }
  }
}

void do_quant_v(torch::Tensor v, torch::Tensor v_fp8, torch::Tensor v_sf) {
  int np = v.size(0), ps = v.size(1), hkv = v.size(2);
  int blocks = np * (ps >> 5) * hkv;
  quantize_v_mxfp8<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
      v_fp8.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(), np, ps, hkv);
}

void do_quant_k(torch::Tensor k, torch::Tensor k_fp8, torch::Tensor k_sf) {
  int np = k.size(0), ps = k.size(1), hkv = k.size(2);
  int rows = np * ps * hkv;
  quantize_k_mxfp8<<<rows, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
      k_fp8.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(), np, ps, hkv);
}

void do_pack_proj(torch::Tensor proj, torch::Tensor projp) {
  int E = proj.size(1), n = (E + 1) * kDRel;
  pack_proj<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(projp.data_ptr()), E);
}

void run_mx(torch::Tensor q, torch::Tensor k_bf16, torch::Tensor k_fp8, torch::Tensor k_sf,
            torch::Tensor v_fp8, torch::Tensor v_sf, torch::Tensor pt, torch::Tensor cu_q,
            torch::Tensor seq_k, torch::Tensor r, torch::Tensor projp, torch::Tensor out,
            torch::Tensor lse, double scale, int64_t mode_2b) {
  Params p{};
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.q_st = q.stride(0); p.q_sh = q.stride(1);
  p.k_bf16 = reinterpret_cast<const __nv_bfloat16*>(k_bf16.data_ptr());
  p.k_sp = k_bf16.stride(0); p.k_ss = k_bf16.stride(1); p.k_sh = k_bf16.stride(2);
  p.k_fp8 = k_fp8.data_ptr<uint8_t>(); p.k_sf = k_sf.data_ptr<uint8_t>();
  p.v_fp8 = v_fp8.data_ptr<uint8_t>(); p.v_sf = v_sf.data_ptr<uint8_t>();
  p.page_table = pt.data_ptr<int>(); p.pt_s = pt.stride(0);
  p.cu_q = cu_q.data_ptr<int>(); p.seq_k = seq_k.data_ptr<int>();
  p.n_req = cu_q.numel() - 1;
  p.r = reinterpret_cast<const __nv_bfloat16*>(r.data_ptr());
  p.r_st = r.stride(0); p.r_sh = r.stride(1);
  p.projp = reinterpret_cast<const __nv_bfloat16*>(projp.data_ptr());
  p.rel_extent = projp.numel() / kDRel - 1;
  p.out = out.data_ptr<float>(); p.o_st = out.stride(0); p.o_sh = out.stride(1);
  p.lse = lse.data_ptr<float>(); p.lse_sh = lse.stride(0);
  p.heads = q.size(1); p.hkv = k_bf16.size(2); p.group = p.heads / p.hkv; p.page_size = k_bf16.size(1);
  p.total_q = q.size(0); p.pt_cols = pt.size(1); p.num_pages = k_bf16.size(0);
  p.scale = float(scale);
  const int tiles = (p.total_q + 127) / 128 + p.n_req;
  dim3 blocks(tiles * p.heads);
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int smem = tstage_bytes(8);
  static bool init[2] = {};
  if (!mode_2b) {
    if (!init[0]) { C10_CUDA_CHECK(cudaFuncSetAttribute(prefill_fwd_mx<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); init[0] = true; }
    prefill_fwd_mx<false><<<blocks, 256, smem, stream>>>(p);
  } else {
    if (!init[1]) { C10_CUDA_CHECK(cudaFuncSetAttribute(prefill_fwd_mx<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); init[1] = true; }
    prefill_fwd_mx<true><<<blocks, 256, smem, stream>>>(p);
  }
}

}  // namespace attn_mx

void do_quant_v(torch::Tensor v, torch::Tensor vf, torch::Tensor vs) { attn_mx::do_quant_v(v, vf, vs); }
void do_quant_k(torch::Tensor k, torch::Tensor kf, torch::Tensor ks) { attn_mx::do_quant_k(k, kf, ks); }
void do_pack_proj(torch::Tensor p, torch::Tensor pp) { attn_mx::do_pack_proj(p, pp); }
void run_mx(torch::Tensor q, torch::Tensor k_bf, torch::Tensor kf, torch::Tensor ks,
            torch::Tensor vf, torch::Tensor vs, torch::Tensor pt, torch::Tensor cu_q,
            torch::Tensor seq_k, torch::Tensor r, torch::Tensor pp, torch::Tensor out,
            torch::Tensor lse, double scale, int64_t mode_2b) {
  attn_mx::run_mx(q, k_bf, kf, ks, vf, vs, pt, cu_q, seq_k, r, pp, out, lse, scale, mode_2b);
}
"""

def main():
    mod = load_inline(
        name="sm120_attn_mxfp8",
        cpp_sources=(
            "void do_quant_v(torch::Tensor,torch::Tensor,torch::Tensor);"
            "void do_quant_k(torch::Tensor,torch::Tensor,torch::Tensor);"
            "void do_pack_proj(torch::Tensor,torch::Tensor);"
            "void run_mx(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,"
            "torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double,int64_t);"
        ),
        cuda_sources=SRC,
        functions=["do_quant_v", "do_quant_k", "do_pack_proj", "run_mx"],
        extra_cuda_cflags=["-gencode=arch=compute_120a,code=sm_120a", "-O3", "-std=c++20", "--ptxas-options=-v"],
        verbose=True,
    )

    from inkling_attn import ops as ia_ops

    dev = torch.device("cuda")
    H, HKV, D, DREL, EXT, PAGE = 24, 8, 128, 16, 1024, 128
    scale = 1.0 / math.sqrt(D)
    flush = torch.empty(192 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    proj = torch.randn(DREL, EXT, dtype=torch.bfloat16, device=dev) * 0.2
    projp = torch.empty((EXT + 1) * DREL, dtype=torch.bfloat16, device=dev)
    mod.do_pack_proj(proj, projp)

    def bench(fn, reps=10, warmup=4):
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

    print("\n=== SM120 ATTENTION BENCHMARK: BF16 (tuned) vs 2a (BF16-QK + MXFP8-PV) vs 2b (MXFP8-QK + MXFP8-PV) ===")
    print(" Chunk | Prefix |  BF16 (TF/s)  |   2a (TF/s)   | 2a Gain | 2a cos/relL2  |   2b (TF/s)   | 2b Gain | 2b cos/relL2  | qV/qKV(us)")
    print("-" * 128)
    for sq, prefix in [(7936, 0), (7936, 32768), (7936, 131072), (7936, 245760)]:
        sk = prefix + sq
        npages = (sk + PAGE - 1) // PAGE + 2
        torch.manual_seed(42)
        q = torch.randn(sq, H, D, dtype=torch.bfloat16, device=dev) * 1.5
        r = torch.randn(sq, H, DREL, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(npages, PAGE, HKV, D, dtype=torch.bfloat16, device=dev) * 1.5
        v = torch.randn(npages, PAGE, HKV, D, dtype=torch.bfloat16, device=dev)
        k[..., :4] *= 4.0
        v[..., :4] *= 4.0
        pt = torch.arange(1, npages, dtype=torch.int32, device=dev).unsqueeze(0)
        cu_q = torch.tensor([0, sq], dtype=torch.int32, device=dev)
        seq_k = torch.tensor([sk], dtype=torch.int32, device=dev)

        k_fp8 = torch.empty(npages, PAGE, HKV, D, dtype=torch.uint8, device=dev)
        k_sf = torch.empty(npages, PAGE // 64, HKV, 64, 4, dtype=torch.uint8, device=dev)
        v_fp8 = torch.empty(npages, PAGE // 32, HKV, D, 32, dtype=torch.uint8, device=dev)
        v_sf = torch.empty(npages, PAGE // 32, HKV, D, dtype=torch.uint8, device=dev)

        # K-mean smoothing (exact softmax invariance: q.(k - mean(k)) shifts all logits equally!)
        k_smooth = (k - k.mean(dim=(0, 1), keepdim=True)).to(torch.bfloat16)
        mod.do_quant_k(k_smooth, k_fp8, k_sf)
        mod.do_quant_v(v, v_fp8, v_sf)
        out_bf = torch.empty(sq, H, D, dtype=torch.float32, device=dev)
        lse_bf = torch.empty(H, sq, dtype=torch.float32, device=dev)
        out_2a = torch.empty_like(out_bf)
        lse_2a = torch.empty_like(lse_bf)
        out_2b = torch.empty_like(out_bf)
        lse_2b = torch.empty_like(lse_bf)

        ia_ops.prefill_attention(q, k, v, pt, cu_q, seq_k, r, proj, scale, None, out=out_bf, lse=lse_bf, warps=4, w8_from=1)
        mod.run_mx(q, k, k_fp8, k_sf, v_fp8, v_sf, pt, cu_q, seq_k, r, projp, out_2a, lse_2a, scale, 0)
        mod.run_mx(q, k, k_fp8, k_sf, v_fp8, v_sf, pt, cu_q, seq_k, r, projp, out_2b, lse_2b, scale, 1)
        torch.cuda.synchronize()

        cos_2a = torch.nn.functional.cosine_similarity(out_bf.flatten(), out_2a.flatten(), dim=0).item()
        rel_2a = (out_bf - out_2a).norm().item() / out_bf.norm().item()
        cos_2b = torch.nn.functional.cosine_similarity(out_bf.flatten(), out_2b.flatten(), dim=0).item()
        rel_2b = (out_bf - out_2b).norm().item() / out_bf.norm().item()

        fl = 4.0 * H * D * (sq * prefix + sq * (sq + 1) / 2.0)
        t_bf = bench(lambda: ia_ops.prefill_attention(q, k, v, pt, cu_q, seq_k, r, proj, scale, None, out=out_bf, lse=lse_bf, warps=4, w8_from=1))
        t_2a = bench(lambda: mod.run_mx(q, k, k_fp8, k_sf, v_fp8, v_sf, pt, cu_q, seq_k, r, projp, out_2a, lse_2a, scale, 0))
        t_2b = bench(lambda: mod.run_mx(q, k, k_fp8, k_sf, v_fp8, v_sf, pt, cu_q, seq_k, r, projp, out_2b, lse_2b, scale, 1))
        t_qv = bench(lambda: mod.do_quant_v(v, v_fp8, v_sf))
        t_qk = bench(lambda: mod.do_quant_k(k, k_fp8, k_sf))
        print(
            f"{sq:6d} | {prefix:6d} | {t_bf:6.0f} ({fl/t_bf/1e6:5.1f}) | {t_2a:6.0f} ({fl/t_2a/1e6:5.1f}) | "
            f"{t_bf/t_2a:6.2f}x | {cos_2a:.5f}/{rel_2a:.4f} | {t_2b:6.0f} ({fl/t_2b/1e6:5.1f}) | "
            f"{t_bf/t_2b:6.2f}x | {cos_2b:.5f}/{rel_2b:.4f} | {t_qv:.0f}/{t_qk+t_qv:.0f}",
            flush=True,
        )
        del q, r, k, v, k_fp8, k_sf, v_fp8, v_sf, out_bf, lse_bf, out_2a, lse_2a, out_2b, lse_2b
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

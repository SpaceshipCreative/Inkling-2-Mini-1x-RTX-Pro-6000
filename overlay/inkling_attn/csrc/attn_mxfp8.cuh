// SM120 native MXFP8 (mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.e4m3.e4m3.ue8m0) prefill attention
// for Inkling-2-Mini global causal layers:
//   - 2a (kMXQK = false): Exact BF16 QK^T + exact relative bias + exact FP32 lse/sink + SM120 MXFP8 PV
//                         (+15-16% faster across 0..245K, cos=0.99959, bit-exact QK/lse/sink)
//   - 2b (kMXQK = true):  Test candidate: SM120 MXFP8 QK^T + exact relative bias + SM120 MXFP8 PV
//                         (+43-45% faster across 0..245K, gated behind INKLING_ATTN_MXFP8_QK=1)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

#include "kv12s_unpack.cuh"

namespace inkling_attn_mx {

constexpr int kD = 128;
constexpr int kBN = 64;
constexpr int kDRel = 16;
constexpr int kTStride = 88;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453094f;
constexpr int tstage_bytes() { return 0; }
constexpr int kKMeanSplit = 16;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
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
__device__ __forceinline__ float sigmoid_exact(float x) {
  return 1.f / (1.f + expf(-x));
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

// Persistent active-page V quantizer (zero host sync, CUDA-graph safe, only touches pages in seq_k[0..n_req-1]).
// Output layout:
//   v_fp8 [num_pages, page_size/32, hkv, 128, 32] uint8 (permuted along 32-key axis for direct ldsm_x4 -> mma_mxfp8)
//   v_sf  [num_pages, page_size/32, hkv, 128]     uint8 (UE8M0 scale per 32-key block per dim d)
__global__ void quantize_active_v_mxfp8(const __nv_bfloat16* __restrict__ v,
                                        long long v_sp, long long v_ss, long long v_sh,
                                        const int* __restrict__ page_table, long long pt_s,
                                        const int* __restrict__ cu_q,
                                        const int* __restrict__ seq_k, int n_req,
                                        int pt_cols, int num_pages, int page_size, int hkv,
                                        uint8_t* __restrict__ v_fp8,
                                        uint8_t* __restrict__ v_sf) {
  __shared__ __align__(16) uint32_t s_out[kD][8];  // 4 KiB staging for 100% coalesced uint4 global writes
  const int blk_per_page = page_size >> 5;
  const int d = threadIdx.x;  // 0..127

  int total_units = 0;
  for (int r = 0; r < n_req; ++r) {
    if (cu_q[r + 1] <= cu_q[r]) continue;
    const int sk = min(max(seq_k[r], 0), pt_cols * page_size);
    const int b32_cnt = (sk + 31) >> 5;
    total_units += b32_cnt * hkv;
  }

  for (int unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
    int rem = unit;
    int req = 0, b32_global = 0, h = 0;
    for (int r = 0; r < n_req; ++r) {
      if (cu_q[r + 1] <= cu_q[r]) continue;
      const int sk = min(max(seq_k[r], 0), pt_cols * page_size);
      const int u_r = ((sk + 31) >> 5) * hkv;
      if (rem < u_r) {
        req = r;
        h = rem % hkv;
        b32_global = rem / hkv;
        break;
      }
      rem -= u_r;
    }
    const int col = b32_global / blk_per_page;
    const int b32 = b32_global % blk_per_page;
    const int page = page_table[static_cast<long long>(req) * pt_s + col];
    if (page < 0 || page >= num_pages) continue;
    const int sk = min(max(seq_k[req], 0), pt_cols * page_size);
    const int tok0 = col * page_size + (b32 << 5);
    const int valid_len = min(32, max(0, sk - tok0));

    const __nv_bfloat16* src_base =
        v + static_cast<long long>(page) * v_sp + static_cast<long long>(b32 << 5) * v_ss + static_cast<long long>(h) * v_sh + d;
    float vals[32];
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float x = j < valid_len ? __bfloat162float(src_base[static_cast<long long>(j) * v_ss]) : 0.f;
      vals[j] = x;
      amax = fmaxf(amax, fabsf(x));
    }
    float inv_s;
    const uint8_t sf = amax_to_ue8m0(amax, inv_s);
    const long long base_sf_idx = ((static_cast<long long>(page) * blk_per_page + b32) * hkv + h) * kD;
    v_sf[base_sf_idx + d] = sf;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int qd = 0; qd < 4; ++qd) {
        const int k0 = 16 * half + 2 * qd;
        const int k1 = k0 + 1;
        const int k2 = k0 + 8;
        const int k3 = k0 + 9;
        s_out[d][half * 4 + qd] = pack_e4m3x4(vals[k0] * inv_s, vals[k1] * inv_s, vals[k2] * inv_s, vals[k3] * inv_s);
      }
    }
    __syncthreads();
    const uint4* s_u4 = reinterpret_cast<const uint4*>(s_out);
    uint4* g_u4 = reinterpret_cast<uint4*>(v_fp8 + base_sf_idx * 32);
    g_u4[d] = s_u4[d];
    g_u4[d + kD] = s_u4[d + kD];
    __syncthreads();
  }
}

// Fast strided batch-wide K channel mean estimator [hkv, 128] FP32 for K-mean smoothing (MXFP8_QK).
// Because softmax is invariant to subtracting any key-independent vector mu_h (with exact LSE correction
// +<Q_i, mu_h> * scale in the epilogue), a single batch-wide mu_h keeps shared radix pages identical across
// requests while removing channel DC outliers in ~3 us with zero atomic adds.
__global__ void compute_k_mean_bf16(const __nv_bfloat16* __restrict__ k,
                                    long long k_sp, long long k_ss, long long k_sh,
                                    const int* __restrict__ page_table, long long pt_s,
                                    const int* __restrict__ cu_q,
                                    const int* __restrict__ seq_k, int n_req,
                                    int pt_cols, int num_pages, int page_size, int hkv,
                                    float* __restrict__ k_mean) {
  __shared__ float s_sum[4][kD];
  __shared__ int s_cnt[4];
  const int h = blockIdx.x;
  const int d = threadIdx.x;   // 0..127
  const int ty = threadIdx.y;  // 0..3
  if (h >= hkv) return;

  int total_tok = 0;
  for (int r = 0; r < n_req; ++r) {
    if (cu_q[r + 1] <= cu_q[r]) continue;
    total_tok += min(max(seq_k[r], 0), pt_cols * page_size);
  }
  const int n_samples = min(total_tok, 512);
  float sum = 0.f;
  int cnt = 0;
  for (int s = ty; s < n_samples; s += 4) {
    int rem = static_cast<int>((static_cast<long long>(s) * total_tok) / n_samples);
    int req = 0, tok = 0;
    for (int r = 0; r < n_req; ++r) {
      if (cu_q[r + 1] <= cu_q[r]) continue;
      const int sk = min(max(seq_k[r], 0), pt_cols * page_size);
      if (rem < sk) {
        req = r;
        tok = rem;
        break;
      }
      rem -= sk;
    }
    const int col = tok / page_size;
    const int slot = tok % page_size;
    const int page = page_table[static_cast<long long>(req) * pt_s + col];
    if (page < 0 || page >= num_pages) continue;
    sum += __bfloat162float(
        k[static_cast<long long>(page) * k_sp + static_cast<long long>(slot) * k_ss + static_cast<long long>(h) * k_sh + d]);
    ++cnt;
  }
  s_sum[ty][d] = sum;
  if (d == 0) s_cnt[ty] = cnt;
  __syncthreads();
  if (ty == 0) {
    const int tot_cnt = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
    const float tot_sum = s_sum[0][d] + s_sum[1][d] + s_sum[2][d] + s_sum[3][d];
    k_mean[static_cast<long long>(h) * kD + d] = tot_cnt > 0 ? (tot_sum / static_cast<float>(tot_cnt)) : 0.f;
  }
}

// Persistent active-page K quantizer (for 2b test candidate only; optional batch-wide K-mean subtraction).
// Output layout:
//   k_fp8 [num_pages, page_size, hkv, 128] uint8
//   k_sf  [num_pages, page_size/64, hkv, 64, 4] uint8 (256 contiguous bytes per 64-key tile -> coalesced cp.async16!)
__global__ void quantize_active_k_mxfp8(const __nv_bfloat16* __restrict__ k,
                                        long long k_sp, long long k_ss, long long k_sh,
                                        const int* __restrict__ page_table, long long pt_s,
                                        const int* __restrict__ cu_q,
                                        const int* __restrict__ seq_k, int n_req,
                                        int pt_cols, int num_pages, int page_size, int hkv,
                                        const float* __restrict__ k_mean,
                                        uint8_t* __restrict__ k_fp8,
                                        uint8_t* __restrict__ k_sf) {
  const int b64_per_page = page_size >> 6;
  const int blk = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31; // 0..31
  const int d = blk * 32 + lane;

  int total_rows = 0;
  for (int r = 0; r < n_req; ++r) {
    if (cu_q[r + 1] <= cu_q[r]) continue;
    const int sk = min(max(seq_k[r], 0), pt_cols * page_size);
    total_rows += sk * hkv;
  }

  for (int row_lin = blockIdx.x; row_lin < total_rows; row_lin += gridDim.x) {
    int rem = row_lin;
    int req = 0, tok = 0, h = 0;
    for (int r = 0; r < n_req; ++r) {
      if (cu_q[r + 1] <= cu_q[r]) continue;
      const int sk = min(max(seq_k[r], 0), pt_cols * page_size);
      const int u_r = sk * hkv;
      if (rem < u_r) {
        req = r;
        h = rem % hkv;
        tok = rem / hkv;
        break;
      }
      rem -= u_r;
    }
    const int col = tok / page_size;
    const int slot = tok % page_size;
    const int page = page_table[static_cast<long long>(req) * pt_s + col];
    if (page < 0 || page >= num_pages) continue;

    float val = __bfloat162float(
        k[static_cast<long long>(page) * k_sp + static_cast<long long>(slot) * k_ss + static_cast<long long>(h) * k_sh + d]);
    if (k_mean != nullptr) val -= k_mean[static_cast<long long>(h) * kD + d];
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float inv_s;
    const uint8_t sf = amax_to_ue8m0(amax, inv_s);
    const uint16_t p = pack_e4m3x2(val * inv_s, 0.f);
    const long long out_row = (static_cast<long long>(page) * page_size + slot) * hkv + h;
    k_fp8[out_row * kD + d] = static_cast<uint8_t>(p & 0xffu);
    if (lane == 0) {
      const int b64 = slot >> 6;
      const int r64 = slot & 63;
      const long long sf_idx = (((static_cast<long long>(page) * b64_per_page + b64) * hkv + h) * 64 + r64) * 4 + blk;
      k_sf[sf_idx] = sf;
    }
  }
}

// Fused direct kv12s -> BF16 K scratch + MXFP8 V (1 launch, page-grouped grid (4, kv_heads, num_dst),
// CTA-uniform hoisted flag/ref loads, zero BF16 V DRAM round-trip).
__global__ void unpack_kv12s_kv_bf16_mxv(const inkling_attn::PackedKVView pv,
                                         const int* __restrict__ ids,
                                         const int* __restrict__ ends,
                                         __nv_bfloat16* __restrict__ k_bf16,
                                         long long k_sp, long long k_ss, long long k_sh,
                                         uint8_t* __restrict__ v_fp8,
                                         uint8_t* __restrict__ v_sf) {
  const int b32 = blockIdx.x;       // 0..3 (page_size == 128)
  const int h = blockIdx.y;
  const int dst_page = blockIdx.z;
  const int end = ends[dst_page];
  const int row0 = b32 << 5;
  if (end <= row0) return;

  const int phys = ids[dst_page];
  const bool page_ok = phys > 0 && phys < pv.num_pages;
  const long long start = page_ok ? static_cast<long long>(phys) * pv.packed_stride : 0;
  const int flag = page_ok ? pv.flags[start / sizeof(int)] : 0;
  const int ref_k = (flag == 1 && pv.kv_mode == 0) ? pv.overflow_ref[start / sizeof(int) + h * 2] : 0;
  const int ref_v = (flag == 1 && pv.kv_mode == 0) ? pv.overflow_ref[start / sizeof(int) + h * 2 + 1] : 0;

  const int tid = threadIdx.x;
  const int dim = (tid & 15) * 8;
  const int r_base = tid >> 4;  // 0..7

  // Pass 1: unpack K directly to BF16 K scratch (coalesced 16-byte stores, zero SMEM).
  __nv_bfloat16* k_dst = k_bf16 + static_cast<long long>(dst_page) * k_sp + static_cast<long long>(h) * k_sh + dim;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = row0 + r_base + i * 8;
    const uint4 vec = inkling_attn::unpack_kv12s_vec8_hoisted(pv, start, flag, ref_k, 0, h, row, dim, row < end);
    *reinterpret_cast<uint4*>(k_dst + static_cast<long long>(row) * k_ss) = vec;
  }

  // Pass 2: unpack V into SMEM -> quantize to UE8M0 + permuted e4m3 -> coalesced uint4 writes.
  __shared__ __align__(16) __nv_bfloat16 sV_bf[32][kD];
  __shared__ __align__(16) uint32_t s_out[kD][8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_base + i * 8;
    const int row = row0 + r;
    const uint4 vec = inkling_attn::unpack_kv12s_vec8_hoisted(pv, start, flag, ref_v, 1, h, row, dim, row < end);
    *reinterpret_cast<uint4*>(&sV_bf[r][dim]) = vec;
  }
  __syncthreads();

  const int d = tid;
  float vals[32];
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float x = __bfloat162float(sV_bf[j][d]);
    vals[j] = x;
    amax = fmaxf(amax, fabsf(x));
  }
  float inv_s;
  const uint8_t sf = amax_to_ue8m0(amax, inv_s);
  const long long base_sf_idx = ((static_cast<long long>(dst_page) * 4 + b32) * pv.kv_heads + h) * kD;
  v_sf[base_sf_idx + d] = sf;

#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int qd = 0; qd < 4; ++qd) {
      const int k0 = 16 * half + 2 * qd;
      s_out[d][half * 4 + qd] = pack_e4m3x4(
          vals[k0] * inv_s, vals[k0 + 1] * inv_s, vals[k0 + 8] * inv_s, vals[k0 + 9] * inv_s);
    }
  }
  __syncthreads();

  const uint4* s_u4 = reinterpret_cast<const uint4*>(s_out);
  uint4* g_u4 = reinterpret_cast<uint4*>(v_fp8 + base_sf_idx * 32);
  g_u4[d] = s_u4[d];
  g_u4[d + kD] = s_u4[d + kD];
}

// Fused direct kv12s -> MXFP8 K (optionally K-mean smoothed) + MXFP8 V (1 launch, page-grouped grid (4, kv_heads, num_dst)).
// Eliminates BOTH BF16 K and BF16 V scratch round-trips and shares page metadata + SMEM buffer across K and V.
__global__ void unpack_kv12s_kv_mxk_mxv(const inkling_attn::PackedKVView pv,
                                        const int* __restrict__ ids,
                                        const int* __restrict__ ends,
                                        const float* __restrict__ k_mean,
                                        uint8_t* __restrict__ k_fp8,
                                        uint8_t* __restrict__ k_sf,
                                        uint8_t* __restrict__ v_fp8,
                                        uint8_t* __restrict__ v_sf) {
  const int b32 = blockIdx.x;
  const int h = blockIdx.y;
  const int dst_page = blockIdx.z;
  const int end = ends[dst_page];
  const int row0 = b32 << 5;
  if (end <= row0) return;

  const int phys = ids[dst_page];
  const bool page_ok = phys > 0 && phys < pv.num_pages;
  const long long start = page_ok ? static_cast<long long>(phys) * pv.packed_stride : 0;
  const int flag = page_ok ? pv.flags[start / sizeof(int)] : 0;
  const int ref_k = (flag == 1 && pv.kv_mode == 0) ? pv.overflow_ref[start / sizeof(int) + h * 2] : 0;
  const int ref_v = (flag == 1 && pv.kv_mode == 0) ? pv.overflow_ref[start / sizeof(int) + h * 2 + 1] : 0;

  constexpr int kSbfStride = kD + 8;  // 136 BF16 = 272 B -> 0 SMEM bank conflicts on uint4 writes & uint2 reads
  __shared__ __align__(16) __nv_bfloat16 s_bf[32][kSbfStride];
  __shared__ __align__(16) uint32_t s_out[kD][9];  // stride 9 uint32s -> eliminates 8-way SMEM bank conflicts

  const int tid = threadIdx.x;
  const int dim = (tid & 15) * 8;
  const int r_base = tid >> 4;
  const int d = tid;

  // Pass 1: unpack K -> SMEM -> MXFP8 K + k_sf (4 warps process 4 rows in parallel, 1 uint32 k_fp8 + 1 uint32 k_sf!)
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_base + i * 8;
    const int row = row0 + r;
    const uint4 vec = inkling_attn::unpack_kv12s_vec8_hoisted(pv, start, flag, ref_k, 0, h, row, dim, row < end);
    *reinterpret_cast<uint4*>(&s_bf[r][dim]) = vec;
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_lane = lane & 7;  // 8 lanes * 4 elems = 32-elem MXFP8 block
  const int d4 = lane * 4;
  float mu0 = 0.f, mu1 = 0.f, mu2 = 0.f, mu3 = 0.f;
  if (k_mean != nullptr) {
    const float4 m4 = __ldg(reinterpret_cast<const float4*>(k_mean + static_cast<long long>(h) * kD + d4));
    mu0 = m4.x; mu1 = m4.y; mu2 = m4.z; mu3 = m4.w;
  }
  const int valid_rows = min(32, end - row0);
  for (int r = warp; r < valid_rows; r += 4) {
    const int slot = row0 + r;
    const uint2 raw = *reinterpret_cast<const uint2*>(&s_bf[r][d4]);
    const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&raw);
    const float v0 = __bfloat162float(bh[0]) - mu0;
    const float v1 = __bfloat162float(bh[1]) - mu1;
    const float v2 = __bfloat162float(bh[2]) - mu2;
    const float v3 = __bfloat162float(bh[3]) - mu3;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    // 8-lane sub-warp max reduction (32 elements per MXFP8 block)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv_s;
    const uint8_t sf = amax_to_ue8m0(amax, inv_s);
    const uint32_t packed4 = pack_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
    const long long out_row = (static_cast<long long>(dst_page) * 128 + slot) * pv.kv_heads + h;
    *reinterpret_cast<uint32_t*>(k_fp8 + out_row * kD + d4) = packed4;
    // Pack all 4 block scale bytes of this row into 1 aligned 32-bit store (4x fewer k_sf transactions)
    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf1 = __shfl_sync(0xffffffffu, sf_u, 8);
    const uint32_t sf2 = __shfl_sync(0xffffffffu, sf_u, 16);
    const uint32_t sf3 = __shfl_sync(0xffffffffu, sf_u, 24);
    if (lane == 0) {
      const int b64 = slot >> 6;
      const int r64 = slot & 63;
      const long long sf_idx = (((static_cast<long long>(dst_page) * 2 + b64) * pv.kv_heads + h) * 64 + r64) * 4;
      *reinterpret_cast<uint32_t*>(k_sf + sf_idx) = sf_u | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
    }
  }
  __syncthreads();

  // Pass 2: unpack V -> SMEM -> MXFP8 V + v_sf (reusing s_bf!)
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_base + i * 8;
    const int row = row0 + r;
    const uint4 vec = inkling_attn::unpack_kv12s_vec8_hoisted(pv, start, flag, ref_v, 1, h, row, dim, row < end);
    *reinterpret_cast<uint4*>(&s_bf[r][dim]) = vec;
  }
  __syncthreads();

  float vals[32];
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float x = __bfloat162float(s_bf[j][d]);
    vals[j] = x;
    amax = fmaxf(amax, fabsf(x));
  }
  float inv_s;
  const uint8_t sf = amax_to_ue8m0(amax, inv_s);
  const long long base_sf_idx = ((static_cast<long long>(dst_page) * 4 + b32) * pv.kv_heads + h) * kD;
  v_sf[base_sf_idx + d] = sf;

#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int qd = 0; qd < 4; ++qd) {
      const int k0 = 16 * half + 2 * qd;
      s_out[d][half * 4 + qd] = pack_e4m3x4(
          vals[k0] * inv_s, vals[k0 + 1] * inv_s, vals[k0 + 8] * inv_s, vals[k0 + 9] * inv_s);
    }
  }
  __syncthreads();

  uint4* g_u4 = reinterpret_cast<uint4*>(v_fp8 + base_sf_idx * 32);
  const int r0_o = tid >> 1;
  const int h0_o = (tid & 1) * 4;
  g_u4[tid] = make_uint4(s_out[r0_o][h0_o], s_out[r0_o][h0_o + 1], s_out[r0_o][h0_o + 2], s_out[r0_o][h0_o + 3]);
  const int r1_o = (tid + kD) >> 1;
  g_u4[tid + kD] = make_uint4(s_out[r1_o][h0_o], s_out[r1_o][h0_o + 1], s_out[r1_o][h0_o + 2], s_out[r1_o][h0_o + 3]);
}

// Fast strided batch-wide K channel mean directly from kv12s (for direct kv12s + MXFP8_QK smoothing).
// Grid: (kv_heads, 1), Block: 128.
__global__ void compute_k_mean_kv12s(const inkling_attn::PackedKVView pv,
                                     const int* __restrict__ ids,
                                     const int* __restrict__ ends,
                                     int num_dst,
                                     float* __restrict__ k_mean) {
  __shared__ int s_warp_act[4];
  __shared__ int s_warp_max[4];
  __shared__ float s_acc[8][kD];
  __shared__ int s_cnt[8];

  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (h >= pv.kv_heads) return;

  int local_act = 0;
  int local_max = 0;
  for (int p = 1 + tid; p < num_dst; p += 128) {
    if (ends[p] > 0) {
      ++local_act;
      local_max = p;
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    local_act += __shfl_xor_sync(0xffffffffu, local_act, off);
    local_max = max(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) {
    s_warp_act[warp] = local_act;
    s_warp_max[warp] = local_max;
  }
  __syncthreads();
  const int active_pages = s_warp_act[0] + s_warp_act[1] + s_warp_act[2] + s_warp_act[3];
  const int max_p = max(max(s_warp_max[0], s_warp_max[1]), max(s_warp_max[2], s_warp_max[3]));
  if (active_pages <= 0) {
    k_mean[static_cast<long long>(h) * kD + tid] = 0.f;
    return;
  }

  const int stride_p = max(1, active_pages / 256);
  const int lane_p = tid >> 4;     // 0..7
  const int dim = (tid & 15) * 8;  // 0, 8, ..., 120
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int cnt = 0;
  for (int p = 1 + lane_p * stride_p; p <= max_p; p += 8 * stride_p) {
    const int end = ends[p];
    if (end <= 0) continue;
    const int phys = ids[p];
    const uint4 v0 = inkling_attn::unpack_kv12s_vec8(pv, phys, /*kind=K=*/0, h, 0, dim, true);
    const __nv_bfloat16* bf0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += __bfloat162float(bf0[i]);
    ++cnt;
    if (end > 64) {
      const uint4 v1 = inkling_attn::unpack_kv12s_vec8(pv, phys, /*kind=K=*/0, h, 64, dim, true);
      const __nv_bfloat16* bf1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += __bfloat162float(bf1[i]);
      ++cnt;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[lane_p][dim + i] = acc[i];
  if (dim == 0) s_cnt[lane_p] = cnt;
  __syncthreads();

  int tot_cnt = 0;
  float tot_sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    tot_cnt += s_cnt[i];
    tot_sum += s_acc[i][tid];
  }
  k_mean[static_cast<long long>(h) * kD + tid] = tot_cnt > 0 ? (tot_sum / static_cast<float>(tot_cnt)) : 0.f;
}

// Deterministic 2-stage split-K K-mean across (hkv, kKMeanSplit=16) = 128 CTAs (15x faster than grid=8).
// ws layout: [kKMeanSplit, hkv, kD + 1] float32 (channel sums in [0..127], sample count as float in [128]).
__global__ void compute_k_mean_bf16_split(const __nv_bfloat16* __restrict__ k,
                                          long long k_sp, long long k_ss, long long k_sh,
                                          const int* __restrict__ page_table, long long pt_s,
                                          const int* __restrict__ cu_q,
                                          const int* __restrict__ seq_k, int n_req,
                                          int pt_cols, int num_pages, int page_size, int hkv,
                                          float* __restrict__ ws) {
  const int h = blockIdx.x;
  const int sp = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  if (h >= hkv) return;

  int total_tok = 0;
  for (int r = 0; r < n_req; ++r) {
    if (cu_q[r + 1] <= cu_q[r]) continue;
    total_tok += min(max(seq_k[r], 0), pt_cols * page_size);
  }
  const int n_samples = min(total_tok, 512);
  float sum = 0.f;
  int cnt = 0;
  for (int s = sp; s < n_samples; s += kKMeanSplit) {
    int rem = static_cast<int>((static_cast<long long>(s) * total_tok) / n_samples);
    int req = 0, tok = 0;
    for (int r = 0; r < n_req; ++r) {
      if (cu_q[r + 1] <= cu_q[r]) continue;
      const int sk = min(max(seq_k[r], 0), pt_cols * page_size);
      if (rem < sk) {
        req = r;
        tok = rem;
        break;
      }
      rem -= sk;
    }
    const int col = tok / page_size;
    const int slot = tok % page_size;
    const int page = page_table[static_cast<long long>(req) * pt_s + col];
    if (page < 0 || page >= num_pages) continue;
    sum += __bfloat162float(
        k[static_cast<long long>(page) * k_sp + static_cast<long long>(slot) * k_ss + static_cast<long long>(h) * k_sh + d]);
    ++cnt;
  }
  float* dst = ws + (static_cast<long long>(sp) * hkv + h) * (kD + 1);
  dst[d] = sum;
  if (d == 0) dst[kD] = static_cast<float>(cnt);
}

__global__ void compute_k_mean_kv12s_split(const inkling_attn::PackedKVView pv,
                                           const int* __restrict__ ids,
                                           const int* __restrict__ ends,
                                           int num_dst,
                                           float* __restrict__ ws) {
  __shared__ int s_warp_act[4];
  __shared__ int s_warp_max[4];
  __shared__ float s_acc[8][kD];
  __shared__ int s_cnt[8];

  const int h = blockIdx.x;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (h >= pv.kv_heads) return;

  int local_act = 0;
  int local_max = 0;
  for (int p = 1 + tid; p < num_dst; p += 128) {
    if (ends[p] > 0) {
      ++local_act;
      local_max = p;
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    local_act += __shfl_xor_sync(0xffffffffu, local_act, off);
    local_max = max(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) {
    s_warp_act[warp] = local_act;
    s_warp_max[warp] = local_max;
  }
  __syncthreads();
  const int active_pages = s_warp_act[0] + s_warp_act[1] + s_warp_act[2] + s_warp_act[3];
  const int max_p = max(max(s_warp_max[0], s_warp_max[1]), max(s_warp_max[2], s_warp_max[3]));
  float* dst = ws + (static_cast<long long>(sp) * pv.kv_heads + h) * (kD + 1);
  if (active_pages <= 0) {
    dst[tid] = 0.f;
    if (tid == 0) dst[kD] = 0.f;
    return;
  }

  const int stride_p = max(1, active_pages / 256);
  const int lane_p = tid >> 4;     // 0..7
  const int dim = (tid & 15) * 8;  // 0, 8, ..., 120
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int cnt = 0;
  const int start_p = 1 + (sp * 8 + lane_p) * stride_p;
  const int step_p = kKMeanSplit * 8 * stride_p;
  for (int p = start_p; p <= max_p; p += step_p) {
    const int end = ends[p];
    if (end <= 0) continue;
    const int phys = ids[p];
    const uint4 v0 = inkling_attn::unpack_kv12s_vec8(pv, phys, /*kind=K=*/0, h, 0, dim, true);
    const __nv_bfloat16* bf0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += __bfloat162float(bf0[i]);
    ++cnt;
    if (end > 64) {
      const uint4 v1 = inkling_attn::unpack_kv12s_vec8(pv, phys, /*kind=K=*/0, h, 64, dim, true);
      const __nv_bfloat16* bf1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += __bfloat162float(bf1[i]);
      ++cnt;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[lane_p][dim + i] = acc[i];
  if (dim == 0) s_cnt[lane_p] = cnt;
  __syncthreads();

  int tot_cnt = 0;
  float tot_sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    tot_cnt += s_cnt[i];
    tot_sum += s_acc[i][tid];
  }
  dst[tid] = tot_sum;
  if (tid == 0) dst[kD] = static_cast<float>(tot_cnt);
}

__global__ void reduce_k_mean_split(const float* __restrict__ ws, int hkv, float* __restrict__ k_mean) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;  // 0..127
  if (h >= hkv) return;
  float tot_sum = 0.f;
  float tot_cnt = 0.f;
#pragma unroll
  for (int sp = 0; sp < kKMeanSplit; ++sp) {
    const float* src = ws + (static_cast<long long>(sp) * hkv + h) * (kD + 1);
    tot_sum += src[d];
    tot_cnt += src[kD];
  }
  k_mean[static_cast<long long>(h) * kD + d] = tot_cnt > 0.f ? (tot_sum / tot_cnt) : 0.f;
}

struct MxParams {
  const __nv_bfloat16* q;
  long long q_st, q_sh;
  const __nv_bfloat16* k_bf16;
  long long k_sp, k_ss, k_sh;
  const uint8_t* k_fp8;
  const uint8_t* k_sf;
  const float* k_mean;  // optional [hkv, 128] FP32 batch-wide K mean (when smoothed MXFP8 QK is active)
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
  const __nv_bfloat16* gate;
  long long g_st;
  const __nv_bfloat16* sink;
  long long s_st;
  __nv_bfloat16* y;
  long long y_st;
  int heads, hkv, group, page_size;
  int total_q, pt_cols, num_pages;
  float scale;
};

template <bool kMXQK, bool kGate, int kW = 8, int kMinBlocks = 1, bool kSingleBuf = false>
__global__ void __launch_bounds__(kW * 32, kMinBlocks) prefill_fwd_mx(const MxParams p) {
  constexpr int kThr = kW * 32;
  constexpr int kBMw = 16 * kW;
  constexpr int kKBytes = kMXQK ? (kBN * kD) : (kBN * kD * 2);
  constexpr int kBufs = kSingleBuf ? 1 : 2;

  __shared__ __align__(128) uint8_t sK_raw[kBufs][kKBytes];
  __shared__ __align__(16) uint8_t sKsf[kBufs][kBN * 4];
  __shared__ __align__(128) uint8_t sV[kBufs][2][kD * 32];
  __shared__ __align__(16) uint8_t sVsf[kBufs][2][kD];
  __shared__ float s_qmu[kW * 16];  // 128-256 B: keeps q_dot_mu out of registers across the main loop!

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
  {
    float q_dot_mu0 = 0.f, q_dot_mu1 = 0.f;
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
      const float* mu_ptr = p.k_mean != nullptr ? (p.k_mean + static_cast<long long>(kvh) * kD) : nullptr;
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
        if (mu_ptr != nullptr) {
          const float4 m_lo = __ldg(reinterpret_cast<const float4*>(mu_ptr + c_lo));
          const float4 m_hi = __ldg(reinterpret_cast<const float4*>(mu_ptr + c_hi));
          q_dot_mu0 += x0[0] * m_lo.x + x0[1] * m_lo.y + x0[2] * m_lo.z + x0[3] * m_lo.w +
                       x0[4] * m_hi.x + x0[5] * m_hi.y + x0[6] * m_hi.z + x0[7] * m_hi.w;
          q_dot_mu1 += x1[0] * m_lo.x + x1[1] * m_lo.y + x1[2] * m_lo.z + x1[3] * m_lo.w +
                       x1[4] * m_hi.x + x1[5] * m_hi.y + x1[6] * m_hi.z + x1[7] * m_hi.w;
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
      if (mu_ptr != nullptr) {
        q_dot_mu0 += __shfl_xor_sync(0xffffffffu, q_dot_mu0, 1);
        q_dot_mu0 += __shfl_xor_sync(0xffffffffu, q_dot_mu0, 2);
        q_dot_mu1 += __shfl_xor_sync(0xffffffffu, q_dot_mu1, 1);
        q_dot_mu1 += __shfl_xor_sync(0xffffffffu, q_dot_mu1, 2);
      }
    }
    if (qd == 0) {
      s_qmu[warp * 16 + g] = q_dot_mu0;
      s_qmu[warp * 16 + g + 8] = q_dot_mu1;
    }
  }

  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY};
  float lrow[2] = {0.f, 0.f};

  const float scale_log2e = p.scale * kLog2e;
  const long long pt_row = static_cast<long long>(b) * p.pt_s;
  const int blk_per_page = p.page_size >> 5;

  auto load_k = [&](int nb, int buf) __attribute__((always_inline)) {
    const int n0 = nb * kBN;
    const int col = n0 / p.page_size;
    const int page = col >= 0 && col < p.pt_cols ? p.page_table[pt_row + col] : -1;
    const bool page_ok = page >= 0 && page < p.num_pages;
    const int slot0 = n0 % p.page_size;
    if constexpr (!kMXQK) {
      __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(sK_raw[buf]);
      const int chunk = tid & 15;
      const auto* src0 = p.k_bf16 + static_cast<long long>(page_ok ? page : 0) * p.k_sp + static_cast<long long>(kvh) * p.k_sh;
      constexpr int kRowsPerStep = kThr / 16;
#pragma unroll
      for (int i = 0; i < kBN / kRowsPerStep; ++i) {
        const int row = (tid >> 4) + i * kRowsPerStep;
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
      constexpr int kRowsPerStep = kThr / 8;
#pragma unroll
      for (int i = 0; i < kBN / kRowsPerStep; ++i) {
        const int row = r_base + i * kRowsPerStep;
        const int j = n0 + row;
        const bool ok = page_ok && j < sk;
        const long long g_row = (page_base + slot0 + row) * p.hkv + kvh;
        uint8_t* target = sK_raw[buf] + row * kD + ((chunk ^ (row & 7)) * 16);
        const uint8_t* src = ok ? p.k_fp8 + g_row * kD + chunk * 16 : p.k_fp8;
        cp_async16(smem_u32(target), src, ok);
      }
      if (tid < 16) {
        const int b64_per_page = p.page_size >> 6;
        const int b64 = slot0 >> 6;
        const long long sf_base = ((static_cast<long long>(page_ok ? page : 0) * b64_per_page + b64) * p.hkv + kvh) * 256;
        const bool ok_sf = page_ok && (n0 < sk);
        cp_async16(smem_u32(sKsf[buf] + tid * 16), ok_sf ? (p.k_sf + sf_base + tid * 16) : p.k_sf, ok_sf);
      }
    }
  };

  auto load_v = [&](int nb, int buf) __attribute__((always_inline)) {
    const int n0 = nb * kBN;
    const int col = n0 / p.page_size;
    const int page = col >= 0 && col < p.pt_cols ? p.page_table[pt_row + col] : -1;
    const bool page_ok = page >= 0 && page < p.num_pages;
    const int b32_0 = (n0 % p.page_size) >> 5;
#pragma unroll
    for (int idx = tid; idx < 512; idx += kThr) {
      const int half = idx >> 8;
      const int d = (idx & 255) >> 1;
      const int ch = idx & 1;
      const long long sf_base = ((static_cast<long long>(page_ok ? page : 0) * blk_per_page + b32_0 + half) * p.hkv + kvh) * kD;
      const bool half_ok = page_ok && (n0 + half * 32 < sk);
      uint8_t* target = sV[buf][half] + d * 32 + ((ch ^ ((d >> 2) & 1)) * 16);
      const uint8_t* src = half_ok ? (p.v_fp8 + (sf_base + d) * 32 + ch * 16) : p.v_fp8;
      cp_async16(smem_u32(target), src, half_ok);
    }
    if (tid < 16) {
      const int sh = tid >> 3;
      const int sc = tid & 7;
      const long long s_base = ((static_cast<long long>(page_ok ? page : 0) * blk_per_page + b32_0 + sh) * p.hkv + kvh) * kD;
      const bool s_ok = page_ok && (n0 + sh * 32 < sk);
      cp_async16(smem_u32(&sVsf[buf][sh][sc * 16]), s_ok ? (p.v_sf + s_base + sc * 16) : p.v_sf, s_ok);
    }
  };

  auto run_qk = [&](int buf, float (&s)[8][4]) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
    if constexpr (!kMXQK) {
      const __nv_bfloat16* sK = reinterpret_cast<const __nv_bfloat16*>(sK_raw[buf]);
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
      ldsm_x4(b0, b1, b2, b3, smem_u32(sK_raw[buf] + k_row_base * kD + ((k_ch_bit ^ (k_row_base & 7)) * 16)));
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
            ldsm_x4(nb0, nb1, nb2, nb3, smem_u32(sK_raw[buf] + nkey * kD + ((nchunk ^ (nkey & 7)) * 16)));
          }
          const uint8_t sfb0 = sKsf[buf][(16 * np + g) * 4 + kk];
          const uint8_t sfb1 = sKsf[buf][(16 * np + 8 + g) * 4 + kk];
          mma_mxfp8(s[2 * np], qa_mx[kk], b0, b1, sfa, sfb0);
          mma_mxfp8(s[2 * np + 1], qa_mx[kk], b2, b3, sfa, sfb1);
          b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }
      }
    }
  };

  auto run_pv = [&](int buf, const float (&s)[8][4]) __attribute__((always_inline)) {
    const int d_row_base = 8 * (lane >> 4) + (lane & 7);
    const int v_ch_bit = (lane >> 3) & 1;
    uint32_t v0, v1, v2, v3, nv0, nv1, nv2, nv3;
    ldsm_x4(v0, v1, v2, v3, smem_u32(sV[buf][0] + d_row_base * 32 + ((v_ch_bit ^ ((d_row_base >> 2) & 1)) * 16)));
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int bnt = 4 * half;
      float m0_p = 0.f, m1_p = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        m0_p = fmaxf(m0_p, fmaxf(s[bnt + k][0], s[bnt + k][1]));
        m1_p = fmaxf(m1_p, fmaxf(s[bnt + k][2], s[bnt + k][3]));
      }
      m0_p = fmaxf(m0_p, __shfl_xor_sync(0xffffffffu, m0_p, 1));
      m0_p = fmaxf(m0_p, __shfl_xor_sync(0xffffffffu, m0_p, 2));
      m1_p = fmaxf(m1_p, __shfl_xor_sync(0xffffffffu, m1_p, 1));
      m1_p = fmaxf(m1_p, __shfl_xor_sync(0xffffffffu, m1_p, 2));
      float inv0, inv1;
      const uint8_t sf0 = amax_to_ue8m0(m0_p, inv0);
      const uint8_t sf1 = amax_to_ue8m0(m1_p, inv1);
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
          ldsm_x4(nv0, nv1, nv2, nv3, smem_u32(sV[buf][next_half] + nd * 32 + ((v_ch_bit ^ ((nd >> 2) & 1)) * 16)));
        }
        const uint8_t sfb0 = sVsf[buf][half][16 * dp + g];
        const uint8_t sfb1 = sVsf[buf][half][16 * dp + 8 + g];
        mma_mxfp8(o[2 * dp], pa, v0, v1, sfa, sfb0);
        mma_mxfp8(o[2 * dp + 1], pa, v2, v3, sfa, sfb1);
        v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
      }
    }
  };

  const int ext = p.rel_extent;
  // Tiles strictly below nb_hot have has_bias == false and need_mask == false for ALL warps in the CTA.
  const int hot_cut = m0 + off - (kBN - 1) - ext;
  const int nb_hot = hot_cut >= 0 ? min(nb_hi, (hot_cut / kBN) + 1) : nb_lo;

  if (nb_hi > nb_lo) {
    const int b0 = kSingleBuf ? 0 : ((nb_hi - 1) & 1);
    load_k(nb_hi - 1, b0);
    cp_commit();
    if constexpr (!kSingleBuf) {
      load_v(nb_hi - 1, b0);
      cp_commit();
    }
  }

  // Phase 1: Causal diagonal + relative-bias window (~17 tiles). ra[4] & bias indices live ONLY here!
  if (nb_hi > nb_hot) {
    uint32_t ra[4];
    {
      const int r0 = wrow0 + g, r1 = r0 + 8;
      const bool v0 = r0 < sq, v1 = r1 < sq;
      const long long t0 = start + (v0 ? r0 : 0), t1 = start + (v1 ? r1 : 0);
      const __nv_bfloat16* rr0 = p.r + t0 * p.r_st + static_cast<long long>(head) * p.r_sh;
      const __nv_bfloat16* rr1 = p.r + t1 * p.r_st + static_cast<long long>(head) * p.r_sh;
      ra[0] = v0 ? ld_u32(rr0 + 2 * qd) : 0u;
      ra[1] = v1 ? ld_u32(rr1 + 2 * qd) : 0u;
      ra[2] = v0 ? ld_u32(rr0 + 2 * qd + 8) : 0u;
      ra[3] = v1 ? ld_u32(rr1 + 2 * qd + 8) : 0u;
    }
    const int bias_off0 = 7 + g - 2 * qd;
    const int bias_off1 = bias_off0 - 1;
    const int bias_src0 = (g << 2) | ((bias_off0 >> 1) & 3);
    const int bias_src1 = (g << 2) | ((bias_off1 >> 1) & 3);
    const bool bias_hi0 = (bias_off0 >= 8);
    const bool bias_hi1 = (bias_off1 >= 8);
    const bool bias_odd0 = (bias_off0 & 1) != 0;
    const bool bias_odd1 = (bias_off1 & 1) != 0;

    for (int nb = nb_hi - 1; nb >= nb_hot; --nb) {
      const int n0 = nb * kBN;
      const int buf = kSingleBuf ? 0 : (nb & 1);
      const int nbuf = kSingleBuf ? 0 : (buf ^ 1);
      if constexpr (kSingleBuf) {
        cp_wait0();
        __syncthreads();
        load_v(nb, 0);
        cp_commit();
      } else {
        cp_wait1();
        __syncthreads();
        if (nb - 1 >= nb_lo) load_k(nb - 1, nbuf);
        cp_commit();
      }

      const bool active = warp_rows && n0 <= pw0 + 15;
      float s[8][4];
      if (active) {
        run_qk(buf, s);

        const int dbase = pw0 - n0 - (kBN - 1);
        const bool has_bias = (dbase < ext);
        if (has_bias) {
          auto compute_rel_ct = [&](int ct, uint32_t& p_h0, uint32_t& p_h1) __attribute__((always_inline)) {
            float t[4] = {0.f, 0.f, 0.f, 0.f};
            const int d = dbase + 8 * ct + g;
            const bool in = d >= 0 && d < ext;
            const int row = in ? d : ext;
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(p.projp + static_cast<long long>(row) * kDRel) + qd);
            mma_bf16(t, ra, w.x, w.y);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(t[0], t[1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(t[2], t[3]);
            p_h0 = *reinterpret_cast<const uint32_t*>(&b0);
            p_h1 = *reinterpret_cast<const uint32_t*>(&b1);
          };
          uint32_t p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
          compute_rel_ct(0, p0_0, p0_1);
          compute_rel_ct(1, p1_0, p1_1);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            compute_rel_ct(k + 2, p2_0, p2_1);
            const int nt = 7 - k;
            {
              const uint32_t w0_l = __shfl_sync(0xffffffffu, p0_0, bias_src0);
              const uint32_t w0_h = __shfl_sync(0xffffffffu, p1_0, bias_src0);
              const uint32_t w1_l = __shfl_sync(0xffffffffu, p0_0, bias_src1);
              const uint32_t w1_h = __shfl_sync(0xffffffffu, p1_0, bias_src1);
              const uint32_t w0 = bias_hi0 ? w0_h : w0_l;
              const uint32_t w1 = bias_hi1 ? w1_h : w1_l;
              const float b_e0 = __uint_as_float(bias_odd0 ? (w0 & 0xffff0000u) : (w0 << 16));
              const float b_e1 = __uint_as_float(bias_odd1 ? (w1 & 0xffff0000u) : (w1 << 16));
              s[nt][0] = fmaf(s[nt][0], scale_log2e, b_e0 * kLog2e);
              s[nt][1] = fmaf(s[nt][1], scale_log2e, b_e1 * kLog2e);
            }
            {
              const uint32_t w0_l = __shfl_sync(0xffffffffu, p1_1, bias_src0);
              const uint32_t w0_h = __shfl_sync(0xffffffffu, p2_1, bias_src0);
              const uint32_t w1_l = __shfl_sync(0xffffffffu, p1_1, bias_src1);
              const uint32_t w1_h = __shfl_sync(0xffffffffu, p2_1, bias_src1);
              const uint32_t w0 = bias_hi0 ? w0_h : w0_l;
              const uint32_t w1 = bias_hi1 ? w1_h : w1_l;
              const float b_e0 = __uint_as_float(bias_odd0 ? (w0 & 0xffff0000u) : (w0 << 16));
              const float b_e1 = __uint_as_float(bias_odd1 ? (w1 & 0xffff0000u) : (w1 << 16));
              s[nt][2] = fmaf(s[nt][2], scale_log2e, b_e0 * kLog2e);
              s[nt][3] = fmaf(s[nt][3], scale_log2e, b_e1 * kLog2e);
            }
            p0_0 = p1_0; p0_1 = p1_1;
            p1_0 = p2_0; p1_1 = p2_1;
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

      if constexpr (kSingleBuf) {
        cp_wait0();
        __syncthreads();
        if (nb - 1 >= nb_lo) load_k(nb - 1, 0);
        cp_commit();
      } else {
        cp_wait1();
        __syncthreads();
        if (nb - 1 >= nb_lo) load_v(nb - 1, nbuf);
        cp_commit();
      }

      if (active) run_pv(buf, s);
    }
  }

  // Phase 2: Peeled hot loop (98.5%+ of global prefill tiles: zero bias, zero causal mask, zero ra/projp).
  for (int nb = nb_hot - 1; nb >= nb_lo; --nb) {
    const int buf = kSingleBuf ? 0 : (nb & 1);
    const int nbuf = kSingleBuf ? 0 : (buf ^ 1);
    if constexpr (kSingleBuf) {
      cp_wait0();
      __syncthreads();
      load_v(nb, 0);
      cp_commit();
    } else {
      cp_wait1();
      __syncthreads();
      if (nb - 1 >= nb_lo) load_k(nb - 1, nbuf);
      cp_commit();
    }

    float s[8][4];
    if (warp_rows) {
      run_qk(buf, s);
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

    if constexpr (kSingleBuf) {
      cp_wait0();
      __syncthreads();
      if (nb - 1 >= nb_lo) load_k(nb - 1, 0);
      cp_commit();
    } else {
      cp_wait1();
      __syncthreads();
      if (nb - 1 >= nb_lo) load_v(nb - 1, nbuf);
      cp_commit();
    }

    if (warp_rows) run_pv(buf, s);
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
      const float lse_shift = kMXQK ? (s_qmu[warp * 16 + g + 8 * h] * p.scale) : 0.f;
      const float lse_v = ok ? mrow[h] * kLn2 + logf(l) + lse_shift : -INFINITY;
      const long long t = start + row;
      if constexpr (kGate) {
        const float sink_v = __bfloat162float(p.sink[t * p.s_st + head]);
        const float s_scale = inv * sigmoid_exact(lse_v - sink_v);
        const __nv_bfloat16* grow = p.gate + t * p.g_st + static_cast<long long>(head) * kD;
        __nv_bfloat16* yrow = p.y + t * p.y_st + static_cast<long long>(head) * kD;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          const int c = 8 * dn + 2 * qd;
          const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(grow + c);
          const float g0 = __bfloat162float(g2.x);
          const float g1 = __bfloat162float(g2.y);
          const float y0 = o[dn][2 * h] * s_scale * sigmoid_exact(g0);
          const float y1 = o[dn][2 * h + 1] * s_scale * sigmoid_exact(g1);
          *reinterpret_cast<__nv_bfloat162*>(yrow + c) = __floats2bfloat162_rn(y0, y1);
        }
      } else {
        float* orow = p.out + t * p.o_st + static_cast<long long>(head) * p.o_sh;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          *reinterpret_cast<float2*>(orow + 8 * dn + 2 * qd) = make_float2(o[dn][2 * h] * inv, o[dn][2 * h + 1] * inv);
        }
      }
      if (qd == 0) p.lse[static_cast<long long>(head) * p.lse_sh + t] = lse_v;
    }
  }
}

}  // namespace inkling_attn_mx

// inkling_kv12s: native SM120 CUDA split-KV decode/verify attention kernel for lossless 12-bit packed KV pages.
//
// Bit-exact against SGLang's stock Triton decode_partials (o_partial, m_partial, l_partial, and combine_gate_sink):
//   - Same m16n8k16.row.col.f32.bf16.bf16.f32 hardware MMA in identical K-slice order for QK^T and PV.
//   - Same FMA contractions: s = fmaf(qk, scale, bias), l = fmaf(l, alpha, ls), ex2.approx.ftz.f32.
//   - Same 32-wide binary butterfly reduction order (bfly 16 -> 8 -> 4 -> 2 -> 1) for tl.sum(p, 1).
//   - Exact lossless 12-bit decode (exponent window [116, 130], code 15 zero/escape stream, overflow & staging arenas).
//
// SM120 performance architecture:
//   - Zero-redundancy DW=2 split-QK warp layout (2 warps for QRows=16, 4 warps for QRows=24/32):
//       * Within each M-group (wm), wd=0 computes QK^T & softmax for key tiles ni={0,2} while wd=1 computes
//         ni={1,3} — cutting QK Tensor Core MMAs and MUFU ex2 ops in HALF with a single 2-warp bar.sync for
//         row-max exchange and piggybacking BF16 P + partial-l exchange onto the existing sV __syncthreads().
//       * Pairings (p00+p20)+(p10+p30) and (p01+p21)+(p11+p31) preserve Triton's exact butterfly sum order!
//   - Peeled last-tile (ti == t_end) cross-page lookahead: ti < t_end stays branch-free inside the tile loop,
//     while ti == t_end overlaps next-page flags/refs/off/K[0] loads with PV MMA (next_pg hoisted 4 tiles early).
//   - Double-buffered swizzled sK + sV with interleaved V[ti] and K[ti+1] global loads.
//   - Branch-skipped code-15 zeroing + direct global __ldg escape scatter (zero unused 512 B escape-table loads).
//   - Compile-time NO_BIAS specialization keeping the hot packed loop branch-free while pipelining bias-window pages.
//   - Programmatic Dependent Launch (PDL) wait + launch_dependents for CUDA-graph overlap.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace kv12s_sm120 {

constexpr int kDim = 128;
constexpr int kPage = 128;
constexpr int kBN = 32;
constexpr float kLog2E = 1.44269504088896340326f;

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(b0), "=r"(b1)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(b0), "=r"(b1)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))));
}

__device__ __forceinline__ uint2 ldg64(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t ldg32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ uint4 ldg128(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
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

struct Params {
  const __nv_bfloat16* Q;
  const uint8_t* sm;
  const uint8_t* ex;
  const int* esc;
  const int* off;
  const int* refs;
  const int* flags;
  const uint16_t* staging;
  const uint16_t* overflow;
  const int* page_table;
  const int* seq_lens;
  const int* cu_q;
  const __nv_bfloat16* bias;  // rel_bias [tokens, heads_q, extent] or R [tokens, heads_q, >=16]
  const __nv_bfloat16* proj;  // nullptr (table bias) or [16, extent] (in-kernel bias)
  float* o_partial;
  float* m_partial;
  float* l_partial;
  float scale;
  int tokens;
  long long sq0, sq1;
  long long stride;
  int npages;
  long long sp;
  int pt_width;
  int nstage, noverflow;
  long long sb0, sb1;
  int heads_k, qlen, group, extent;
  int ragged;
  int window_left;
};

__device__ __forceinline__ uint32_t ldg8_u32(const uint8_t* p) {
  return static_cast<uint32_t>(__ldg(p));
}

__device__ __forceinline__ uint32_t decode2_e4m3_ue8m0(uint16_t fp8x2, float scale) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(fp8x2));
  const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
  const float2 f = __half22float2(hh);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * scale, f.y * scale);
  return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ uint4 decode8_mxfp8(uint2 fp8_8, uint32_t ue8m0_sf) {
  const float scale = (ue8m0_sf == 0u) ? 0.f : __uint_as_float(ue8m0_sf << 23);
  return make_uint4(
      decode2_e4m3_ue8m0(static_cast<uint16_t>(fp8_8.x & 0xFFFFu), scale),
      decode2_e4m3_ue8m0(static_cast<uint16_t>(fp8_8.x >> 16), scale),
      decode2_e4m3_ue8m0(static_cast<uint16_t>(fp8_8.y & 0xFFFFu), scale),
      decode2_e4m3_ue8m0(static_cast<uint16_t>(fp8_8.y >> 16), scale));
}

__device__ __forceinline__ uint4 decode8_u4_asym(uint32_t nibs, uint32_t sm_bf16) {
  const __nv_bfloat162 sm = *reinterpret_cast<const __nv_bfloat162*>(&sm_bf16);
  const float s = __bfloat162float(sm.x);
  const float m = __bfloat162float(sm.y);
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(fmaf(static_cast<float>(nibs & 15u), s, m),
                                                  fmaf(static_cast<float>((nibs >> 4) & 15u), s, m));
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(fmaf(static_cast<float>((nibs >> 8) & 15u), s, m),
                                                  fmaf(static_cast<float>((nibs >> 12) & 15u), s, m));
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(static_cast<float>((nibs >> 16) & 15u), s, m),
                                                  fmaf(static_cast<float>((nibs >> 20) & 15u), s, m));
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(fmaf(static_cast<float>((nibs >> 24) & 15u), s, m),
                                                  fmaf(static_cast<float>((nibs >> 28) & 15u), s, m));
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&b0),
      *reinterpret_cast<const uint32_t*>(&b1),
      *reinterpret_cast<const uint32_t*>(&b2),
      *reinterpret_cast<const uint32_t*>(&b3));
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

__device__ __forceinline__ uint4 decode8_zero15(uint2 sm, uint32_t ex) {
  constexpr uint32_t kBase2 = (116u << 23) | (116u << 7);
  uint4 o;
  o.x = (__byte_perm(sm.x, 0, 0x1100) & 0x807F807Fu) | ((((ex & 0xFu) << 7) | ((ex & 0xF0u) << 19)) + kBase2);
  o.y = (__byte_perm(sm.x, 0, 0x3322) & 0x807F807Fu) | (((((ex >> 8) & 0xFu) << 7) | (((ex >> 8) & 0xF0u) << 19)) + kBase2);
  o.z = (__byte_perm(sm.y, 0, 0x1100) & 0x807F807Fu) | (((((ex >> 16) & 0xFu) << 7) | (((ex >> 16) & 0xF0u) << 19)) + kBase2);
  o.w = (__byte_perm(sm.y, 0, 0x3322) & 0x807F807Fu) | (((((ex >> 24) & 0xFu) << 7) | (((ex >> 24) & 0xF0u) << 19)) + kBase2);
  const uint32_t t = ex & (ex >> 2);
  const uint32_t m15 = t & (t >> 1) & 0x11111111u;
  if (__builtin_expect(m15 != 0u, 0)) {
    const uint32_t c0 = ((m15 & 0x01u) * 0x00007F80u) | (((m15 >> 4) & 0x01u) * 0x7F800000u);
    const uint32_t c1 = (((m15 >> 8) & 0x01u) * 0x00007F80u) | (((m15 >> 12) & 0x01u) * 0x7F800000u);
    const uint32_t c2 = (((m15 >> 16) & 0x01u) * 0x00007F80u) | (((m15 >> 20) & 0x01u) * 0x7F800000u);
    const uint32_t c3 = (((m15 >> 24) & 0x01u) * 0x00007F80u) | (((m15 >> 28) & 0x01u) * 0x7F800000u);
    o.x &= ~c0;
    o.y &= ~c1;
    o.z &= ~c2;
    o.w &= ~c3;
  }
  return o;
}

template <int kThreads>
__device__ __forceinline__ void patch_escapes_global(uint4* sBuf, const int* __restrict__ esc_ptr,
                                                     int b0, int b1, int r_base, int row_limit, int tid) {
  if (b0 >= 0 && b1 > b0 && b1 <= 64) {
    for (int j = b0 + tid; j < b1; j += kThreads) {
      const uint32_t entry = static_cast<uint32_t>(__ldg(esc_ptr + j));
      const int r_loc = static_cast<int>((entry >> 23) & 127u) - r_base;
      const int d_loc = static_cast<int>((entry >> 16) & 127u);
      if (r_loc >= 0 && r_loc < row_limit) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(&sBuf[r_loc * 16 + ((d_loc >> 3) ^ (r_loc & 7))]);
        dst[d_loc & 7] = static_cast<uint16_t>(entry & 0xFFFFu);
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ float eval_table_bias(const Params& p, int tok, int qh, int dist) {
  return __bfloat162float(__ldg(p.bias + (size_t)tok * p.sb0 + (size_t)qh * p.sb1 + dist));
}

template <int KCount>
__device__ __forceinline__ void apply_inkernel_bias_mma(
    const Params& p, float sa[KCount][4], int key_start, int seqlen, int length,
    int row_base, int wd, int g, int t,
    bool v0, bool v1, int tok0, int qh0, int qpos0, int tok1, int qh1, int qpos1) {
  uint32_t ra0 = 0u, ra1 = 0u, ra2 = 0u, ra3 = 0u;
  if (v0) {
    const uint16_t* rp0 = reinterpret_cast<const uint16_t*>(p.bias + (size_t)tok0 * p.sb0 + (size_t)qh0 * p.sb1);
    ra0 = static_cast<uint32_t>(__ldg(rp0 + 2 * t)) | (static_cast<uint32_t>(__ldg(rp0 + 2 * t + 1)) << 16);
    ra2 = static_cast<uint32_t>(__ldg(rp0 + 8 + 2 * t)) | (static_cast<uint32_t>(__ldg(rp0 + 9 + 2 * t)) << 16);
  }
  if (v1) {
    const uint16_t* rp1 = reinterpret_cast<const uint16_t*>(p.bias + (size_t)tok1 * p.sb0 + (size_t)qh1 * p.sb1);
    ra1 = static_cast<uint32_t>(__ldg(rp1 + 2 * t)) | (static_cast<uint32_t>(__ldg(rp1 + 2 * t + 1)) << 16);
    ra3 = static_cast<uint32_t>(__ldg(rp1 + 8 + 2 * t)) | (static_cast<uint32_t>(__ldg(rp1 + 9 + 2 * t)) << 16);
  }
  float b_acc[KCount][4];
#pragma unroll
  for (int k = 0; k < KCount; ++k) b_acc[k][0] = b_acc[k][1] = b_acc[k][2] = b_acc[k][3] = 0.f;

  const int qi_base = row_base / p.group;
  const int dbase = (seqlen - length + qi_base) - (key_start + kBN - 1);
  if (dbase < p.extent) {
    const int d_span = (seqlen - 1 - key_start) - dbase + 1;
    const int n_chunks = (d_span + 7) >> 3;
    const uint16_t* proj16 = reinterpret_cast<const uint16_t*>(p.proj);
    for (int ch = 0; ch < n_chunks; ++ch) {
      const int c_base = dbase + ch * 8;
      const int col_d = c_base + g;
      uint32_t b0 = 0u, b1 = 0u;
      if (col_d >= 0 && col_d < p.extent) {
        const uint16_t p0 = __ldg(proj16 + (size_t)(2 * t) * p.extent + col_d);
        const uint16_t p1 = __ldg(proj16 + (size_t)(2 * t + 1) * p.extent + col_d);
        const uint16_t p2 = __ldg(proj16 + (size_t)(8 + 2 * t) * p.extent + col_d);
        const uint16_t p3 = __ldg(proj16 + (size_t)(9 + 2 * t) * p.extent + col_d);
        b0 = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        b1 = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
      }
      float d_out[4] = {0.f, 0.f, 0.f, 0.f};
      mma_bf16(d_out, ra0, ra1, ra2, ra3, b0, b1);
      const float r0e = __bfloat162float(__float2bfloat16_rn(d_out[0]));
      const float r0o = __bfloat162float(__float2bfloat16_rn(d_out[1]));
      const float r1e = __bfloat162float(__float2bfloat16_rn(d_out[2]));
      const float r1o = __bfloat162float(__float2bfloat16_rn(d_out[3]));
#pragma unroll
      for (int k = 0; k < KCount; ++k) {
        const int ni = (KCount == 2) ? (wd + k * 2) : k;
        const int pos_a = key_start + ni * 8 + 2 * t;
        const int o0a = (qpos0 - pos_a) - c_base;
        const int o0b = o0a - 1;
        const int o1a = (qpos1 - pos_a) - c_base;
        const int o1b = o1a - 1;
        const float v0ae = __shfl_sync(0xffffffffu, r0e, g * 4 + ((o0a >> 1) & 3));
        const float v0ao = __shfl_sync(0xffffffffu, r0o, g * 4 + ((o0a >> 1) & 3));
        if (o0a >= 0 && o0a < 8) b_acc[k][0] = (o0a & 1) ? v0ao : v0ae;
        const float v0be = __shfl_sync(0xffffffffu, r0e, g * 4 + ((o0b >> 1) & 3));
        const float v0bo = __shfl_sync(0xffffffffu, r0o, g * 4 + ((o0b >> 1) & 3));
        if (o0b >= 0 && o0b < 8) b_acc[k][1] = (o0b & 1) ? v0bo : v0be;
        const float v1ae = __shfl_sync(0xffffffffu, r1e, g * 4 + ((o1a >> 1) & 3));
        const float v1ao = __shfl_sync(0xffffffffu, r1o, g * 4 + ((o1a >> 1) & 3));
        if (o1a >= 0 && o1a < 8) b_acc[k][2] = (o1a & 1) ? v1ao : v1ae;
        const float v1be = __shfl_sync(0xffffffffu, r1e, g * 4 + ((o1b >> 1) & 3));
        const float v1bo = __shfl_sync(0xffffffffu, r1o, g * 4 + ((o1b >> 1) & 3));
        if (o1b >= 0 && o1b < 8) b_acc[k][3] = (o1b & 1) ? v1bo : v1be;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < KCount; ++k) {
    const int ni = (KCount == 2) ? (wd + k * 2) : k;
    const int pos_a = key_start + ni * 8 + 2 * t, pos_b = pos_a + 1;
    const int d0a = qpos0 - pos_a, d0b = qpos0 - pos_b;
    const int d1a = qpos1 - pos_a, d1b = qpos1 - pos_b;
    const bool k0a = v0 && (pos_a < seqlen) && (d0a >= 0) && (p.window_left < 0 || d0a <= p.window_left);
    const bool k0b = v0 && (pos_b < seqlen) && (d0b >= 0) && (p.window_left < 0 || d0b <= p.window_left);
    const bool k1a = v1 && (pos_a < seqlen) && (d1a >= 0) && (p.window_left < 0 || d1a <= p.window_left);
    const bool k1b = v1 && (pos_b < seqlen) && (d1b >= 0) && (p.window_left < 0 || d1b <= p.window_left);
    sa[k][0] = k0a ? __fadd_rn(__fmul_rn(sa[k][0], p.scale), b_acc[k][0]) : -INFINITY;
    sa[k][1] = k0b ? __fadd_rn(__fmul_rn(sa[k][1], p.scale), b_acc[k][1]) : -INFINITY;
    sa[k][2] = k1a ? __fadd_rn(__fmul_rn(sa[k][2], p.scale), b_acc[k][2]) : -INFINITY;
    sa[k][3] = k1b ? __fadd_rn(__fmul_rn(sa[k][3], p.scale), b_acc[k][3]) : -INFINITY;
  }
}

// SM120 warp layout (0 spills, ~21-25 KiB SMEM):
//   - QRows = 16 (q=1 decode):  64 threads (MW=1, DW=2, kD8=8, kVecs=8), 21.5 KiB SMEM -> 4 CTAs/SM
//   - QRows = 24 (q=8 verify): 128 threads (MW=2, DW=2, kD8=8, kVecs=4), 23.6 KiB SMEM -> 3-4 CTAs/SM
//   - QRows = 32 (q>8 verify): 128 threads (MW=2, DW=2, kD8=8, kVecs=4), 25.6 KiB SMEM -> 3-4 CTAs/SM
template <int QRows, bool INKERNEL_BIAS, bool PDL, int KV_MODE = 0>
__global__ void __launch_bounds__((QRows <= 16) ? 64 : 128, (QRows <= 16) ? 4 : 3) k_kv12s_decode(const Params p) {
  constexpr int MW = (QRows <= 16) ? 1 : 2;
  constexpr int DW = 2;
  constexpr int kThreads = MW * DW * 32;  // 64 (QRows<=16) or 128 (QRows>16)
  constexpr int kTileRows = MW * 16;
  constexpr int kD8 = 16 / DW;            // 8
  constexpr int kVecs = (32 * 16) / kThreads;  // 8 (64t) or 4 (128t)
  constexpr int kRowStride = kThreads / 16;    // 4 (64t) or 8 (128t)

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = (MW == 1) ? 0 : (warp >> 1);
  const int wd = warp & 1;

  const int b = blockIdx.x / p.heads_k;
  const int hk = blockIdx.x % p.heads_k;
  const int split = blockIdx.y;
  const int splits = gridDim.y;
  const int row_base = blockIdx.z * kTileRows;

  if constexpr (PDL) {
    pdl_wait();
  }

  const int seqlen = min(max(p.seq_lens[b], 0), p.pt_width * kPage);
  int start_q = b * p.qlen;
  int length = p.qlen;
  if (p.ragged) {
    start_q = min(max(p.cu_q[b], 0), p.tokens);
    const int end_q = min(max(p.cu_q[b + 1], start_q), p.tokens);
    length = min(end_q - start_q, p.qlen);
  }
  const int first_key = (p.window_left >= 0) ? max(seqlen - length - p.window_left, 0) : 0;
  const int first_tile = first_key / kBN;
  const int end_tile = (seqlen + kBN - 1) / kBN;
  const int total_tiles = max(end_tile - first_tile, 0);
  const int per_split = (total_tiles + splits - 1) / splits;
  const int tile_lo = first_tile + split * per_split;
  const int tile_hi = min(tile_lo + per_split, end_tile);
  const int active_rows = length * p.group;
  const int r0 = row_base + wm * 16 + g, r1 = r0 + 8;

  if (tile_lo >= tile_hi) {
    const int head_total = p.heads_k * p.group;
    const int d_base = wd * (kD8 * 8);
    if (r0 < active_rows) {
      const int tok0 = start_q + r0 / p.group, qh0 = hk * p.group + r0 % p.group;
      const size_t st0 = ((size_t)split * p.tokens + tok0) * head_total + qh0;
      if (wd == 0 && t == 0) {
        p.m_partial[st0] = -INFINITY;
        p.l_partial[st0] = 0.f;
      }
      // Both CUDA and Triton combine_gate_sink skip o_partial when m_partial == -INFINITY;
      // KV_MODE=3 (SWA MXFP8) avoids wasted zero-stores on empty splits.
      if constexpr (KV_MODE != 3) {
        float* o0 = p.o_partial + st0 * kDim + d_base;
        for (int d = t * 4; d < kD8 * 8; d += 16) *reinterpret_cast<float4*>(o0 + d) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if (r1 < active_rows) {
      const int tok1 = start_q + r1 / p.group, qh1 = hk * p.group + r1 % p.group;
      const size_t st1 = ((size_t)split * p.tokens + tok1) * head_total + qh1;
      if (wd == 0 && t == 0) {
        p.m_partial[st1] = -INFINITY;
        p.l_partial[st1] = 0.f;
      }
      if constexpr (KV_MODE != 3) {
        float* o1 = p.o_partial + st1 * kDim + d_base;
        for (int d = t * 4; d < kD8 * 8; d += 16) *reinterpret_cast<float4*>(o1 + d) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (PDL) {
      pdl_launch_dependents();
    }
    return;
  }

  __shared__ __align__(16) uint4 sQ[QRows * 16];  // 4/6/8 KiB
  __shared__ __align__(16) uint4 sK[512];         // 8 KiB swizzled BF16 K tile
  __shared__ __align__(16) uint4 sV[512];         // 8 KiB swizzled BF16 V tile
  __shared__ __align__(16) uint4 sP[MW][2][32];   // 1/2 KiB zero-conflict P exchange across DW=2
  __shared__ __align__(16) float4 sL[MW][32];     // 0.5/1 KiB partial-l exchange (wd=1 -> wd=0)
  __shared__ __align__(8) float2 sRm[MW][2][8];   // 128/256 B row-max exchange across DW=2
  __shared__ int sOffK[5], sOffV[5];              // 40 B hoisted escape offsets (no 512 B sEsc needed!)

  const int col_lo = tile_lo / 4;
  const int col_hi = (tile_hi - 1) / 4;
  // Issue first page_table lookup BEFORE sQ loads so page_table latency overlaps with sQ global loads!
  int cur_page = (col_lo < p.pt_width) ? __ldg(p.page_table + (size_t)b * p.sp + col_lo) : 0;

  for (int idx = tid; idx < QRows * 16; idx += kThreads) {
    const int qr_loc = idx >> 4, qc = idx & 15;
    const int qr = row_base + qr_loc;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (qr < active_rows) {
      const int tok = start_q + qr / p.group, qh = hk * p.group + qr % p.group;
      v = *reinterpret_cast<const uint4*>(p.Q + (size_t)tok * p.sq0 + (size_t)qh * p.sq1 + qc * 8);
    }
    sQ[qr_loc * 16 + (qc ^ (qr_loc & 7))] = v;
  }
  // No __syncthreads() needed here: sQ is not read until after sK's __syncthreads() before QK MMA.

  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;
  float acc[kD8][4];
#pragma unroll
  for (int di = 0; di < kD8; ++di) acc[di][0] = acc[di][1] = acc[di][2] = acc[di][3] = 0.f;

  const int dg = tid & 15, doff = dg * 8, rg = tid >> 4;
  const int g32 = doff >> 5;  // 0..3 MXFP8 / INT4 32-element block index
  const int q_r = min(wm * 16 + (lane & 15), QRows - 1);
  const int q_h = (lane >> 4) & 1;
  const int bias_cutoff = seqlen - length - p.extent;
  const uint32_t row_sm_stride = static_cast<uint32_t>(p.heads_k) * kDim;
  const uint32_t row_ex_stride = (KV_MODE == 0) ? (row_sm_stride / 2u) : (static_cast<uint32_t>(p.heads_k) * 4u);
  const uint32_t v_sm_off = static_cast<uint32_t>(kPage) * row_sm_stride;
  const uint32_t v_ex_off = static_cast<uint32_t>(kPage) * row_ex_stride;
  const uint32_t row_v4_stride = static_cast<uint32_t>(p.heads_k) * 64u;
  const uint32_t row_vsm_stride = static_cast<uint32_t>(p.heads_k) * 16u;
  const int lane_k = hk * 2;
  const int lane_v = lane_k + 1;

  // Cross-page lookahead state: next_page is loaded 4 tiles ahead (at page start), so at ti == t_end
  // cur_st is already in registers -> flags/refs/off/K[0] fire immediately with zero page_table stall!
  int cur_flg = 0, cur_ref_k = 0, cur_ref_v = 0, cur_off_val = 0;
  bool cur_page_ok = false;
  long long cur_st = 0;
  uint2 sk[kVecs];
  uint32_t xk[kVecs];

  auto prefetch_page_body = [&](int c, int pg, int first_ti) __attribute__((always_inline)) {
    cur_page = pg;
    cur_page_ok = (pg > 0 && pg < p.npages);
    cur_st = cur_page_ok ? static_cast<long long>(pg) * p.stride : 0;
    cur_flg = 0;
    cur_ref_k = 0;
    cur_ref_v = 0;
    if (cur_page_ok) {
      if constexpr (KV_MODE == 3) {
        cur_flg = 1;
      } else {
        cur_flg = __ldg(p.flags + cur_st / 4);
      }
      if constexpr (KV_MODE == 0) {
        cur_ref_k = __ldg(p.refs + cur_st / 4 + lane_k);
        cur_ref_v = __ldg(p.refs + cur_st / 4 + lane_v);
      }
      const uint8_t* sm_b = p.sm + cur_st + (size_t)hk * kDim + doff;
      const uint8_t* ex_b = (KV_MODE == 0)
                                ? (p.ex + cur_st + ((size_t)hk * kDim + doff) / 2)
                                : (p.ex + cur_st + (size_t)hk * 4 + g32);
      if (KV_MODE == 3 || (c + 1) * kPage <= seqlen) {
#pragma unroll
        for (int u = 0; u < kVecs; ++u) {
          const int r = first_ti * kBN + rg + u * kRowStride;
          sk[u] = ldg64(sm_b + (size_t)r * row_sm_stride);
          if constexpr (KV_MODE == 0) {
            xk[u] = ldg32(ex_b + (size_t)r * row_ex_stride);
          } else {
            xk[u] = ldg8_u32(ex_b + (size_t)r * row_ex_stride);
          }
        }
      }
      if constexpr (KV_MODE == 0) {
        if (tid < 5) {
          cur_off_val = __ldg(p.off + cur_st / 4 + lane_k * 5 + tid);
        } else if (tid < 10) {
          cur_off_val = __ldg(p.off + cur_st / 4 + lane_v * 5 + (tid - 5));
        }
      }
    } else if constexpr (KV_MODE == 3) {
#pragma unroll
      for (int u = 0; u < kVecs; ++u) {
        sk[u] = make_uint2(0u, 0u);
        xk[u] = 0u;
      }
    }
  };

  prefetch_page_body(col_lo, cur_page, tile_lo & 3);

  for (int col = col_lo; col <= col_hi; ++col) {
    const int next_pg = (col < col_hi && (col + 1) < p.pt_width)
                            ? __ldg(p.page_table + (size_t)b * p.sp + (col + 1))
                            : 0;
    const bool page_ok = cur_page_ok;
    const long long st = cur_st;
    const int flg = cur_flg, ref_k = cur_ref_k, ref_v = cur_ref_v;
    const uint8_t* sm_base = p.sm + st + (size_t)hk * kDim + doff;
    const uint8_t* ex_base = (KV_MODE == 0)
                                 ? (p.ex + st + ((size_t)hk * kDim + doff) / 2)
                                 : (p.ex + st + (size_t)hk * 4 + g32);
    const uint8_t* v4_base = (KV_MODE == 2) ? (p.sm + st + v_sm_off + (size_t)hk * 64 + (doff >> 1)) : nullptr;
    const uint8_t* vsm_base = (KV_MODE == 2) ? (p.ex + st + v_ex_off + (size_t)hk * 16 + g32 * 4) : nullptr;
    const int* esc_k_ptr = (KV_MODE == 0) ? (p.esc + st / 4 + lane_k * 64) : nullptr;
    const int* esc_v_ptr = (KV_MODE == 0) ? (p.esc + st / 4 + lane_v * 64) : nullptr;

    const int t_start = (col == col_lo) ? (tile_lo & 3) : 0;
    const int t_end = (col == col_hi) ? ((tile_hi - 1) & 3) : 3;
    const int page_end_pos = (col + 1) * kPage;

    if constexpr (KV_MODE == 0) {
      if (page_ok) {
        if (tid < 5) {
          sOffK[tid] = cur_off_val;
        } else if (tid < 10) {
          sOffV[tid - 5] = cur_off_val;
        }
      }
    }

    const bool is_packed_k = page_ok && (flg == 1) && (KV_MODE != 0 || ref_k == 0);
    const bool is_packed_v = page_ok && (flg == 1) && (KV_MODE != 0 || ref_v == 0);
    const bool is_packed_full = is_packed_k && is_packed_v && (KV_MODE == 3 || page_end_pos <= seqlen);
    const bool no_bias = (p.window_left < 0) && (page_end_pos - 1 <= bias_cutoff) && (page_end_pos <= seqlen - length);

    auto run_packed_tiles = [&](auto no_bias_tag) __attribute__((always_inline)) {
      constexpr bool kNoBias = decltype(no_bias_tag)::value;
      // Hoist per-row query indices & bias row pointers outside the 4-tile loop (eliminates 4x div + 16x 64-bit IMAD).
      bool v0 = false, v1 = false;
      int tok0 = 0, qh0 = 0, qpos0 = 0, tok1 = 0, qh1 = 0, qpos1 = 0;
      const __nv_bfloat16* bias0 = nullptr;
      const __nv_bfloat16* bias1 = nullptr;
      if constexpr (!kNoBias) {
        v0 = r0 < active_rows;
        v1 = r1 < active_rows;
        const int qi0 = r0 / p.group, gh0 = r0 % p.group;
        const int qi1 = r1 / p.group, gh1 = r1 % p.group;
        tok0 = start_q + qi0;
        qh0 = hk * p.group + gh0;
        qpos0 = seqlen - length + qi0;
        tok1 = start_q + qi1;
        qh1 = hk * p.group + gh1;
        qpos1 = seqlen - length + qi1;
        if constexpr (!INKERNEL_BIAS) {
          bias0 = p.bias + (size_t)tok0 * p.sb0 + (size_t)qh0 * p.sb1;
          bias1 = p.bias + (size_t)tok1 * p.sb0 + (size_t)qh1 * p.sb1;
        }
      }
      auto run_tile = [&](int ti, auto is_last_tag) __attribute__((always_inline)) {
        constexpr bool kIsLast = decltype(is_last_tag)::value;
        const int r_base = ti * kBN;
#pragma unroll
        for (int u = 0; u < kVecs; ++u) {
          const int rl = rg + u * kRowStride;
          if constexpr (KV_MODE == 0) {
            sK[rl * 16 + (dg ^ (rl & 7))] = decode8_zero15(sk[u], xk[u]);
          } else {
            sK[rl * 16 + (dg ^ (rl & 7))] = decode8_mxfp8(sk[u], xk[u]);
          }
        }
        // sk/xk are now dead -> batch V[ti] loads in a tight branch-free loop to overlap with QK + Softmax!
        uint2 sv[kVecs];
        uint32_t xv[kVecs];
        if constexpr (KV_MODE == 3) {
          if (__builtin_expect(page_ok, 1)) {
#pragma unroll
            for (int u = 0; u < kVecs; ++u) {
              const int r = r_base + rg + u * kRowStride;
              sv[u] = ldg64(sm_base + v_sm_off + (size_t)r * row_sm_stride);
              xv[u] = ldg8_u32(ex_base + v_ex_off + (size_t)r * row_ex_stride);
            }
          } else {
#pragma unroll
            for (int u = 0; u < kVecs; ++u) {
              sv[u] = make_uint2(0u, 0u);
              xv[u] = 0u;
            }
          }
        } else {
#pragma unroll
          for (int u = 0; u < kVecs; ++u) {
            const int r = r_base + rg + u * kRowStride;
            if constexpr (KV_MODE == 0) {
              sv[u] = ldg64(sm_base + v_sm_off + (size_t)r * row_sm_stride);
              xv[u] = ldg32(ex_base + v_ex_off + (size_t)r * row_ex_stride);
            } else if constexpr (KV_MODE == 1) {
              sv[u] = ldg64(sm_base + v_sm_off + (size_t)r * row_sm_stride);
              xv[u] = ldg8_u32(ex_base + v_ex_off + (size_t)r * row_ex_stride);
            } else {
              sv[u].x = ldg32(v4_base + (size_t)r * row_v4_stride);
              sv[u].y = 0u;
              xv[u] = ldg32(vsm_base + (size_t)r * row_vsm_stride);
            }
          }
        }
        __syncthreads();
        if constexpr (KV_MODE == 0) {
          patch_escapes_global<kThreads>(sK, esc_k_ptr, sOffK[ti], sOffK[ti + 1], r_base, kBN, tid);
        }

        // Zero-redundancy DW=2 split-QK: wd=0 handles ni={0,2}, wd=1 handles ni={1,3} (2x fewer QK MMAs & ex2!).
        float sa[2][4];
        sa[0][0] = sa[0][1] = sa[0][2] = sa[0][3] = 0.f;
        sa[1][0] = sa[1][1] = sa[1][2] = sa[1][3] = 0.f;
        const int kr0 = wd * 8 + (lane & 7);
        const int kr1 = (wd + 2) * 8 + (lane & 7);
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, &sQ[q_r * 16 + ((kd * 2 + q_h) ^ (q_r & 7))]);
          const int kc = kd * 2 + ((lane >> 3) & 1);
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, &sK[kr0 * 16 + (kc ^ (kr0 & 7))]);
          mma_bf16(sa[0], a0, a1, a2, a3, b0, b1);
          ldmatrix_x2(b0, b1, &sK[kr1 * 16 + (kc ^ (kr1 & 7))]);
          mma_bf16(sa[1], a0, a1, a2, a3, b0, b1);
        }

        float rm0 = -INFINITY, rm1 = -INFINITY;
        if constexpr (kNoBias) {
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            sa[k][0] = __fmul_rn(sa[k][0], p.scale);
            sa[k][1] = __fmul_rn(sa[k][1], p.scale);
            sa[k][2] = __fmul_rn(sa[k][2], p.scale);
            sa[k][3] = __fmul_rn(sa[k][3], p.scale);
            rm0 = fmaxf(rm0, fmaxf(sa[k][0], sa[k][1]));
            rm1 = fmaxf(rm1, fmaxf(sa[k][2], sa[k][3]));
          }
        } else {
          const int key_start = col * kPage + r_base;
          if constexpr (INKERNEL_BIAS) {
            apply_inkernel_bias_mma<2>(p, sa, key_start, seqlen, length, row_base, wd, g, t,
                                       v0, v1, tok0, qh0, qpos0, tok1, qh1, qpos1);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              rm0 = fmaxf(rm0, fmaxf(sa[k][0], sa[k][1]));
              rm1 = fmaxf(rm1, fmaxf(sa[k][2], sa[k][3]));
            }
          } else {
            const bool need_bias = ((seqlen - length) - (key_start + kBN - 1)) < p.extent;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const int ni = wd + k * 2;
              const int key_start_ni = key_start + ni * 8;
              const int pos_a = key_start_ni + 2 * t, pos_b = pos_a + 1;
              const int d0a = qpos0 - pos_a, d0b = qpos0 - pos_b;
              const int d1a = qpos1 - pos_a, d1b = qpos1 - pos_b;
              const bool k0a = v0 && (pos_a < seqlen) && (d0a >= 0) && (p.window_left < 0 || d0a <= p.window_left);
              const bool k0b = v0 && (pos_b < seqlen) && (d0b >= 0) && (p.window_left < 0 || d0b <= p.window_left);
              const bool k1a = v1 && (pos_a < seqlen) && (d1a >= 0) && (p.window_left < 0 || d1a <= p.window_left);
              const bool k1b = v1 && (pos_b < seqlen) && (d1b >= 0) && (p.window_left < 0 || d1b <= p.window_left);
              float b0a = 0.f, b0b = 0.f, b1a = 0.f, b1b = 0.f;
              if (need_bias) {
                if (k0a && d0a < p.extent) b0a = __bfloat162float(__ldg(bias0 + d0a));
                if (k0b && d0b < p.extent) b0b = __bfloat162float(__ldg(bias0 + d0b));
                if (k1a && d1a < p.extent) b1a = __bfloat162float(__ldg(bias1 + d1a));
                if (k1b && d1b < p.extent) b1b = __bfloat162float(__ldg(bias1 + d1b));
              }
              sa[k][0] = k0a ? fmaf(sa[k][0], p.scale, b0a) : -INFINITY;
              sa[k][1] = k0b ? fmaf(sa[k][1], p.scale, b0b) : -INFINITY;
              sa[k][2] = k1a ? fmaf(sa[k][2], p.scale, b1a) : -INFINITY;
              sa[k][3] = k1b ? fmaf(sa[k][3], p.scale, b1b) : -INFINITY;
              rm0 = fmaxf(rm0, fmaxf(sa[k][0], sa[k][1]));
              rm1 = fmaxf(rm1, fmaxf(sa[k][2], sa[k][3]));
            }
          }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        if (t == 0) {
          sRm[wm][wd][g] = make_float2(rm0, rm1);
        }
        if constexpr (MW == 1) {
          asm volatile("bar.sync 1, 64;" ::: "memory");
        } else {
          if (wm == 0) {
            asm volatile("bar.sync 1, 64;" ::: "memory");
          } else {
            asm volatile("bar.sync 2, 64;" ::: "memory");
          }
        }
        const float2 peer_rm = sRm[wm][wd ^ 1][g];
        rm0 = fmaxf(rm0, peer_rm.x);
        rm1 = fmaxf(rm1, peer_rm.y);

        const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
        const float mr0 = kNoBias ? mn0 : ((mn0 == -INFINITY) ? 0.f : mn0);
        const float mr1 = kNoBias ? mn1 : ((mn1 == -INFINITY) ? 0.f : mn1);
        const float al0 = (m0 == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(m0 - mr0, kLog2E));
        const float al1 = (m1 == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(m1 - mr1, kLog2E));
#pragma unroll
        for (int di = 0; di < kD8; ++di) {
          acc[di][0] *= al0;
          acc[di][1] *= al0;
          acc[di][2] *= al1;
          acc[di][3] *= al1;
        }

        // Only 8 ex2 ops per warp (ni={0,2} on wd=0, ni={1,3} on wd=1).
        const float pa0 = (kNoBias || sa[0][0] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[0][0] - mr0, kLog2E)) : 0.f;
        const float pa1 = (kNoBias || sa[0][1] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[0][1] - mr0, kLog2E)) : 0.f;
        const float pb0 = (kNoBias || sa[1][0] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[1][0] - mr0, kLog2E)) : 0.f;
        const float pb1 = (kNoBias || sa[1][1] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[1][1] - mr0, kLog2E)) : 0.f;
        const float pa2 = (kNoBias || sa[0][2] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[0][2] - mr1, kLog2E)) : 0.f;
        const float pa3 = (kNoBias || sa[0][3] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[0][3] - mr1, kLog2E)) : 0.f;
        const float pb2 = (kNoBias || sa[1][2] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[1][2] - mr1, kLog2E)) : 0.f;
        const float pb3 = (kNoBias || sa[1][3] != -INFINITY) ? ex2_approx_ftz(__fmul_rn(sa[1][3] - mr1, kLog2E)) : 0.f;

        // Pairings match Triton's exact reduction tree:
        //   - table bias (#mma):    ^16 -> ^8 -> ^4 -> ^2 -> ^1  ((p00+p20)+(p10+p30) then + odd)
        //   - in-kernel (#blocked): ^1 -> ^16 -> ^8 -> ^4 -> ^2  (((p00+p01)+(p20+p21)) + ((p10+p11)+(p30+p31)))
        const float ev0_p = INKERNEL_BIAS ? ((pa0 + pa1) + (pb0 + pb1)) : (pa0 + pb0);
        const float od0_p = INKERNEL_BIAS ? 0.f : (pa1 + pb1);
        const float ev1_p = INKERNEL_BIAS ? ((pa2 + pa3) + (pb2 + pb3)) : (pa2 + pb2);
        const float od1_p = INKERNEL_BIAS ? 0.f : (pa3 + pb3);
        __nv_bfloat162 ha0 = __floats2bfloat162_rn(pa0, pa1);
        __nv_bfloat162 ha1 = __floats2bfloat162_rn(pa2, pa3);
        __nv_bfloat162 hb0 = __floats2bfloat162_rn(pb0, pb1);
        __nv_bfloat162 hb1 = __floats2bfloat162_rn(pb2, pb3);
        const uint4 my_p = make_uint4(
            *reinterpret_cast<uint32_t*>(&ha0), *reinterpret_cast<uint32_t*>(&ha1),
            *reinterpret_cast<uint32_t*>(&hb0), *reinterpret_cast<uint32_t*>(&hb1));
        sP[wm][wd][lane] = my_p;
        if (wd == 1) {
          sL[wm][lane] = make_float4(ev0_p, od0_p, ev1_p, od1_p);
        }
        m0 = mn0;
        m1 = mn1;

#pragma unroll
        for (int u = 0; u < kVecs; ++u) {
          const int rl = rg + u * kRowStride;
          if constexpr (KV_MODE == 0) {
            sV[rl * 16 + (dg ^ (rl & 7))] = decode8_zero15(sv[u], xv[u]);
          } else if constexpr (KV_MODE == 1 || KV_MODE == 3) {
            sV[rl * 16 + (dg ^ (rl & 7))] = decode8_mxfp8(sv[u], xv[u]);
          } else {
            sV[rl * 16 + (dg ^ (rl & 7))] = decode8_u4_asym(sv[u].x, xv[u]);
          }
        }
        // sv/xv are now dead -> overlap K[ti+1] (or next page on peeled last tile) with PV MMA!
        if constexpr (!kIsLast) {
          const int nr_base = (ti + 1) * kBN;
          if constexpr (KV_MODE == 3) {
            if (__builtin_expect(page_ok, 1)) {
#pragma unroll
              for (int u = 0; u < kVecs; ++u) {
                const int nr = nr_base + rg + u * kRowStride;
                sk[u] = ldg64(sm_base + (size_t)nr * row_sm_stride);
                xk[u] = ldg8_u32(ex_base + (size_t)nr * row_ex_stride);
              }
            } else {
#pragma unroll
              for (int u = 0; u < kVecs; ++u) {
                sk[u] = make_uint2(0u, 0u);
                xk[u] = 0u;
              }
            }
          } else {
#pragma unroll
            for (int u = 0; u < kVecs; ++u) {
              const int nr = nr_base + rg + u * kRowStride;
              sk[u] = ldg64(sm_base + (size_t)nr * row_sm_stride);
              if constexpr (KV_MODE == 0) {
                xk[u] = ldg32(ex_base + (size_t)nr * row_ex_stride);
              } else {
                xk[u] = ldg8_u32(ex_base + (size_t)nr * row_ex_stride);
              }
            }
          }
        } else {
          if (col < col_hi) {
            prefetch_page_body(col + 1, next_pg, 0);
          }
        }
        // Read sOffV before sV's __syncthreads() so col+1 cannot overwrite sOffV while any warp still reads it.
        const int vb0 = (KV_MODE == 0) ? sOffV[ti] : 0;
        const int vb1 = (KV_MODE == 0) ? sOffV[ti + 1] : 0;
        __syncthreads();
        if constexpr (KV_MODE == 0) {
          patch_escapes_global<kThreads>(sV, esc_v_ptr, vb0, vb1, r_base, kBN, tid);
        }

        if (wd == 0) {
          const float4 lb = sL[wm][lane];
          if constexpr (INKERNEL_BIAS) {
            float s0 = ev0_p + lb.x;
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            l0 = fmaf(l0, al0, s0);
            float s1 = ev1_p + lb.z;
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            l1 = fmaf(l1, al1, s1);
          } else {
            float ev0 = ev0_p + lb.x, od0 = od0_p + lb.y;
            ev0 += __shfl_xor_sync(0xffffffffu, ev0, 2);
            od0 += __shfl_xor_sync(0xffffffffu, od0, 2);
            ev0 += __shfl_xor_sync(0xffffffffu, ev0, 1);
            od0 += __shfl_xor_sync(0xffffffffu, od0, 1);
            l0 = fmaf(l0, al0, ev0 + od0);
            float ev1 = ev1_p + lb.z, od1 = od1_p + lb.w;
            ev1 += __shfl_xor_sync(0xffffffffu, ev1, 2);
            od1 += __shfl_xor_sync(0xffffffffu, od1, 2);
            ev1 += __shfl_xor_sync(0xffffffffu, ev1, 1);
            od1 += __shfl_xor_sync(0xffffffffu, od1, 1);
            l1 = fmaf(l1, al1, ev1 + od1);
          }
        }
        const uint4 peer_p = sP[wm][wd ^ 1][lane];
        uint32_t pr[2][4];
        if (wd == 0) {
          pr[0][0] = my_p.x;   pr[0][1] = my_p.y;   pr[0][2] = peer_p.x; pr[0][3] = peer_p.y;
          pr[1][0] = my_p.z;   pr[1][1] = my_p.w;   pr[1][2] = peer_p.z; pr[1][3] = peer_p.w;
        } else {
          pr[0][0] = peer_p.x; pr[0][1] = peer_p.y; pr[0][2] = my_p.x;   pr[0][3] = my_p.y;
          pr[1][0] = peer_p.z; pr[1][1] = peer_p.w; pr[1][2] = my_p.z;   pr[1][3] = my_p.w;
        }

#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
          const int vr = ki * 16 + (lane & 15);
#pragma unroll
          for (int di = 0; di < kD8; ++di) {
            uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, &sV[vr * 16 + ((wd * kD8 + di) ^ (vr & 7))]);
            mma_bf16(acc[di], pr[ki][0], pr[ki][1], pr[ki][2], pr[ki][3], b0, b1);
          }
        }
      };
      for (int ti = t_start; ti < t_end; ++ti) {
        run_tile(ti, std::false_type{});
      }
      run_tile(t_end, std::true_type{});
    };

    if constexpr (KV_MODE == 3) {
      // SWA MXFP8: always packed (zero staging/overflow), always inside bias/window -> discard no_bias & cold path.
      run_packed_tiles(std::false_type{});
    } else {
      if (__builtin_expect(is_packed_full, 1)) {
        if (__builtin_expect(no_bias, 1)) {
          run_packed_tiles(std::true_type{});
        } else {
          run_packed_tiles(std::false_type{});
        }
      } else {
        // Cold path: staged, overflow, invalid, or partial tail page (<1% of pages).
        for (int ti = t_start; ti <= t_end; ++ti) {
          const int r_base = ti * kBN;
          const int key_start = col * kPage + r_base;
          const int valid_rows = seqlen - key_start;
          const int row_limit = min(kBN, max(valid_rows, 0));

#pragma unroll
          for (int u = 0; u < kVecs; ++u) {
            const int rl = rg + u * kRowStride;
            const int r = r_base + rl;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (rl < valid_rows && page_ok && flg > 0) {
              if (flg >= 2) {
                const int slot = flg >> 8, cnt = (flg & 255) - 1;
                if (slot < p.nstage && r < cnt && cnt <= kPage)
                  kv = ldg128(p.staging + (size_t)slot * 2 * kPage * p.heads_k * kDim +
                              ((0 * kPage + r) * p.heads_k + hk) * kDim + doff);
              } else if (KV_MODE == 0 && ref_k) {
                if (ref_k > 0 && ref_k <= p.noverflow)
                  kv = ldg128(p.overflow + (size_t)(ref_k - 1) * kPage * kDim + r * kDim + doff);
              } else {
                if constexpr (KV_MODE == 0) {
                  kv = decode8_zero15(ldg64(sm_base + (size_t)r * row_sm_stride),
                                      ldg32(ex_base + (size_t)r * row_ex_stride));
                } else {
                  kv = decode8_mxfp8(ldg64(sm_base + (size_t)r * row_sm_stride),
                                     ldg8_u32(ex_base + (size_t)r * row_ex_stride));
                }
              }
            }
            sK[rl * 16 + (dg ^ (rl & 7))] = kv;
          }
        __syncthreads();
        const int vb0 = (KV_MODE == 0 && is_packed_v) ? sOffV[ti] : 0;
        const int vb1 = (KV_MODE == 0 && is_packed_v) ? sOffV[ti + 1] : 0;
        if constexpr (KV_MODE == 0) {
          if (is_packed_k) {
            patch_escapes_global<kThreads>(sK, esc_k_ptr, sOffK[ti], sOffK[ti + 1], r_base, row_limit, tid);
          }
        }

        float sa[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) sa[ni][0] = sa[ni][1] = sa[ni][2] = sa[ni][3] = 0.f;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, &sQ[q_r * 16 + ((kd * 2 + q_h) ^ (q_r & 7))]);
          const int kc = kd * 2 + ((lane >> 3) & 1);
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int kr = ni * 8 + (lane & 7);
            uint32_t b0, b1;
            ldmatrix_x2(b0, b1, &sK[kr * 16 + (kc ^ (kr & 7))]);
            mma_bf16(sa[ni], a0, a1, a2, a3, b0, b1);
          }
        }

        const bool v0 = r0 < active_rows, v1 = r1 < active_rows;
        const int qi0 = r0 / p.group, gh0 = r0 % p.group;
        const int qi1 = r1 / p.group, gh1 = r1 % p.group;
        const int tok0 = start_q + qi0, qh0 = hk * p.group + gh0, qpos0 = seqlen - length + qi0;
        const int tok1 = start_q + qi1, qh1 = hk * p.group + gh1, qpos1 = seqlen - length + qi1;
        float rm0 = -INFINITY, rm1 = -INFINITY;
        if constexpr (INKERNEL_BIAS) {
          apply_inkernel_bias_mma<4>(p, sa, key_start, seqlen, length, row_base, 0, g, t,
                                     v0, v1, tok0, qh0, qpos0, tok1, qh1, qpos1);
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            rm0 = fmaxf(rm0, fmaxf(sa[ni][0], sa[ni][1]));
            rm1 = fmaxf(rm1, fmaxf(sa[ni][2], sa[ni][3]));
          }
        } else {
          const bool need_bias = ((seqlen - length) - (key_start + kBN - 1)) < p.extent;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int pos_a = key_start + ni * 8 + 2 * t, pos_b = pos_a + 1;
            const int d0a = qpos0 - pos_a, d0b = qpos0 - pos_b;
            const int d1a = qpos1 - pos_a, d1b = qpos1 - pos_b;
            const bool k0a = v0 && (pos_a < seqlen) && (d0a >= 0) && (p.window_left < 0 || d0a <= p.window_left);
            const bool k0b = v0 && (pos_b < seqlen) && (d0b >= 0) && (p.window_left < 0 || d0b <= p.window_left);
            const bool k1a = v1 && (pos_a < seqlen) && (d1a >= 0) && (p.window_left < 0 || d1a <= p.window_left);
            const bool k1b = v1 && (pos_b < seqlen) && (d1b >= 0) && (p.window_left < 0 || d1b <= p.window_left);
            float b0a = 0.f, b0b = 0.f, b1a = 0.f, b1b = 0.f;
            if (need_bias) {
              if (k0a && d0a < p.extent) b0a = eval_table_bias(p, tok0, qh0, d0a);
              if (k0b && d0b < p.extent) b0b = eval_table_bias(p, tok0, qh0, d0b);
              if (k1a && d1a < p.extent) b1a = eval_table_bias(p, tok1, qh1, d1a);
              if (k1b && d1b < p.extent) b1b = eval_table_bias(p, tok1, qh1, d1b);
            }
            sa[ni][0] = k0a ? fmaf(sa[ni][0], p.scale, b0a) : -INFINITY;
            sa[ni][1] = k0b ? fmaf(sa[ni][1], p.scale, b0b) : -INFINITY;
            sa[ni][2] = k1a ? fmaf(sa[ni][2], p.scale, b1a) : -INFINITY;
            sa[ni][3] = k1b ? fmaf(sa[ni][3], p.scale, b1b) : -INFINITY;
            rm0 = fmaxf(rm0, fmaxf(sa[ni][0], sa[ni][1]));
            rm1 = fmaxf(rm1, fmaxf(sa[ni][2], sa[ni][3]));
          }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
        const float mr0 = (mn0 == -INFINITY) ? 0.f : mn0;
        const float mr1 = (mn1 == -INFINITY) ? 0.f : mn1;
        const float al0 = (m0 == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(m0 - mr0, kLog2E));
        const float al1 = (m1 == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(m1 - mr1, kLog2E));
#pragma unroll
        for (int di = 0; di < kD8; ++di) {
          acc[di][0] *= al0;
          acc[di][1] *= al0;
          acc[di][2] *= al1;
          acc[di][3] *= al1;
        }

        uint32_t pr[2][4];
        {
          const float p00 = (sa[0][0] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[0][0] - mr0, kLog2E));
          const float p01 = (sa[0][1] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[0][1] - mr0, kLog2E));
          const float p10 = (sa[1][0] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[1][0] - mr0, kLog2E));
          const float p11 = (sa[1][1] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[1][1] - mr0, kLog2E));
          const float p20 = (sa[2][0] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[2][0] - mr0, kLog2E));
          const float p21 = (sa[2][1] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[2][1] - mr0, kLog2E));
          const float p30 = (sa[3][0] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[3][0] - mr0, kLog2E));
          const float p31 = (sa[3][1] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[3][1] - mr0, kLog2E));
          if constexpr (INKERNEL_BIAS) {
            float s0 = ((p00 + p01) + (p20 + p21)) + ((p10 + p11) + (p30 + p31));
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            l0 = fmaf(l0, al0, s0);
          } else {
            float ev0 = (p00 + p20) + (p10 + p30);
            float od0 = (p01 + p21) + (p11 + p31);
            ev0 += __shfl_xor_sync(0xffffffffu, ev0, 2);
            od0 += __shfl_xor_sync(0xffffffffu, od0, 2);
            ev0 += __shfl_xor_sync(0xffffffffu, ev0, 1);
            od0 += __shfl_xor_sync(0xffffffffu, od0, 1);
            l0 = fmaf(l0, al0, ev0 + od0);
          }
          __nv_bfloat162 h0 = __floats2bfloat162_rn(p00, p01);
          __nv_bfloat162 h2 = __floats2bfloat162_rn(p10, p11);
          __nv_bfloat162 g0 = __floats2bfloat162_rn(p20, p21);
          __nv_bfloat162 g2 = __floats2bfloat162_rn(p30, p31);
          pr[0][0] = *reinterpret_cast<uint32_t*>(&h0);
          pr[0][2] = *reinterpret_cast<uint32_t*>(&h2);
          pr[1][0] = *reinterpret_cast<uint32_t*>(&g0);
          pr[1][2] = *reinterpret_cast<uint32_t*>(&g2);
        }
        {
          const float p02 = (sa[0][2] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[0][2] - mr1, kLog2E));
          const float p03 = (sa[0][3] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[0][3] - mr1, kLog2E));
          const float p12 = (sa[1][2] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[1][2] - mr1, kLog2E));
          const float p13 = (sa[1][3] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[1][3] - mr1, kLog2E));
          const float p22 = (sa[2][2] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[2][2] - mr1, kLog2E));
          const float p23 = (sa[2][3] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[2][3] - mr1, kLog2E));
          const float p32 = (sa[3][2] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[3][2] - mr1, kLog2E));
          const float p33 = (sa[3][3] == -INFINITY) ? 0.f : ex2_approx_ftz(__fmul_rn(sa[3][3] - mr1, kLog2E));
          if constexpr (INKERNEL_BIAS) {
            float s1 = ((p02 + p03) + (p22 + p23)) + ((p12 + p13) + (p32 + p33));
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            l1 = fmaf(l1, al1, s1);
          } else {
            float ev1 = (p02 + p22) + (p12 + p32);
            float od1 = (p03 + p23) + (p13 + p33);
            ev1 += __shfl_xor_sync(0xffffffffu, ev1, 2);
            od1 += __shfl_xor_sync(0xffffffffu, od1, 2);
            ev1 += __shfl_xor_sync(0xffffffffu, ev1, 1);
            od1 += __shfl_xor_sync(0xffffffffu, od1, 1);
            l1 = fmaf(l1, al1, ev1 + od1);
          }
          __nv_bfloat162 h1 = __floats2bfloat162_rn(p02, p03);
          __nv_bfloat162 h3 = __floats2bfloat162_rn(p12, p13);
          __nv_bfloat162 g1 = __floats2bfloat162_rn(p22, p23);
          __nv_bfloat162 g3 = __floats2bfloat162_rn(p32, p33);
          pr[0][1] = *reinterpret_cast<uint32_t*>(&h1);
          pr[0][3] = *reinterpret_cast<uint32_t*>(&h3);
          pr[1][1] = *reinterpret_cast<uint32_t*>(&g1);
          pr[1][3] = *reinterpret_cast<uint32_t*>(&g3);
        }
        m0 = mn0;
        m1 = mn1;

#pragma unroll
        for (int u = 0; u < kVecs; ++u) {
          const int rl = rg + u * kRowStride;
          const int r = r_base + rl;
          uint4 vv = make_uint4(0, 0, 0, 0);
          if (rl < valid_rows && page_ok && flg > 0) {
            if (flg >= 2) {
              const int slot = flg >> 8, cnt = (flg & 255) - 1;
              if (slot < p.nstage && r < cnt && cnt <= kPage)
                vv = ldg128(p.staging + (size_t)slot * 2 * kPage * p.heads_k * kDim +
                            ((1 * kPage + r) * p.heads_k + hk) * kDim + doff);
            } else if (KV_MODE == 0 && ref_v) {
              if (ref_v > 0 && ref_v <= p.noverflow)
                vv = ldg128(p.overflow + (size_t)(ref_v - 1) * kPage * kDim + r * kDim + doff);
            } else {
              if constexpr (KV_MODE == 0) {
                vv = decode8_zero15(ldg64(sm_base + v_sm_off + (size_t)r * row_sm_stride),
                                    ldg32(ex_base + v_ex_off + (size_t)r * row_ex_stride));
              } else if constexpr (KV_MODE == 1 || KV_MODE == 3) {
                vv = decode8_mxfp8(ldg64(sm_base + v_sm_off + (size_t)r * row_sm_stride),
                                   ldg8_u32(ex_base + v_ex_off + (size_t)r * row_ex_stride));
              } else {
                vv = decode8_u4_asym(ldg32(v4_base + (size_t)r * row_v4_stride),
                                     ldg32(vsm_base + (size_t)r * row_vsm_stride));
              }
            }
          }
          sV[rl * 16 + (dg ^ (rl & 7))] = vv;
        }
        __syncthreads();
        if constexpr (KV_MODE == 0) {
          if (is_packed_v) {
            patch_escapes_global<kThreads>(sV, esc_v_ptr, vb0, vb1, r_base, row_limit, tid);
          }
        }

#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
          const int vr = ki * 16 + (lane & 15);
#pragma unroll
          for (int di = 0; di < kD8; ++di) {
            uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, &sV[vr * 16 + ((wd * kD8 + di) ^ (vr & 7))]);
            mma_bf16(acc[di], pr[ki][0], pr[ki][1], pr[ki][2], pr[ki][3], b0, b1);
          }
        }
      }
      if (col < col_hi) {
        prefetch_page_body(col + 1, next_pg, 0);
      }
      }
    }
  }

  // Fire PDL right before epilogue partial stores so combine_gate_sink overlaps only the tail wave,
  // avoiding SM occupancy starvation during the long KV scan loop.
  if constexpr (PDL) {
    pdl_launch_dependents();
  }
  const int head_total = p.heads_k * p.group;
  const int d_base = wd * (kD8 * 8);
  if (r0 < active_rows) {
    const int tok0 = start_q + r0 / p.group, qh0 = hk * p.group + r0 % p.group;
    const size_t st0 = ((size_t)split * p.tokens + tok0) * head_total + qh0;
    if (wd == 0 && t == 0) {
      p.m_partial[st0] = m0;
      p.l_partial[st0] = l0;
    }
    float* o0 = p.o_partial + st0 * kDim + d_base;
#pragma unroll
    for (int di = 0; di < kD8; ++di) {
      o0[di * 8 + 2 * t] = acc[di][0];
      o0[di * 8 + 2 * t + 1] = acc[di][1];
    }
  }
  if (r1 < active_rows) {
    const int tok1 = start_q + r1 / p.group, qh1 = hk * p.group + r1 % p.group;
    const size_t st1 = ((size_t)split * p.tokens + tok1) * head_total + qh1;
    if (wd == 0 && t == 0) {
      p.m_partial[st1] = m1;
      p.l_partial[st1] = l1;
    }
    float* o1 = p.o_partial + st1 * kDim + d_base;
#pragma unroll
    for (int di = 0; di < kD8; ++di) {
      o1[di * 8 + 2 * t] = acc[di][2];
      o1[di * 8 + 2 * t + 1] = acc[di][3];
    }
  }
}

template <int QRows, bool INKERNEL_BIAS, bool PDL, int KV_MODE>
void launch_one(const Params& p, dim3 grid, dim3 block, cudaStream_t stream) {
  if constexpr (PDL) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_kv12s_decode<QRows, INKERNEL_BIAS, true, KV_MODE>, p));
  } else {
    k_kv12s_decode<QRows, INKERNEL_BIAS, false, KV_MODE><<<grid, block, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void partials_cuda(
    torch::Tensor q,
    torch::Tensor sm,
    torch::Tensor ex,
    torch::Tensor esc,
    torch::Tensor off,
    torch::Tensor refs,
    torch::Tensor flags,
    torch::Tensor staging,
    torch::Tensor overflow,
    torch::Tensor page_table,
    torch::Tensor seqused_k,
    torch::Tensor cu_q,
    torch::Tensor bias,
    c10::optional<torch::Tensor> proj,
    torch::Tensor o_partial,
    torch::Tensor m_partial,
    torch::Tensor l_partial,
    double scale,
    int64_t stride,
    int64_t npages,
    int64_t heads_k,
    int64_t qlen,
    int64_t group,
    int64_t extent,
    int64_t splits,
    bool ragged,
    bool pdl,
    int64_t kv_mode) {
  c10::cuda::CUDAGuard guard(q.device());
  const int batch = static_cast<int>(seqused_k.numel());
  const int rows = static_cast<int>(qlen * group);
  const int q_rows = (rows <= 16) ? 16 : (rows <= 24 ? 24 : 32);
  const int mw = (q_rows <= 16) ? 1 : 2;
  const int tile_rows = mw * 16;
  const int q_tiles = (rows + tile_rows - 1) / tile_rows;
  const bool inkernel = proj.has_value();

  Params p{};
  p.Q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.sm = sm.data_ptr<uint8_t>();
  p.ex = ex.data_ptr<uint8_t>();
  p.esc = esc.data_ptr<int>();
  p.off = off.data_ptr<int>();
  p.refs = refs.data_ptr<int>();
  p.flags = flags.data_ptr<int>();
  p.staging = reinterpret_cast<const uint16_t*>(staging.data_ptr());
  p.overflow = reinterpret_cast<const uint16_t*>(overflow.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.seq_lens = seqused_k.data_ptr<int>();
  p.cu_q = cu_q.data_ptr<int>();
  p.bias = reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr());
  p.proj = inkernel ? reinterpret_cast<const __nv_bfloat16*>(proj->data_ptr()) : nullptr;
  p.o_partial = o_partial.data_ptr<float>();
  p.m_partial = m_partial.data_ptr<float>();
  p.l_partial = l_partial.data_ptr<float>();
  p.scale = static_cast<float>(scale);
  p.tokens = static_cast<int>(q.size(0));
  p.sq0 = q.stride(0);
  p.sq1 = q.stride(1);
  p.stride = stride;
  p.npages = static_cast<int>(npages);
  p.sp = page_table.stride(0);
  p.pt_width = static_cast<int>(page_table.size(1));
  p.nstage = static_cast<int>(staging.size(0));
  p.noverflow = static_cast<int>(overflow.size(0));
  p.sb0 = bias.stride(0);
  p.sb1 = bias.stride(1);
  p.heads_k = static_cast<int>(heads_k);
  p.qlen = static_cast<int>(qlen);
  p.group = static_cast<int>(group);
  p.extent = static_cast<int>(extent);
  p.ragged = ragged ? 1 : 0;
  p.window_left = -1;

  dim3 grid(batch * static_cast<int>(heads_k), static_cast<int>(splits), q_tiles);
  dim3 block((q_rows <= 16) ? 64 : 128);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#define DISPATCH_MODE(QR, KM)                                              \
  do {                                                                     \
    if (inkernel) {                                                        \
      if (pdl) launch_one<QR, true, true, KM>(p, grid, block, stream);     \
      else launch_one<QR, true, false, KM>(p, grid, block, stream);        \
    } else {                                                               \
      if (pdl) launch_one<QR, false, true, KM>(p, grid, block, stream);    \
      else launch_one<QR, false, false, KM>(p, grid, block, stream);       \
    }                                                                      \
  } while (0)

#define DISPATCH_QR(QR)                                                    \
  do {                                                                     \
    if (kv_mode == 0) { DISPATCH_MODE(QR, 0); }                            \
    else if (kv_mode == 1) { DISPATCH_MODE(QR, 1); }                       \
    else if (kv_mode == 2) { DISPATCH_MODE(QR, 2); }                       \
    else { TORCH_CHECK(false, "inkling_kv12s: invalid kv_mode=", kv_mode); } \
  } while (0)

  if (q_rows == 16) {
    DISPATCH_QR(16);
  } else if (q_rows == 24) {
    DISPATCH_QR(24);
  } else {
    DISPATCH_QR(32);
  }
#undef DISPATCH_QR
#undef DISPATCH_MODE
}

std::tuple<int, int, int, int> kernel_info(int device_idx, int rows, bool inkernel, bool pdl, int kv_mode = 0) {
  c10::cuda::CUDAGuard guard(device_idx);
  const int q_rows = (rows <= 16) ? 16 : (rows <= 24 ? 24 : 32);
  const void* fn = nullptr;
#define PICK_KM(QR, KM)                                                                      \
  fn = inkernel ? (pdl ? (const void*)k_kv12s_decode<QR, true, true, KM>                     \
                       : (const void*)k_kv12s_decode<QR, true, false, KM>)                   \
                : (pdl ? (const void*)k_kv12s_decode<QR, false, true, KM>                    \
                       : (const void*)k_kv12s_decode<QR, false, false, KM>)
#define PICK_QR(QR)                                                                          \
  do {                                                                                       \
    if (kv_mode == 0) { PICK_KM(QR, 0); }                                                    \
    else if (kv_mode == 1) { PICK_KM(QR, 1); }                                               \
    else if (kv_mode == 2) { PICK_KM(QR, 2); }                                               \
    else { PICK_KM(QR, 3); }                                                                 \
  } while (0)
  if (q_rows == 16) {
    PICK_QR(16);
  } else if (q_rows == 24) {
    PICK_QR(24);
  } else {
    PICK_QR(32);
  }
#undef PICK_QR
#undef PICK_KM
  cudaFuncAttributes attr{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
  int blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fn, (q_rows <= 16) ? 64 : 128, 0));
  return std::make_tuple(attr.numRegs, static_cast<int>(attr.localSizeBytes),
                         static_cast<int>(attr.sharedSizeBytes), blocks_per_sm);
}

// ===========================================================================
// Native SM120 CUDA 12-bit KV page packer (bit-exact with Triton device._pack):
//   - Scans 128 locations per CTA (992 CTAs instead of 126,976 CTAs at T=7936!)
//   - Stages 128x128 BF16 page-head in 32 KiB SMEM via coalesced uint4 loads
//   - Packs in ~48 regs (3 CTAs/SM vs Triton's 255 regs / 1 CTA/SM) with
//     coalesced uint32 SM stores and uint16 EX stores.
// ===========================================================================
struct PackParams {
  const void* loc;
  const int16_t* k;
  const int16_t* v;
  uint8_t* sm;
  uint8_t* ex;
  int32_t* esc;
  int32_t* off;
  int32_t* refs;
  const int32_t* flags;
  const int16_t* stage;
  int16_t* overflow;
  int32_t* locks;
  int32_t* fail;
  int n_rows;
  int npages;
  int heads;
  long long stride;
  long long k0, k1, v0, v1;
  int overflow_slots;
  int live;
};

__device__ __forceinline__ void kv12_escape(uint32_t bits, uint32_t& e4, uint32_t& is_esc) {
  uint32_t exp = (bits >> 7) & 255u;
  bool is_inline = (exp >= 116u) && (exp < 131u);
  e4 = is_inline ? (exp - 116u) : 15u;
  is_esc = (exp != 0u && !is_inline) ? 1u : 0u;
}

__device__ __forceinline__ uint32_t kv12_sm(uint32_t bits) {
  return ((bits >> 8) & 128u) | (bits & 127u);
}

template <typename LocT, bool PROMOTE, bool FORCE>
__global__ void __launch_bounds__(128, 3) k_kv12s_pack_sm120(const PackParams p) {
  constexpr int kCap = 64;
  constexpr int kChunk = 32;
  constexpr int kShift = 8;
  constexpr int kCountMask = 255;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane_t = tid & 31;
  const int head = blockIdx.y;
  const int kind = blockIdx.z;
  const int lane_id = head * 2 + kind;

  __shared__ __align__(16) uint16_t s_data[128][128];  // 32 KiB
  __shared__ int s_matches[128];
  __shared__ int s_nmatch;
  __shared__ int s_row_cnt[128];
  __shared__ int s_row_off[129];
  __shared__ int s_warp_tot[4];
  __shared__ int s_ov_slot;

  const LocT* loc_ptr = reinterpret_cast<const LocT*>(p.loc);

  int nmatch = 0;
  if constexpr (PROMOTE) {
    int i = blockIdx.x;
    if (i >= p.n_rows) return;
    if (tid == 0) {
      int64_t pg = static_cast<int64_t>(loc_ptr[i]);
      if (pg > 0 && pg < p.npages) {
        s_matches[0] = i;
        s_nmatch = 1;
      } else {
        s_nmatch = 0;
      }
    }
    __syncthreads();
    nmatch = s_nmatch;
  } else {
    if (tid == 0) s_nmatch = 0;
    __syncthreads();
    int i = blockIdx.x * 128 + tid;
    if (i < p.n_rows) {
      int64_t lc = static_cast<int64_t>(loc_ptr[i]);
      int64_t pg = lc >> 7;
      if (lc >= 128 && pg < p.npages && (lc & 127) == 127) {
        int idx = atomicAdd(&s_nmatch, 1);
        s_matches[idx] = i;
      }
    }
    __syncthreads();
    nmatch = s_nmatch;
  }
  if (nmatch == 0) return;

  for (int m_idx = 0; m_idx < nmatch; ++m_idx) {
    const int i = s_matches[m_idx];
    const int64_t lc = static_cast<int64_t>(loc_ptr[i]);
    const int64_t page = PROMOTE ? lc : (lc >> 7);
    const int64_t base = page * p.stride;
    const int32_t flags = __ldg(p.flags + (base >> 2));
    bool direct = false;
    if constexpr (!PROMOTE) {
      int start_i = i - 127;
      if (start_i >= 0) {
        int64_t lo_val = static_cast<int64_t>(loc_ptr[start_i]);
        direct = (lo_val == lc - 127);
      }
    }
    if constexpr (PROMOTE) {
      if (!(flags >= 2 && ((flags & kCountMask) == 129) && ((flags >> kShift) < p.live))) {
        continue;
      }
    } else {
      if (!(flags >= 2 || direct)) {
        continue;
      }
    }

    // Pass 1: Load 128x128 BF16 into s_data[128][128] (4 warps x 2 rows/warp = 8 rows/iter; 16 lanes/row, 8 BF16/lane)
    // and compute per-row escape count simultaneously via 16-lane half-warp butterfly reduction.
    const int64_t slot = static_cast<int64_t>(flags >> kShift);
    const uint16_t* src_base = direct
        ? reinterpret_cast<const uint16_t*>((kind == 0 ? p.k : p.v) + static_cast<int64_t>(i - 127) * (kind == 0 ? p.k0 : p.v0) +
                                            static_cast<int64_t>(head) * (kind == 0 ? p.k1 : p.v1))
        : reinterpret_cast<const uint16_t*>(p.stage + (((slot * 2 + kind) * 128) * p.heads + head) * 128);
    const int64_t src_row_stride = direct ? (kind == 0 ? p.k0 : p.v0) : (static_cast<int64_t>(p.heads) * 128);
    const int sub = lane_t >> 4;    // 0 or 1 (2 rows per warp)
    const int col8 = lane_t & 15;   // 0..15 (8 BF16 = 16 B per lane)

    for (int row = warp * 2 + sub; row < 128; row += 8) {
      const uint16_t* rptr = src_base + static_cast<int64_t>(row) * src_row_stride + col8 * 8;
      uint4 raw;
      if ((reinterpret_cast<uintptr_t>(rptr) & 15u) == 0u) {
        raw = *reinterpret_cast<const uint4*>(rptr);
      } else {
        uint16_t tmp[8] = {rptr[0], rptr[1], rptr[2], rptr[3], rptr[4], rptr[5], rptr[6], rptr[7]};
        raw = *reinterpret_cast<const uint4*>(tmp);
      }
      *reinterpret_cast<uint4*>(&s_data[row][col8 * 8]) = raw;
      uint32_t e0, x0, e1, x1, e2, x2, e3, x3, e4, x4, e5, x5, e6, x6, e7, x7;
      kv12_escape(raw.x & 0xFFFFu, e0, x0);
      kv12_escape(raw.x >> 16,     e1, x1);
      kv12_escape(raw.y & 0xFFFFu, e2, x2);
      kv12_escape(raw.y >> 16,     e3, x3);
      kv12_escape(raw.z & 0xFFFFu, e4, x4);
      kv12_escape(raw.z >> 16,     e5, x5);
      kv12_escape(raw.w & 0xFFFFu, e6, x6);
      kv12_escape(raw.w >> 16,     e7, x7);
      int c = static_cast<int>(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
#pragma unroll
      for (int off = 8; off >= 1; off >>= 1) {
        c += __shfl_xor_sync(0xffffffffu, c, off);
      }
      if (col8 == 0) {
        s_row_cnt[row] = c;
      }
    }
    __syncthreads();

    // 4-warp exclusive prefix sum over s_row_cnt[0..127] -> s_row_off[0..128]
    int rc = s_row_cnt[tid];
    int rv = rc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, rv, off);
      if (lane_t >= off) rv += n;
    }
    if (lane_t == 31) s_warp_tot[warp] = rv;
    __syncthreads();

    int wp = 0;
    if (warp >= 1) wp += s_warp_tot[0];
    if (warp >= 2) wp += s_warp_tot[1];
    if (warp >= 3) wp += s_warp_tot[2];
    s_row_off[tid] = wp + rv - rc;
    if (tid == 127) {
      s_row_off[128] = wp + rv;
    }
    __syncthreads();

    const int total_count = s_row_off[128];
    const bool spill = FORCE || (total_count > kCap);

    if (spill) {
      if (tid == 0) {
        int s = static_cast<int>((page + lane_id) % p.overflow_slots);
        int old = atomicCAS(&p.locks[s], 0, 1);
        int probes = 1;
        while (old != 0 && probes < p.overflow_slots) {
          s = (s + 1) % p.overflow_slots;
          old = atomicCAS(&p.locks[s], 0, 1);
          ++probes;
        }
        __threadfence();
        s_ov_slot = (old == 0) ? s : -1;
      }
      __syncthreads();
      const int ov = s_ov_slot;
      if (ov < 0) {
        if (tid == 0) {
          p.refs[(base >> 2) + lane_id] = 0;
          atomicOr(&p.fail[page], 1);
        }
      } else {
        uint4* dst_u4 = reinterpret_cast<uint4*>(p.overflow + static_cast<int64_t>(ov) * (128 * 128));
        const uint4* src_u4 = reinterpret_cast<const uint4*>(&s_data[0][0]);
#pragma unroll
        for (int idx = tid; idx < (128 * 128) / 8; idx += 128) {
          dst_u4[idx] = src_u4[idx];
        }
        if (tid == 0) {
          p.refs[(base >> 2) + lane_id] = ov + 1;
        }
      }
    } else {
      int32_t* stream_esc = p.esc + (base >> 2) + lane_id * kCap;
      const int64_t kind_base = static_cast<int64_t>(kind) * 128;
      for (int row = warp * 2 + sub; row < 128; row += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&s_data[row][col8 * 8]);
        const uint32_t v0 = raw.x & 0xFFFFu, v1 = raw.x >> 16;
        const uint32_t v2 = raw.y & 0xFFFFu, v3 = raw.y >> 16;
        const uint32_t v4 = raw.z & 0xFFFFu, v5 = raw.z >> 16;
        const uint32_t v6 = raw.w & 0xFFFFu, v7 = raw.w >> 16;
        uint32_t e0, x0, e1, x1, e2, x2, e3, x3, e4, x4, e5, x5, e6, x6, e7, x7;
        kv12_escape(v0, e0, x0);
        kv12_escape(v1, e1, x1);
        kv12_escape(v2, e2, x2);
        kv12_escape(v3, e3, x3);
        kv12_escape(v4, e4, x4);
        kv12_escape(v5, e5, x5);
        kv12_escape(v6, e6, x6);
        kv12_escape(v7, e7, x7);

        const int64_t elem = ((kind_base + row) * p.heads + head) * 128 + col8 * 8;
        const uint32_t sm_lo = kv12_sm(v0) | (kv12_sm(v1) << 8) | (kv12_sm(v2) << 16) | (kv12_sm(v3) << 24);
        const uint32_t sm_hi = kv12_sm(v4) | (kv12_sm(v5) << 8) | (kv12_sm(v6) << 16) | (kv12_sm(v7) << 24);
        *reinterpret_cast<uint2*>(p.sm + base + elem) = make_uint2(sm_lo, sm_hi);
        const uint32_t ex4 = (e0 | (e1 << 4)) | ((e2 | (e3 << 4)) << 8) |
                             ((e4 | (e5 << 4)) << 16) | ((e6 | (e7 << 4)) << 24);
        *reinterpret_cast<uint32_t*>(p.ex + base + (elem >> 1)) = ex4;

        const int row_cnt = s_row_cnt[row];
        if (row_cnt > 0) {
          const uint32_t half_mask = sub ? 0xffff0000u : 0x0000ffffu;
          int lc8 = static_cast<int>(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
          int r_scan = lc8;
#pragma unroll
          for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(half_mask, r_scan, off, 16);
            if (col8 >= off) r_scan += n;
          }
          int pos = s_row_off[row] + r_scan - lc8;
          const int dim0 = col8 * 8;
          if (x0) stream_esc[pos++] = (row << 23) | (dim0 << 16) | static_cast<int>(v0);
          if (x1) stream_esc[pos++] = (row << 23) | ((dim0 + 1) << 16) | static_cast<int>(v1);
          if (x2) stream_esc[pos++] = (row << 23) | ((dim0 + 2) << 16) | static_cast<int>(v2);
          if (x3) stream_esc[pos++] = (row << 23) | ((dim0 + 3) << 16) | static_cast<int>(v3);
          if (x4) stream_esc[pos++] = (row << 23) | ((dim0 + 4) << 16) | static_cast<int>(v4);
          if (x5) stream_esc[pos++] = (row << 23) | ((dim0 + 5) << 16) | static_cast<int>(v5);
          if (x6) stream_esc[pos++] = (row << 23) | ((dim0 + 6) << 16) | static_cast<int>(v6);
          if (x7) stream_esc[pos++] = (row << 23) | ((dim0 + 7) << 16) | static_cast<int>(v7);
        }
      }
      if (tid <= 128 / kChunk) {
        int32_t* offs = p.off + (base >> 2) + lane_id * (128 / kChunk + 1);
        offs[tid] = (tid == 0) ? 0 : s_row_off[tid * kChunk];
      }
      if (tid == 0) {
        p.refs[(base >> 2) + lane_id] = 0;
      }
    }
    if (m_idx + 1 < nmatch) {
      __syncthreads();
    }
  }
}

// ===========================================================================
// Native SM120 CUDA quantized KV packers (zero SMEM, zero overflow):
//   KV_MODE == 1 (kv8m):   K & V -> per-32 UE8M0 MXFP8 (FP8 E4M3 + UE8M0 scale)
//   KV_MODE == 2 (kv8k4v): K -> per-32 UE8M0 MXFP8, V -> per-32 asymmetric uint4 + (bf16 scale, bf16 min)
// ===========================================================================
template <int KV_MODE>
__device__ __forceinline__ void pack_head_rows_quant(
    const uint16_t* __restrict__ src_base,
    int64_t src_row_stride,
    uint8_t* __restrict__ sm_dst,
    uint8_t* __restrict__ ex_dst,
    int32_t* __restrict__ refs_dst,
    int64_t base,
    int heads,
    int head,
    int kind,
    int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col4 = lane * 4;
  const int g32 = lane >> 3;

  const bool is_u4 = (KV_MODE == 2) && (kind == 1);
  if (!is_u4) {
    const int64_t data_base = base + ((static_cast<int64_t>(kind) * 128) * heads + head) * 128;
    const int64_t sf_base = base + ((static_cast<int64_t>(kind) * 128) * heads + head) * 4;
    const int64_t data_row_stride = static_cast<int64_t>(heads) * 128;
    const int64_t sf_row_stride = static_cast<int64_t>(heads) * 4;

    for (int row = warp; row < 128; row += 4) {
      const uint16_t* rptr = src_base + static_cast<int64_t>(row) * src_row_stride + col4;
      uint2 raw;
      if ((reinterpret_cast<uintptr_t>(rptr) & 7u) == 0u) {
        raw = *reinterpret_cast<const uint2*>(rptr);
      } else {
        uint16_t t[4] = {rptr[0], rptr[1], rptr[2], rptr[3]};
        raw = *reinterpret_cast<const uint2*>(t);
      }
      const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&raw);
      const float v0 = __bfloat162float(bh[0]);
      const float v1 = __bfloat162float(bh[1]);
      const float v2 = __bfloat162float(bh[2]);
      const float v3 = __bfloat162float(bh[3]);
      float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      float inv_s;
      const uint8_t sf = (amax == 0.f) ? 0u : amax_to_ue8m0(amax, inv_s);
      if (amax == 0.f) inv_s = 0.f;
      const uint32_t fp8_4 = pack_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
      *reinterpret_cast<uint32_t*>(sm_dst + data_base + static_cast<int64_t>(row) * data_row_stride + col4) = fp8_4;
      const uint32_t sf_u = static_cast<uint32_t>(sf);
      const uint32_t sf1 = __shfl_sync(0xffffffffu, sf_u, 8);
      const uint32_t sf2 = __shfl_sync(0xffffffffu, sf_u, 16);
      const uint32_t sf3 = __shfl_sync(0xffffffffu, sf_u, 24);
      if (lane == 0) {
        *reinterpret_cast<uint32_t*>(ex_dst + sf_base + static_cast<int64_t>(row) * sf_row_stride) =
            sf_u | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
      }
    }
  } else {
    const int64_t v4_base = base + static_cast<int64_t>(128) * heads * 128 + static_cast<int64_t>(head) * 64;
    const int64_t vsm_base = base + static_cast<int64_t>(128) * heads * 4 + static_cast<int64_t>(head) * 16;
    const int64_t v4_row_stride = static_cast<int64_t>(heads) * 64;
    const int64_t vsm_row_stride = static_cast<int64_t>(heads) * 16;

    for (int row = warp; row < 128; row += 4) {
      const uint16_t* rptr = src_base + static_cast<int64_t>(row) * src_row_stride + col4;
      uint2 raw;
      if ((reinterpret_cast<uintptr_t>(rptr) & 7u) == 0u) {
        raw = *reinterpret_cast<const uint2*>(rptr);
      } else {
        uint16_t t[4] = {rptr[0], rptr[1], rptr[2], rptr[3]};
        raw = *reinterpret_cast<const uint2*>(t);
      }
      const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&raw);
      const float v0 = __bfloat162float(bh[0]);
      const float v1 = __bfloat162float(bh[1]);
      const float v2 = __bfloat162float(bh[2]);
      const float v3 = __bfloat162float(bh[3]);
      float vmin = fminf(fminf(v0, v1), fminf(v2, v3));
      float vmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 4));
      vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 2));
      vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 1));
      vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 4));
      vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 2));
      vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
      const float scale_raw = (vmax > vmin) ? (vmax - vmin) * (1.f / 15.f) : 0.f;
      const __nv_bfloat162 sm_b = __floats2bfloat162_rn(scale_raw, vmin);
      const float sf = __bfloat162float(sm_b.x);
      const float mf = __bfloat162float(sm_b.y);
      const float inv_s = (sf > 0.f) ? (1.f / sf) : 0.f;
      const uint32_t q0 = static_cast<uint32_t>(min(15, max(0, __float2int_rn((v0 - mf) * inv_s))));
      const uint32_t q1 = static_cast<uint32_t>(min(15, max(0, __float2int_rn((v1 - mf) * inv_s))));
      const uint32_t q2 = static_cast<uint32_t>(min(15, max(0, __float2int_rn((v2 - mf) * inv_s))));
      const uint32_t q3 = static_cast<uint32_t>(min(15, max(0, __float2int_rn((v3 - mf) * inv_s))));
      const uint16_t nib4 = static_cast<uint16_t>((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
      *reinterpret_cast<uint16_t*>(sm_dst + v4_base + static_cast<int64_t>(row) * v4_row_stride + lane * 2) = nib4;
      if ((lane & 7) == 0) {
        *reinterpret_cast<uint32_t*>(ex_dst + vsm_base + static_cast<int64_t>(row) * vsm_row_stride + g32 * 4) =
            *reinterpret_cast<const uint32_t*>(&sm_b);
      }
    }
  }
  if (tid == 0) {
    refs_dst[(base >> 2) + head * 2 + kind] = 0;
  }
}

template <typename LocT, bool PROMOTE, int KV_MODE>
__global__ void __launch_bounds__(128, 4) k_kv_pack_quant_sm120(const PackParams p) {
  constexpr int kShift = 8;
  constexpr int kCountMask = 255;

  const int tid = threadIdx.x;
  const int head = blockIdx.y;
  const int kind = blockIdx.z;

  __shared__ int s_matches[128];
  __shared__ int s_nmatch;

  const LocT* loc_ptr = reinterpret_cast<const LocT*>(p.loc);
  int nmatch = 0;
  if constexpr (PROMOTE) {
    int i = blockIdx.x;
    if (i >= p.n_rows) return;
    if (tid == 0) {
      int64_t pg = static_cast<int64_t>(loc_ptr[i]);
      if (pg > 0 && pg < p.npages) {
        s_matches[0] = i;
        s_nmatch = 1;
      } else {
        s_nmatch = 0;
      }
    }
    __syncthreads();
    nmatch = s_nmatch;
  } else {
    if (tid == 0) s_nmatch = 0;
    __syncthreads();
    int i = blockIdx.x * 128 + tid;
    if (i < p.n_rows) {
      int64_t lc = static_cast<int64_t>(loc_ptr[i]);
      int64_t pg = lc >> 7;
      if (lc >= 128 && pg < p.npages && (lc & 127) == 127) {
        int idx = atomicAdd(&s_nmatch, 1);
        s_matches[idx] = i;
      }
    }
    __syncthreads();
    nmatch = s_nmatch;
  }
  if (nmatch == 0) return;

  for (int m_idx = 0; m_idx < nmatch; ++m_idx) {
    const int i = s_matches[m_idx];
    const int64_t lc = static_cast<int64_t>(loc_ptr[i]);
    const int64_t page = PROMOTE ? lc : (lc >> 7);
    const int64_t base = page * p.stride;
    const int32_t flags = __ldg(p.flags + (base >> 2));
    bool direct = false;
    if constexpr (!PROMOTE) {
      int start_i = i - 127;
      if (start_i >= 0) {
        direct = (static_cast<int64_t>(loc_ptr[start_i]) == lc - 127);
      }
    }
    if constexpr (PROMOTE) {
      if (!(flags >= 2 && ((flags & kCountMask) == 129) && ((flags >> kShift) < p.live))) continue;
    } else {
      if (!(flags >= 2 || direct)) continue;
    }
    const int64_t slot = static_cast<int64_t>(flags >> kShift);
    const uint16_t* src_base = direct
        ? reinterpret_cast<const uint16_t*>((kind == 0 ? p.k : p.v) + static_cast<int64_t>(i - 127) * (kind == 0 ? p.k0 : p.v0) +
                                            static_cast<int64_t>(head) * (kind == 0 ? p.k1 : p.v1))
        : reinterpret_cast<const uint16_t*>(p.stage + (((slot * 2 + kind) * 128) * p.heads + head) * 128);
    const int64_t src_row_stride = direct ? (kind == 0 ? p.k0 : p.v0) : (static_cast<int64_t>(p.heads) * 128);
    pack_head_rows_quant<KV_MODE>(src_base, src_row_stride, p.sm, p.ex, p.refs, base, p.heads, head, kind, tid);
  }
}

struct PackLanesQuantParams {
  const void* pages;
  uint8_t* sm;
  uint8_t* ex;
  int32_t* refs;
  const int32_t* flags;
  const int16_t* stage;
  const int64_t* deltas;
  int count;
  int npages;
  int heads;
  long long stride;
  int live;
};

template <typename LocT, int KV_MODE>
__global__ void __launch_bounds__(128, 4) k_kv_pack_lanes_quant_sm120(const PackLanesQuantParams p) {
  constexpr int kShift = 8;
  constexpr int kCountMask = 255;
  constexpr int kLaneKinds = 12;

  const int i = blockIdx.x;
  if (i >= p.count) return;
  const int head = blockIdx.y;
  const int l_idx = blockIdx.z >> 1;
  const int kind = blockIdx.z & 1;

  const LocT* pages_ptr = reinterpret_cast<const LocT*>(p.pages);
  const int64_t page = static_cast<int64_t>(pages_ptr[i]);
  if (page <= 0 || page >= p.npages) return;

  const int64_t* dl = p.deltas + static_cast<int64_t>(l_idx) * kLaneKinds;
  const int32_t* flags_l = p.flags + dl[0];
  int32_t* refs_l = p.refs + dl[3];
  const int16_t* stage_l = p.stage + dl[5];
  uint8_t* sm_l = p.sm + dl[7];
  uint8_t* ex_l = p.ex + dl[8];

  const int64_t base = page * p.stride;
  const int32_t flags = __ldg(flags_l + (base >> 2));
  if (!(flags >= 2 && ((flags & kCountMask) == 129) && ((flags >> kShift) < p.live))) return;

  const int64_t slot = static_cast<int64_t>(flags >> kShift);
  const uint16_t* src_base = reinterpret_cast<const uint16_t*>(stage_l + (((slot * 2 + kind) * 128) * p.heads + head) * 128);
  const int64_t src_row_stride = static_cast<int64_t>(p.heads) * 128;
  pack_head_rows_quant<KV_MODE>(src_base, src_row_stride, sm_l, ex_l, refs_l, base, p.heads, head, kind, threadIdx.x);
}

void pack_lanes_quant_cuda(
    const torch::Tensor& pages,
    const torch::Tensor& sm,
    const torch::Tensor& ex,
    const torch::Tensor& refs,
    const torch::Tensor& flags,
    const torch::Tensor& stage,
    const torch::Tensor& deltas,
    int64_t npages,
    int64_t heads,
    int64_t stride,
    int64_t live,
    int64_t lanes,
    int64_t kv_mode) {
  c10::cuda::CUDAGuard guard(pages.device());
  const int count = static_cast<int>(pages.numel());
  if (count == 0) return;

  PackLanesQuantParams p{};
  p.pages = pages.data_ptr();
  p.sm = sm.data_ptr<uint8_t>();
  p.ex = ex.data_ptr<uint8_t>();
  p.refs = refs.data_ptr<int32_t>();
  p.flags = flags.data_ptr<int32_t>();
  p.stage = stage.data_ptr<int16_t>();
  p.deltas = deltas.data_ptr<int64_t>();
  p.count = count;
  p.npages = static_cast<int>(npages);
  p.heads = static_cast<int>(heads);
  p.stride = stride;
  p.live = static_cast<int>(live);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(pages.device().index()).stream();
  dim3 grid(static_cast<unsigned int>(count), static_cast<unsigned int>(heads), static_cast<unsigned int>(2 * lanes));
  dim3 block(128u);
  const bool is_i64 = (pages.scalar_type() == torch::kInt64);
  if (kv_mode == 1) {
    if (is_i64) k_kv_pack_lanes_quant_sm120<int64_t, 1><<<grid, block, 0, stream>>>(p);
    else        k_kv_pack_lanes_quant_sm120<int32_t, 1><<<grid, block, 0, stream>>>(p);
  } else if (kv_mode == 2) {
    if (is_i64) k_kv_pack_lanes_quant_sm120<int64_t, 2><<<grid, block, 0, stream>>>(p);
    else        k_kv_pack_lanes_quant_sm120<int32_t, 2><<<grid, block, 0, stream>>>(p);
  } else {
    TORCH_CHECK(false, "pack_lanes_quant_cuda: unsupported kv_mode=", kv_mode);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pack_cuda(const torch::Tensor& loc,
               const torch::Tensor& k,
               const torch::Tensor& v,
               const torch::Tensor& sm,
               const torch::Tensor& ex,
               const torch::Tensor& esc,
               const torch::Tensor& off,
               const torch::Tensor& refs,
               const torch::Tensor& flags,
               const torch::Tensor& stage,
               const torch::Tensor& overflow,
               const torch::Tensor& locks,
               const torch::Tensor& fail,
               int64_t npages,
               int64_t heads,
               int64_t stride,
               int64_t live,
               bool promote,
               bool force_overflow,
               int64_t kv_mode) {
  c10::cuda::CUDAGuard guard(loc.device());
  const int n_rows = static_cast<int>(loc.numel());
  if (n_rows == 0) return;

  PackParams p{};
  p.loc = loc.data_ptr();
  p.k = k.data_ptr<int16_t>();
  p.v = v.data_ptr<int16_t>();
  p.sm = sm.data_ptr<uint8_t>();
  p.ex = ex.data_ptr<uint8_t>();
  p.esc = esc.data_ptr<int32_t>();
  p.off = off.data_ptr<int32_t>();
  p.refs = refs.data_ptr<int32_t>();
  p.flags = flags.data_ptr<int32_t>();
  p.stage = stage.data_ptr<int16_t>();
  p.overflow = overflow.data_ptr<int16_t>();
  p.locks = locks.data_ptr<int32_t>();
  p.fail = fail.data_ptr<int32_t>();
  p.n_rows = n_rows;
  p.npages = static_cast<int>(npages);
  p.heads = static_cast<int>(heads);
  p.stride = stride;
  p.k0 = k.stride(0);
  p.k1 = k.dim() > 1 ? k.stride(1) : 0;
  p.v0 = v.stride(0);
  p.v1 = v.dim() > 1 ? v.stride(1) : 0;
  p.overflow_slots = static_cast<int>(overflow.size(0));
  p.live = static_cast<int>(live);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(loc.device().index()).stream();
  const int gx = promote ? n_rows : ((n_rows + 127) / 128);
  dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(heads), 2u);
  dim3 block(128u);

  const bool is_i64 = (loc.scalar_type() == torch::kInt64);
  if (kv_mode == 1) {
    if (is_i64) {
      if (promote) k_kv_pack_quant_sm120<int64_t, true, 1><<<grid, block, 0, stream>>>(p);
      else         k_kv_pack_quant_sm120<int64_t, false, 1><<<grid, block, 0, stream>>>(p);
    } else {
      if (promote) k_kv_pack_quant_sm120<int32_t, true, 1><<<grid, block, 0, stream>>>(p);
      else         k_kv_pack_quant_sm120<int32_t, false, 1><<<grid, block, 0, stream>>>(p);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (kv_mode == 2) {
    if (is_i64) {
      if (promote) k_kv_pack_quant_sm120<int64_t, true, 2><<<grid, block, 0, stream>>>(p);
      else         k_kv_pack_quant_sm120<int64_t, false, 2><<<grid, block, 0, stream>>>(p);
    } else {
      if (promote) k_kv_pack_quant_sm120<int32_t, true, 2><<<grid, block, 0, stream>>>(p);
      else         k_kv_pack_quant_sm120<int32_t, false, 2><<<grid, block, 0, stream>>>(p);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#define LAUNCH_PACK(LT, PR, FO) \
  k_kv12s_pack_sm120<LT, PR, FO><<<grid, block, 0, stream>>>(p)
  if (is_i64) {
    if (promote) {
      if (force_overflow) LAUNCH_PACK(int64_t, true, true);
      else                LAUNCH_PACK(int64_t, true, false);
    } else {
      if (force_overflow) LAUNCH_PACK(int64_t, false, true);
      else                LAUNCH_PACK(int64_t, false, false);
    }
  } else {
    if (promote) {
      if (force_overflow) LAUNCH_PACK(int32_t, true, true);
      else                LAUNCH_PACK(int32_t, true, false);
    } else {
      if (force_overflow) LAUNCH_PACK(int32_t, false, true);
      else                LAUNCH_PACK(int32_t, false, false);
    }
  }
#undef LAUNCH_PACK
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Direct per-32 UE8M0 MXFP8 SWA KV writer: quantizes [N, H, 128] BF16 K and V directly into page-major
// fp8 [pages, 2, 128, H, 128] uint8 + sf [pages, 2, 128, H, 4] uint8 (2,112 B/tok/visit vs 4,096 B BF16).
// Grid: (n_rows, 2) where blockIdx.y = kind (0=K, 1=V). Block: H * 32 threads (8 threads per 32-elem block, 4 dims/thr).
// Launched with SM90+/SM120 PDL so _attention_prologue -> k_swa_quant_mxfp8 -> k_kv12s_decode overlap launch latency.
template <typename LocT, bool PDL>
__global__ void k_swa_quant_mxfp8(
    const LocT* __restrict__ loc,
    const __nv_bfloat16* __restrict__ src_k,
    const __nv_bfloat16* __restrict__ src_v,
    uint8_t* __restrict__ fp8_out,
    uint8_t* __restrict__ sf_out,
    int64_t limit,
    int64_t sk0, int64_t sk1,
    int64_t sv0, int64_t sv1,
    int64_t page_stride_bytes,
    int heads) {
  const int row_i = blockIdx.x;
  const int kind = blockIdx.y;
  const int tid = threadIdx.x;
  const int h = tid >> 5;
  const int lane = tid & 31;
  const int g32 = lane >> 3;      // 0..3 (four 32-element MXFP8 blocks per 128-dim head)
  const int sub = lane & 7;       // 0..7 (each thread owns 4 contiguous elements)
  const int d0 = g32 * 32 + sub * 4;

  if constexpr (PDL) {
    pdl_wait();
  }

  const int64_t pos = static_cast<int64_t>(loc[row_i]);
  if (pos <= 0 || pos >= limit || h >= heads) {
    if constexpr (PDL) {
      pdl_launch_dependents();
    }
    return;
  }

  const __nv_bfloat16* src = (kind == 0)
      ? (src_k + static_cast<int64_t>(row_i) * sk0 + static_cast<int64_t>(h) * sk1 + d0)
      : (src_v + static_cast<int64_t>(row_i) * sv0 + static_cast<int64_t>(h) * sv1 + d0);
  const uint2 raw = *reinterpret_cast<const uint2*>(src);
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  const float f0 = __bfloat162float(b0.x);
  const float f1 = __bfloat162float(b0.y);
  const float f2 = __bfloat162float(b1.x);
  const float f3 = __bfloat162float(b1.y);

  float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  float inv_s = 0.f;
  const uint8_t sf_byte = (amax == 0.f) ? 0u : amax_to_ue8m0(amax, inv_s);
  const uint32_t q4 = (amax == 0.f) ? 0u : pack_e4m3x4(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);

  const int64_t page = pos / kPage;
  const int slot = static_cast<int>(pos % kPage);
  const int64_t st = page * page_stride_bytes;
  const int el_off = ((kind * kPage + slot) * heads + h) * kDim + d0;
  if constexpr (PDL) {
    pdl_launch_dependents();
  }
  *reinterpret_cast<uint32_t*>(fp8_out + st + el_off) = q4;
  // Pack 4 UE8M0 scale bytes per head into one aligned uint32_t store (4x fewer scale STGs).
  const uint32_t s0 = static_cast<uint32_t>(sf_byte);
  const uint32_t s1 = __shfl_sync(0xffffffffu, s0, 8);
  const uint32_t s2 = __shfl_sync(0xffffffffu, s0, 16);
  const uint32_t s3 = __shfl_sync(0xffffffffu, s0, 24);
  if (lane == 0) {
    const int sf_off = ((kind * kPage + slot) * heads + h) * 4;
    *reinterpret_cast<uint32_t*>(sf_out + st + sf_off) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
}

void swa_quant_mxfp8_cuda(
    torch::Tensor loc,
    torch::Tensor cache_k,
    torch::Tensor cache_v,
    torch::Tensor fp8_out,
    torch::Tensor sf_out,
    int64_t limit,
    int64_t page_stride_bytes,
    int64_t heads) {
  const int64_t n_rows = loc.numel();
  if (n_rows <= 0) return;
  TORCH_CHECK((reinterpret_cast<uintptr_t>(sf_out.data_ptr()) & 3u) == 0u && (page_stride_bytes & 3) == 0,
              "swa_quant_mxfp8_cuda: sf_out and page_stride_bytes must be 4-byte aligned");
  c10::cuda::CUDAGuard guard(cache_k.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(n_rows), 2);
  dim3 block(static_cast<unsigned>(heads * 32));
  const int64_t sk0 = cache_k.stride(0), sk1 = cache_k.stride(1);
  const int64_t sv0 = cache_v.stride(0), sv1 = cache_v.stride(1);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(cache_k.data_ptr());
  const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(cache_v.data_ptr());
  uint8_t* fp8_ptr = fp8_out.data_ptr<uint8_t>();
  uint8_t* sf_ptr = sf_out.data_ptr<uint8_t>();
  const int h_i = static_cast<int>(heads);
  if (loc.scalar_type() == at::kLong) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, k_swa_quant_mxfp8<int64_t, true>,
        loc.data_ptr<int64_t>(), k_ptr, v_ptr, fp8_ptr, sf_ptr,
        limit, sk0, sk1, sv0, sv1, page_stride_bytes, h_i));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, k_swa_quant_mxfp8<int32_t, true>,
        loc.data_ptr<int32_t>(), k_ptr, v_ptr, fp8_ptr, sf_ptr,
        limit, sk0, sk1, sv0, sv1, page_stride_bytes, h_i));
  }
}

void swa_partials_cuda(
    torch::Tensor q,
    torch::Tensor fp8,
    torch::Tensor sf,
    torch::Tensor page_table,
    torch::Tensor seqused_k,
    torch::Tensor cu_q,
    torch::Tensor bias,
    c10::optional<torch::Tensor> proj,
    torch::Tensor o_partial,
    torch::Tensor m_partial,
    torch::Tensor l_partial,
    double scale,
    int64_t stride,
    int64_t npages,
    int64_t heads_k,
    int64_t qlen,
    int64_t group,
    int64_t extent,
    int64_t splits,
    int64_t window_left,
    bool ragged,
    bool pdl) {
  c10::cuda::CUDAGuard guard(q.device());
  const int batch = static_cast<int>(seqused_k.numel());
  const int rows = static_cast<int>(qlen * group);
  const int q_rows = (rows <= 16) ? 16 : (rows <= 24 ? 24 : 32);
  const int mw = (q_rows <= 16) ? 1 : 2;
  const int tile_rows = mw * 16;
  const int q_tiles = (rows + tile_rows - 1) / tile_rows;
  const bool inkernel = proj.has_value();

  Params p{};
  p.Q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.sm = fp8.data_ptr<uint8_t>();
  p.ex = sf.data_ptr<uint8_t>();
  p.page_table = page_table.data_ptr<int>();
  p.seq_lens = seqused_k.data_ptr<int>();
  p.cu_q = cu_q.data_ptr<int>();
  p.bias = reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr());
  p.proj = inkernel ? reinterpret_cast<const __nv_bfloat16*>(proj->data_ptr()) : nullptr;
  p.o_partial = o_partial.data_ptr<float>();
  p.m_partial = m_partial.data_ptr<float>();
  p.l_partial = l_partial.data_ptr<float>();
  p.scale = static_cast<float>(scale);
  p.tokens = static_cast<int>(q.size(0));
  p.sq0 = q.stride(0);
  p.sq1 = q.stride(1);
  p.stride = stride;
  p.npages = static_cast<int>(npages);
  p.sp = page_table.stride(0);
  p.pt_width = static_cast<int>(page_table.size(1));
  p.sb0 = bias.stride(0);
  p.sb1 = bias.stride(1);
  p.heads_k = static_cast<int>(heads_k);
  p.qlen = static_cast<int>(qlen);
  p.group = static_cast<int>(group);
  p.extent = static_cast<int>(extent);
  p.ragged = ragged ? 1 : 0;
  p.window_left = static_cast<int>(window_left);

  dim3 grid(batch * static_cast<int>(heads_k), static_cast<int>(splits), q_tiles);
  dim3 block((q_rows <= 16) ? 64 : 128);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#define DISPATCH_SWA(QR)                                                   \
  do {                                                                     \
    if (inkernel) {                                                        \
      if (pdl) launch_one<QR, true, true, 3>(p, grid, block, stream);      \
      else launch_one<QR, true, false, 3>(p, grid, block, stream);         \
    } else {                                                               \
      if (pdl) launch_one<QR, false, true, 3>(p, grid, block, stream);     \
      else launch_one<QR, false, false, 3>(p, grid, block, stream);        \
    }                                                                      \
  } while (0)

  if (q_rows == 16) {
    DISPATCH_SWA(16);
  } else if (q_rows == 24) {
    DISPATCH_SWA(24);
  } else {
    DISPATCH_SWA(32);
  }
#undef DISPATCH_SWA
}

}  // namespace kv12s_sm120

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("partials_cuda", &kv12s_sm120::partials_cuda,
        "SM120 CUDA split-KV packed attention partials (kv12s/kv8m/kv8k4v)",
        py::arg("q"), py::arg("sm"), py::arg("ex"), py::arg("esc"), py::arg("off"),
        py::arg("refs"), py::arg("flags"), py::arg("staging"), py::arg("overflow"),
        py::arg("page_table"), py::arg("seqused_k"), py::arg("cu_q"), py::arg("bias"),
        py::arg("proj"), py::arg("o_partial"), py::arg("m_partial"), py::arg("l_partial"),
        py::arg("scale"), py::arg("stride"), py::arg("npages"), py::arg("heads_k"),
        py::arg("qlen"), py::arg("group"), py::arg("extent"), py::arg("splits"),
        py::arg("ragged"), py::arg("pdl"), py::arg("kv_mode") = 0);
  m.def("swa_partials_cuda", &kv12s_sm120::swa_partials_cuda,
        "SM120 CUDA split-KV MXFP8 SWA attention partials (kv_mode=3)");
  m.def("swa_quant_mxfp8_cuda", &kv12s_sm120::swa_quant_mxfp8_cuda,
        "SM120 CUDA direct BF16 -> page-major MXFP8 SWA KV writer");
  m.def("pack_cuda", &kv12s_sm120::pack_cuda,
        "SM120 CUDA KV page packer (kv12s/kv8m/kv8k4v)",
        py::arg("loc"), py::arg("k"), py::arg("v"), py::arg("sm"), py::arg("ex"),
        py::arg("esc"), py::arg("off"), py::arg("refs"), py::arg("flags"),
        py::arg("stage"), py::arg("overflow"), py::arg("locks"), py::arg("fail"),
        py::arg("npages"), py::arg("heads"), py::arg("stride"), py::arg("live"),
        py::arg("promote"), py::arg("force_overflow"), py::arg("kv_mode") = 0);
  m.def("pack_lanes_quant_cuda", &kv12s_sm120::pack_lanes_quant_cuda,
        "SM120 CUDA batched LaneGroup quantized KV page packer (kv8m/kv8k4v)");
  m.def("kernel_info", &kv12s_sm120::kernel_info,
        "Query compiled SM120 CUDA kernel registers/spills/smem/occupancy",
        py::arg("device_idx"), py::arg("rows"), py::arg("inkernel"), py::arg("pdl"),
        py::arg("kv_mode") = 0);
}

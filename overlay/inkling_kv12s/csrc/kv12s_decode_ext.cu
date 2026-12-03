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
};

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
    const bool k0a = v0 && (pos_a < seqlen) && (qpos0 - pos_a >= 0);
    const bool k0b = v0 && (pos_b < seqlen) && (qpos0 - pos_b >= 0);
    const bool k1a = v1 && (pos_a < seqlen) && (qpos1 - pos_a >= 0);
    const bool k1b = v1 && (pos_b < seqlen) && (qpos1 - pos_b >= 0);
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
template <int QRows, bool INKERNEL_BIAS, bool PDL>
__global__ void __launch_bounds__((QRows <= 16) ? 64 : 128, (QRows <= 16) ? 4 : 3) k_kv12s_decode(const Params p) {
  if constexpr (PDL) {
    pdl_wait();
  }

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

  const int seqlen = min(max(p.seq_lens[b], 0), p.pt_width * kPage);
  const int total_tiles = (seqlen + kBN - 1) / kBN;
  const int per_split = (total_tiles + splits - 1) / splits;
  const int tile_lo = split * per_split;
  const int tile_hi = min(tile_lo + per_split, total_tiles);

  int start_q = b * p.qlen;
  int length = p.qlen;
  if (p.ragged) {
    start_q = min(max(p.cu_q[b], 0), p.tokens);
    const int end_q = min(max(p.cu_q[b + 1], start_q), p.tokens);
    length = min(end_q - start_q, p.qlen);
  }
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
      float* o0 = p.o_partial + st0 * kDim + d_base;
      for (int d = t * 4; d < kD8 * 8; d += 16) *reinterpret_cast<float4*>(o0 + d) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (r1 < active_rows) {
      const int tok1 = start_q + r1 / p.group, qh1 = hk * p.group + r1 % p.group;
      const size_t st1 = ((size_t)split * p.tokens + tok1) * head_total + qh1;
      if (wd == 0 && t == 0) {
        p.m_partial[st1] = -INFINITY;
        p.l_partial[st1] = 0.f;
      }
      float* o1 = p.o_partial + st1 * kDim + d_base;
      for (int d = t * 4; d < kD8 * 8; d += 16) *reinterpret_cast<float4*>(o1 + d) = make_float4(0.f, 0.f, 0.f, 0.f);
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
  __syncthreads();

  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;
  float acc[kD8][4];
#pragma unroll
  for (int di = 0; di < kD8; ++di) acc[di][0] = acc[di][1] = acc[di][2] = acc[di][3] = 0.f;

  const int dg = tid & 15, doff = dg * 8, rg = tid >> 4;
  const int q_r = min(wm * 16 + (lane & 15), QRows - 1);
  const int q_h = (lane >> 4) & 1;
  const int col_lo = tile_lo / 4;
  const int col_hi = (tile_hi - 1) / 4;
  const int bias_cutoff = seqlen - length - p.extent;
  const size_t row_sm_stride = (size_t)p.heads_k * kDim;
  const size_t row_ex_stride = row_sm_stride / 2;
  const size_t v_sm_off = (size_t)kPage * row_sm_stride;
  const size_t v_ex_off = (size_t)kPage * row_ex_stride;
  const int lane_k = hk * 2;
  const int lane_v = lane_k + 1;

  // Cross-page lookahead state: next_page is loaded 4 tiles ahead (at page start), so at ti == t_end
  // cur_st is already in registers -> flags/refs/off/K[0] fire immediately with zero page_table stall!
  int cur_page = (col_lo < p.pt_width) ? __ldg(p.page_table + (size_t)b * p.sp + col_lo) : 0;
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
      cur_flg = __ldg(p.flags + cur_st / 4);
      cur_ref_k = __ldg(p.refs + cur_st / 4 + lane_k);
      cur_ref_v = __ldg(p.refs + cur_st / 4 + lane_v);
      const uint8_t* sm_b = p.sm + cur_st + (size_t)hk * kDim + doff;
      const uint8_t* ex_b = p.ex + cur_st + ((size_t)hk * kDim + doff) / 2;
      if ((c + 1) * kPage <= seqlen) {
#pragma unroll
        for (int u = 0; u < kVecs; ++u) {
          const int r = first_ti * kBN + rg + u * kRowStride;
          sk[u] = ldg64(sm_b + (size_t)r * row_sm_stride);
          xk[u] = ldg32(ex_b + (size_t)r * row_ex_stride);
        }
      }
      if (tid < 5) {
        cur_off_val = __ldg(p.off + cur_st / 4 + lane_k * 5 + tid);
      } else if (tid < 10) {
        cur_off_val = __ldg(p.off + cur_st / 4 + lane_v * 5 + (tid - 5));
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
    const uint8_t* ex_base = p.ex + st + ((size_t)hk * kDim + doff) / 2;
    const int* esc_k_ptr = p.esc + st / 4 + lane_k * 64;
    const int* esc_v_ptr = p.esc + st / 4 + lane_v * 64;

    const int t_start = (col == col_lo) ? (tile_lo & 3) : 0;
    const int t_end = (col == col_hi) ? ((tile_hi - 1) & 3) : 3;
    const int page_end_pos = (col + 1) * kPage;

    if (page_ok) {
      if (tid < 5) {
        sOffK[tid] = cur_off_val;
      } else if (tid < 10) {
        sOffV[tid - 5] = cur_off_val;
      }
    }

    const bool is_packed_k = page_ok && (flg == 1) && (ref_k == 0);
    const bool is_packed_v = page_ok && (flg == 1) && (ref_v == 0);
    const bool is_packed_full = is_packed_k && is_packed_v && (page_end_pos <= seqlen);
    const bool no_bias = (page_end_pos - 1 <= bias_cutoff) && (page_end_pos <= seqlen - length);

    if (__builtin_expect(is_packed_full, 1)) {
      auto run_packed_tiles = [&](auto no_bias_tag) __attribute__((always_inline)) {
        constexpr bool kNoBias = decltype(no_bias_tag)::value;
        // Hoist per-row query indices outside the 4-tile loop on bias-window pages (eliminates 4x integer div).
        bool v0 = false, v1 = false;
        int tok0 = 0, qh0 = 0, qpos0 = 0, tok1 = 0, qh1 = 0, qpos1 = 0;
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
        }
        auto run_tile = [&](int ti, auto is_last_tag) __attribute__((always_inline)) {
          constexpr bool kIsLast = decltype(is_last_tag)::value;
          const int r_base = ti * kBN;
#pragma unroll
          for (int u = 0; u < kVecs; ++u) {
            const int rl = rg + u * kRowStride;
            sK[rl * 16 + (dg ^ (rl & 7))] = decode8_zero15(sk[u], xk[u]);
          }
          // sk/xk are now dead -> batch V[ti] loads in a tight branch-free loop to overlap with QK + Softmax!
          uint2 sv[kVecs];
          uint32_t xv[kVecs];
#pragma unroll
          for (int u = 0; u < kVecs; ++u) {
            const int r = r_base + rg + u * kRowStride;
            sv[u] = ldg64(sm_base + v_sm_off + (size_t)r * row_sm_stride);
            xv[u] = ldg32(ex_base + v_ex_off + (size_t)r * row_ex_stride);
          }
          __syncthreads();
          patch_escapes_global<kThreads>(sK, esc_k_ptr, sOffK[ti], sOffK[ti + 1], r_base, kBN, tid);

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
                const int pos_a = key_start + ni * 8 + 2 * t, pos_b = pos_a + 1;
                const int d0a = qpos0 - pos_a, d0b = qpos0 - pos_b;
                const int d1a = qpos1 - pos_a, d1b = qpos1 - pos_b;
                const bool k0a = v0 && (pos_a < seqlen) && (d0a >= 0);
                const bool k0b = v0 && (pos_b < seqlen) && (d0b >= 0);
                const bool k1a = v1 && (pos_a < seqlen) && (d1a >= 0);
                const bool k1b = v1 && (pos_b < seqlen) && (d1b >= 0);
                float b0a = 0.f, b0b = 0.f, b1a = 0.f, b1b = 0.f;
                if (need_bias) {
                  if (k0a && d0a < p.extent) b0a = eval_table_bias(p, tok0, qh0, d0a);
                  if (k0b && d0b < p.extent) b0b = eval_table_bias(p, tok0, qh0, d0b);
                  if (k1a && d1a < p.extent) b1a = eval_table_bias(p, tok1, qh1, d1a);
                  if (k1b && d1b < p.extent) b1b = eval_table_bias(p, tok1, qh1, d1b);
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
            sV[rl * 16 + (dg ^ (rl & 7))] = decode8_zero15(sv[u], xv[u]);
          }
          // sv/xv are now dead -> overlap K[ti+1] (or next page on peeled last tile) with PV MMA!
          if constexpr (!kIsLast) {
            const int nr_base = (ti + 1) * kBN;
#pragma unroll
            for (int u = 0; u < kVecs; ++u) {
              const int nr = nr_base + rg + u * kRowStride;
              sk[u] = ldg64(sm_base + (size_t)nr * row_sm_stride);
              xk[u] = ldg32(ex_base + (size_t)nr * row_ex_stride);
            }
          } else {
            if (col < col_hi) {
              prefetch_page_body(col + 1, next_pg, 0);
            }
          }
          // Read sOffV before sV's __syncthreads() so col+1 cannot overwrite sOffV while any warp still reads it.
          const int vb0 = sOffV[ti], vb1 = sOffV[ti + 1];
          __syncthreads();
          patch_escapes_global<kThreads>(sV, esc_v_ptr, vb0, vb1, r_base, kBN, tid);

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
            } else if (ref_k) {
              if (ref_k > 0 && ref_k <= p.noverflow)
                kv = ldg128(p.overflow + (size_t)(ref_k - 1) * kPage * kDim + r * kDim + doff);
            } else {
              kv = decode8_zero15(ldg64(sm_base + (size_t)r * row_sm_stride),
                                  ldg32(ex_base + (size_t)r * row_ex_stride));
            }
          }
          sK[rl * 16 + (dg ^ (rl & 7))] = kv;
        }
        __syncthreads();
        const int vb0 = is_packed_v ? sOffV[ti] : 0, vb1 = is_packed_v ? sOffV[ti + 1] : 0;
        if (is_packed_k) {
          patch_escapes_global<kThreads>(sK, esc_k_ptr, sOffK[ti], sOffK[ti + 1], r_base, row_limit, tid);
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
            const bool k0a = v0 && (pos_a < seqlen) && (d0a >= 0);
            const bool k0b = v0 && (pos_b < seqlen) && (d0b >= 0);
            const bool k1a = v1 && (pos_a < seqlen) && (d1a >= 0);
            const bool k1b = v1 && (pos_b < seqlen) && (d1b >= 0);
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
            } else if (ref_v) {
              if (ref_v > 0 && ref_v <= p.noverflow)
                vv = ldg128(p.overflow + (size_t)(ref_v - 1) * kPage * kDim + r * kDim + doff);
            } else {
              vv = decode8_zero15(ldg64(sm_base + v_sm_off + (size_t)r * row_sm_stride),
                                  ldg32(ex_base + v_ex_off + (size_t)r * row_ex_stride));
            }
          }
          sV[rl * 16 + (dg ^ (rl & 7))] = vv;
        }
        __syncthreads();
        if (is_packed_v) {
          patch_escapes_global<kThreads>(sV, esc_v_ptr, vb0, vb1, r_base, row_limit, tid);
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

template <int QRows, bool INKERNEL_BIAS, bool PDL>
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
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_kv12s_decode<QRows, INKERNEL_BIAS, true>, p));
  } else {
    k_kv12s_decode<QRows, INKERNEL_BIAS, false><<<grid, block, 0, stream>>>(p);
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

  dim3 grid(batch * static_cast<int>(heads_k), static_cast<int>(splits), q_tiles);
  dim3 block((q_rows <= 16) ? 64 : 128);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#define DISPATCH_QR(QR)                                                \
  do {                                                                 \
    if (inkernel) {                                                    \
      if (pdl) launch_one<QR, true, true>(p, grid, block, stream);     \
      else launch_one<QR, true, false>(p, grid, block, stream);        \
    } else {                                                           \
      if (pdl) launch_one<QR, false, true>(p, grid, block, stream);    \
      else launch_one<QR, false, false>(p, grid, block, stream);       \
    }                                                                  \
  } while (0)

  if (q_rows == 16) {
    DISPATCH_QR(16);
  } else if (q_rows == 24) {
    DISPATCH_QR(24);
  } else {
    DISPATCH_QR(32);
  }
#undef DISPATCH_QR
}

std::tuple<int, int, int, int> kernel_info(int device_idx, int rows, bool inkernel, bool pdl) {
  c10::cuda::CUDAGuard guard(device_idx);
  const int q_rows = (rows <= 16) ? 16 : (rows <= 24 ? 24 : 32);
  const void* fn = nullptr;
#define PICK_QR(QR)                                                                          \
  fn = inkernel ? (pdl ? (const void*)k_kv12s_decode<QR, true, true>                         \
                       : (const void*)k_kv12s_decode<QR, true, false>)                       \
                : (pdl ? (const void*)k_kv12s_decode<QR, false, true>                        \
                       : (const void*)k_kv12s_decode<QR, false, false>)
  if (q_rows == 16) {
    PICK_QR(16);
  } else if (q_rows == 24) {
    PICK_QR(24);
  } else {
    PICK_QR(32);
  }
#undef PICK_QR
  cudaFuncAttributes attr{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
  int blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fn, (q_rows <= 16) ? 64 : 128, 0));
  return std::make_tuple(attr.numRegs, static_cast<int>(attr.localSizeBytes),
                         static_cast<int>(attr.sharedSizeBytes), blocks_per_sm);
}

}  // namespace kv12s_sm120

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("partials_cuda", &kv12s_sm120::partials_cuda, "SM120 CUDA split-KV 12-bit packed attention partials");
  m.def("kernel_info", &kv12s_sm120::kernel_info, "Query compiled SM120 CUDA kernel registers/spills/smem/occupancy");
}

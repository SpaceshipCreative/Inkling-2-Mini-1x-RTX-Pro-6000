// Shared packed KV (inkling_kv12s / kv8m / kv8k4v) inline device unpacker for inkling_attn.
// Reconstructs eight BF16 words (uint4) from:
//   kv_mode=0 (kv12s):  exact lossless 12-bit SM/EX/ESC/OFF/staging/overflow planes
//   kv_mode=1 (kv8m):   per-32 UE8M0 MXFP8 (FP8 E4M3 data + UE8M0 scale) for K & V
//   kv_mode=2 (kv8k4v): K = per-32 UE8M0 MXFP8, V = per-32 asymmetric uint4 + (bf16 scale, bf16 min)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace inkling_attn {

struct PackedKVView {
  const uint8_t* sm;
  const uint8_t* ex;
  const int* esc;
  const int* off;
  const int* overflow_ref;
  const int* flags;
  const uint16_t* staging;
  const uint16_t* overflow;
  long long packed_stride;
  int kv_heads;
  int stage_slots;
  int overflow_slots;
  int num_pages;
  int kv_mode;  // 0=kv12s, 1=kv8m, 2=kv8k4v
};

__device__ __forceinline__ uint32_t decode2_e4m3_ue8m0(uint16_t fp8x2, float scale) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(fp8x2));
  const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
  const float2 f = __half22float2(hh);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * scale, f.y * scale);
  return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ uint4 decode8_mxfp8(uint2 fp8_8, uint8_t ue8m0_sf) {
  const float scale = (ue8m0_sf == 0u) ? 0.f : __uint_as_float(static_cast<uint32_t>(ue8m0_sf) << 23);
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

// Fast-path variant when page metadata (start, flag, ref) has already been loaded CTA-uniformly once per page.
__device__ __forceinline__ uint4 unpack_kv12s_vec8_hoisted(const PackedKVView& p, long long start, int flag,
                                                           int ref, int kind, int head, int row, int dim, bool valid) {
  constexpr int kDim = 128;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  if (!valid || flag <= 0) return zero;
  const int element = ((kind * 128 + row) * p.kv_heads + head) * kDim + dim;
  if (flag >= 2) {
    const int slot = flag >> 8;
    const int count = (flag & 255) - 1;
    if (slot >= p.stage_slots || row >= count || count > 128) return zero;
    const auto* src = p.staging + static_cast<long long>(slot) * 2 * 128 * p.kv_heads * kDim;
    return *reinterpret_cast<const uint4*>(src + element);
  }
  if (p.kv_mode == 1) {
    const uint2 fp8_8 = __ldg(reinterpret_cast<const uint2*>(p.sm + start + element));
    const int sf_off = ((kind * 128 + row) * p.kv_heads + head) * 4 + (dim >> 5);
    const uint8_t sf = __ldg(p.ex + start + sf_off);
    return decode8_mxfp8(fp8_8, sf);
  }
  if (p.kv_mode == 2) {
    if (kind == 0) {
      const int k_el = (row * p.kv_heads + head) * kDim + dim;
      const uint2 fp8_8 = *reinterpret_cast<const uint2*>(p.sm + start + k_el);
      const int sf_off = (row * p.kv_heads + head) * 4 + (dim >> 5);
      const uint8_t sf = p.ex[start + sf_off];
      return decode8_mxfp8(fp8_8, sf);
    } else {
      const long long v_data_base = static_cast<long long>(128) * p.kv_heads * kDim;
      const long long v_sf_base = static_cast<long long>(128) * p.kv_heads * 4;
      const int v_el = (row * p.kv_heads + head) * 64 + (dim >> 1);
      const uint32_t nibs = *reinterpret_cast<const uint32_t*>(p.sm + start + v_data_base + v_el);
      const int sm_off = (row * p.kv_heads + head) * 16 + (dim >> 5) * 4;
      const uint32_t sm_bf16 = *reinterpret_cast<const uint32_t*>(p.ex + start + v_sf_base + sm_off);
      return decode8_u4_asym(nibs, sm_bf16);
    }
  }
  if (ref) {
    if (ref < 0 || ref > p.overflow_slots) return zero;
    const auto* src = p.overflow + static_cast<long long>(ref - 1) * 128 * kDim;
    return *reinterpret_cast<const uint4*>(src + row * kDim + dim);
  }
  const auto sm = *reinterpret_cast<const uint2*>(p.sm + start + element);
  const uint32_t ex = *reinterpret_cast<const uint32_t*>(p.ex + start + element / 2);
  uint32_t words[4] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t bits = ((i < 4 ? sm.x : sm.y) >> (8 * (i & 3))) & 255;
    const uint32_t code = (ex >> (4 * i)) & 15;
    const uint32_t exponent = code == 15 ? 0 : code + 116;
    const uint32_t word = ((bits & 128) << 8) | (exponent << 7) | (bits & 127);
    words[i / 2] |= word << (16 * (i & 1));
  }
  if (((ex & (ex >> 1) & (ex >> 2) & (ex >> 3)) & 0x11111111u) != 0) {
    const int lane = head * 2 + kind;
    const int* offsets = p.off + start / sizeof(int) + lane * 5 + row / 32;
    const int* entries = p.esc + start / sizeof(int) + lane * 64;
    const int begin = offsets[0], end = offsets[1];
    const int limit = begin >= 0 && end >= begin && end <= 64 ? end : begin;
    for (int i = begin; i < limit; ++i) {
      const unsigned entry = entries[i];
      const int column = (entry >> 16) & 127;
      if (((entry >> 23) & 127) == row && column >= dim && column < dim + 8) {
        const int index = column - dim, shift = (index & 1) * 16;
        words[index / 2] = (words[index / 2] & ~(0xffffu << shift)) | ((entry & 0xffffu) << shift);
      }
    }
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

// Eight BF16 words for one vector at (page, kind [0=K, 1=V], head, row [0..127], dim [0,8..120]).
__device__ __forceinline__ uint4 unpack_kv12s_vec8(const PackedKVView& p, int page, int kind,
                                                   int head, int row, int dim, bool valid) {
  if (!valid || page <= 0 || page >= p.num_pages) return make_uint4(0, 0, 0, 0);
  const long long start = static_cast<long long>(page) * p.packed_stride;
  if (p.kv_mode == 3) {
    const int element = ((kind * 128 + row) * p.kv_heads + head) * 128 + dim;
    const uint2 fp8_8 = __ldg(reinterpret_cast<const uint2*>(p.sm + start + element));
    const int sf_off = ((kind * 128 + row) * p.kv_heads + head) * 4 + (dim >> 5);
    const uint8_t sf = __ldg(p.ex + start + sf_off);
    return decode8_mxfp8(fp8_8, sf);
  }
  const int flag = p.flags[start / sizeof(int)];
  const int ref = (flag == 1 && p.kv_mode == 0) ? p.overflow_ref[start / sizeof(int) + head * 2 + kind] : 0;
  return unpack_kv12s_vec8_hoisted(p, start, flag, ref, kind, head, row, dim, true);
}

}  // namespace inkling_attn

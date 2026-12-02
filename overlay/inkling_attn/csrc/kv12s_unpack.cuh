// Shared 12-bit packed KV (inkling_kv12s) inline device unpacker for inkling_attn.
// Reconstructs eight exact BF16 words (uint4) from the SM/EX/ESC/OFF/staging/overflow planes.
#pragma once

#include <cuda_bf16.h>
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
};

// Eight BF16 words for one vector at (page, kind [0=K, 1=V], head, row [0..127], dim [0,8..120]). No FP conversion.
__device__ __forceinline__ uint4 unpack_kv12s_vec8(const PackedKVView& p, int page, int kind,
                                                   int head, int row, int dim, bool valid) {
  constexpr int kDim = 128;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  if (!valid || page <= 0 || page >= p.num_pages) return zero;
  const long long start = static_cast<long long>(page) * p.packed_stride;
  const int flag = p.flags[start / sizeof(int)];
  if (flag <= 0) return zero;
  const int element = ((kind * 128 + row) * p.kv_heads + head) * kDim + dim;
  if (flag >= 2) {
    // The low byte stores valid rows plus one. The high bits store the slot.
    const int slot = flag >> 8;
    const int count = (flag & 255) - 1;
    if (slot >= p.stage_slots || row >= count || count > 128) return zero;
    const auto* src = p.staging + static_cast<long long>(slot) * 2 * 128 * p.kv_heads * kDim;
    return *reinterpret_cast<const uint4*>(src + element);
  }
  const int lane = head * 2 + kind;
  const int ref = p.overflow_ref[start / sizeof(int) + lane];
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

}  // namespace inkling_attn

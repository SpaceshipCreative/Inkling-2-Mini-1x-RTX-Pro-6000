// inkling_attn: PyTorch binding of the prefill attention kernel (attn_kernel.cuh).
//
// fwd(q, k_cache, v_cache, page_table, cu_seqlens_q, seqused_k, r, proj, out, lse, softmax_scale, window_left)
//   q        [T, H, 128] bf16 (last dim contiguous)
//   k_cache  [pages, page_size, H_kv, 128] bf16, v_cache the same (any strides of the first three dims)
//   page_table [B, max_pages] int32, cu_seqlens_q [n_req + 1] int32, seqused_k [>= n_req] int32
//   r        [T, H, 16] bf16, proj [16, rel_extent] bf16 contiguous
//   out      [T, H, 128] fp32 (written for the rows cu_seqlens_q covers), lse [H, T] fp32 (same rows)
//   window_left < 0: global (causal) layer; >= 0: sliding window [p - window_left, p]
// No allocation, no host sync: the launch goes to PyTorch's current stream and is CUDA-graph capturable.
// Rows of q past cu_seqlens_q[-1] are left untouched, as FA4 leaves them.
// w8_from_keys > 0 (global layers, warps 4, BF16 or packed KV): requests with a prefix of >= w8_from_keys keys run
// on 8 warps (BM 128), the others on 4, in two launches whose CTAs pick their requests on the device (no host sync,
// CUDA-graph capturable). Both variants compute every row bit-identically.
#include <torch/extension.h>
#include <pybind11/stl.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_kernel.cuh"
#include "attn_mxfp8.cuh"

namespace {

using inkling_attn::Params;

bool aligned(const void* p, size_t n) { return reinterpret_cast<uintptr_t>(p) % n == 0; }

inkling_attn::PackedKVView parse_packed_kv(const std::vector<torch::Tensor>& planes, const torch::Device& dev) {
  if (planes.size() == 2) {
    // Direct page-major MXFP8 SWA (kv_mode = 3): [fp8 (pages, 2, 128, H, 128) u8, sf (pages, 2, 128, H, 4) u8]
    const auto& sm = planes[0];
    const auto& ex = planes[1];
    TORCH_CHECK(sm.device() == dev && ex.device() == dev && sm.scalar_type() == at::kByte && ex.scalar_type() == at::kByte,
                "inkling_attn: invalid MXFP8 SWA device or dtype");
    TORCH_CHECK(sm.dim() == 5 && sm.size(1) == 2 && sm.size(2) == 128 && sm.size(4) == 128 &&
                    ex.dim() == 5 && ex.size(0) == sm.size(0) && ex.size(1) == 2 && ex.size(2) == 128 &&
                    ex.size(3) == sm.size(3) && ex.size(4) == 4 &&
                    sm.select(0, 0).is_contiguous() && ex.select(0, 0).is_contiguous() &&
                    sm.stride(0) == ex.stride(0) &&
                    aligned(sm.data_ptr(), 16) && aligned(ex.data_ptr(), 4) && sm.stride(0) % 16 == 0,
                "inkling_attn: invalid MXFP8 SWA layout, alignment or page stride");
    inkling_attn::PackedKVView pv{};
    pv.sm = sm.data_ptr<uint8_t>();
    pv.ex = ex.data_ptr<uint8_t>();
    pv.packed_stride = sm.stride(0);
    pv.kv_heads = static_cast<int>(sm.size(3));
    pv.num_pages = static_cast<int>(sm.size(0));
    pv.kv_mode = 3;
    return pv;
  }
  TORCH_CHECK(planes.size() == 8, "inkling_attn: invalid packed KV cache");
  const auto& sm = planes[0];
  const auto& ex = planes[1];
  int kv_mode = 0;
  int64_t num_pages = sm.size(0);
  int64_t hkv = 0;
  if (sm.dim() == 5 && sm.size(1) == 2 && sm.size(2) == 128 && sm.size(4) == 128) {
    hkv = sm.size(3);
    if (ex.dim() == 5 && ex.size(4) == 4) {
      kv_mode = 1;  // kv8m (per-32 MXFP8 K & V)
    } else {
      kv_mode = 0;  // kv12s (lossless 12-bit)
    }
  } else if (sm.dim() == 4 && sm.size(1) == 128 && sm.size(3) == 192) {
    hkv = sm.size(2);
    kv_mode = 2;  // kv8k4v (K=MXFP8, V=asymmetric per-32 uint4)
  } else {
    TORCH_CHECK(false, "inkling_attn: invalid packed SM plane");
  }
  TORCH_CHECK(num_pages > 0 && num_pages < (int64_t(1) << 31) && hkv > 0,
              "inkling_attn: invalid packed KV page count or heads");
  std::vector<int64_t> inner_shapes[8];
  if (kv_mode == 0) {
    inner_shapes[0] = {2, 128, hkv, 128};
    inner_shapes[1] = {2, 128, hkv, 64};
    inner_shapes[2] = {hkv, 2, 64};
    inner_shapes[3] = {hkv, 2, 5};
  } else if (kv_mode == 1) {
    inner_shapes[0] = {2, 128, hkv, 128};
    inner_shapes[1] = {2, 128, hkv, 4};
    inner_shapes[2] = {1};
    inner_shapes[3] = {1};
  } else {
    inner_shapes[0] = {128, hkv, 192};
    inner_shapes[1] = {128, hkv, 20};
    inner_shapes[2] = {1};
    inner_shapes[3] = {1};
  }
  inner_shapes[4] = {hkv, 2};
  inner_shapes[5] = {1};
  inner_shapes[6] = {2, 128, hkv, 128};
  inner_shapes[7] = {128, 128};
  for (int i = 0; i < 8; ++i) {
    const auto& plane = planes[i];
    const auto dtype = i < 2 ? at::kByte : i < 6 ? at::kInt : at::kShort;
    TORCH_CHECK(plane.device() == dev && plane.scalar_type() == dtype && plane.dim() > 0 &&
                    plane.sizes().slice(1) == at::IntArrayRef(inner_shapes[i]),
                "inkling_attn: invalid packed KV device, dtype or shape");
    if (i < 6) {
      TORCH_CHECK(plane.size(0) == num_pages && plane.select(0, 0).is_contiguous() &&
                      plane.stride(0) * plane.element_size() == planes[0].stride(0),
                  "inkling_attn: packed planes must share a page stride");
    } else {
      TORCH_CHECK(plane.is_contiguous() && plane.size(0) < (int64_t(1) << 31),
                  "inkling_attn: invalid packed side arena layout");
    }
  }
  inkling_attn::PackedKVView pv{};
  pv.sm = planes[0].data_ptr<uint8_t>();
  pv.ex = planes[1].data_ptr<uint8_t>();
  pv.esc = planes[2].data_ptr<int>();
  pv.off = planes[3].data_ptr<int>();
  pv.overflow_ref = planes[4].data_ptr<int>();
  pv.flags = planes[5].data_ptr<int>();
  pv.staging = reinterpret_cast<const uint16_t*>(planes[6].data_ptr<int16_t>());
  pv.overflow = reinterpret_cast<const uint16_t*>(planes[7].data_ptr<int16_t>());
  pv.packed_stride = planes[0].stride(0);
  pv.kv_heads = static_cast<int>(hkv);
  pv.stage_slots = static_cast<int>(planes[6].size(0));
  pv.overflow_slots = static_cast<int>(planes[7].size(0));
  pv.num_pages = static_cast<int>(num_pages);
  pv.kv_mode = kv_mode;
  return pv;
}

void pack_proj_only(const torch::Tensor& proj, const torch::Tensor& projp_buf) {
  TORCH_CHECK(proj.is_cuda() && proj.scalar_type() == at::kBFloat16 && proj.dim() == 2 &&
                  proj.size(0) == inkling_attn::kDRel && proj.is_contiguous() && proj.size(1) > 0,
              "inkling_attn: proj must be a contiguous CUDA bf16 [16, rel_extent]");
  TORCH_CHECK(projp_buf.is_cuda() && projp_buf.device() == proj.device() && projp_buf.scalar_type() == at::kBFloat16 &&
                  projp_buf.is_contiguous() && projp_buf.numel() == (proj.size(1) + 1) * inkling_attn::kDRel &&
                  aligned(projp_buf.data_ptr(), 16),
              "inkling_attn: projp buffer must be a contiguous 16-byte aligned bf16 [(rel_extent + 1) * 16]");
  const c10::cuda::CUDAGuard guard(proj.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int n = static_cast<int>(projp_buf.numel());
  inkling_attn::pack_proj<<<(n + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(projp_buf.data_ptr()),
      static_cast<int>(proj.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Gated launches: the kernel writes y only for rows < cu_q[n_req]; the rows after it (bucket padding of a captured
// prefill graph) are zeroed here on the device, so a smaller replay never leaves an earlier replay's rows in y.
__global__ void zero_tail_rows(__nv_bfloat16* y, long long y_st, int cols, const int* cu_q, int n_req, int rows) {
  const int end = cu_q[n_req];
  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    if (r < end) continue;
    for (int c = threadIdx.x * 8; c < cols; c += blockDim.x * 8)
      *reinterpret_cast<uint4*>(y + r * y_st + c) = make_uint4(0, 0, 0, 0);
  }
}

template <bool kLocal, bool kPacked, int kW, bool kPackedKV, bool kGate = false>
void launch_w(const Params& p, dim3 blocks, cudaStream_t stream) {
  constexpr bool kSwaFP8 = (kLocal && kPackedKV);
  constexpr int smem = inkling_attn::tstage_bytes(kW, kSwaFP8);
  static bool configured[256] = {};  // per instantiation and device (the attribute is per context)
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  TORCH_CHECK(dev >= 0 && dev < 256, "inkling_attn: device index out of range");
  if (!configured[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(inkling_attn::prefill_fwd<kLocal, kPacked, kW, kPackedKV, kGate>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured[dev] = true;
  }
  inkling_attn::prefill_fwd<kLocal, kPacked, kW, kPackedKV, kGate><<<blocks, kW * 32, smem, stream>>>(p);
}

template <bool kLocal, bool kPacked, bool kPackedKV = false, bool kGate = false>
void launch(const Params& p, dim3 blocks, int64_t warps, cudaStream_t stream) {
  if (warps == 8) launch_w<kLocal, kPacked, 8, kPackedKV, kGate>(p, blocks, stream);
  else launch_w<kLocal, kPacked, 4, kPackedKV, kGate>(p, blocks, stream);
}

// global layers: one launch, or the 8-warp (long prefixes) + 4-warp (the rest) pair.
// w8_from_keys == 1 (SM120 / 188-SM mode): static single-launch dispatch on query rows
// (8 warps for total_q >= 1536, 4 warps below so <=1024-token chunks avoid 1-wave stragglers).
template <bool kPacked, bool kPackedKV, bool kGate = false>
void launch_global(const Params& p, dim3 blocks, int64_t warps, int64_t w8_from_keys, int64_t grid8,
                   cudaStream_t stream) {
  if (warps != 4 || w8_from_keys <= 0) {
    launch<false, kPacked, kPackedKV, kGate>(p, blocks, warps, stream);
    return;
  }
  if (w8_from_keys == 1) {
    if (p.total_q >= 1536) {
      launch<false, kPacked, kPackedKV, kGate>(p, dim3(static_cast<unsigned>(grid8)), 8, stream);
    } else {
      launch<false, kPacked, kPackedKV, kGate>(p, blocks, 4, stream);
    }
    return;
  }
  Params p8 = p;  // long-prefix requests first on 8 warps (half the K/V traffic per FLOP)
  p8.sel_mode = 2;
  p8.sel_keys = static_cast<int>(w8_from_keys);
  launch<false, kPacked, kPackedKV, kGate>(p8, dim3(static_cast<unsigned>(grid8)), 8, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  Params p4 = p;
  p4.sel_mode = 1;
  p4.sel_keys = static_cast<int>(w8_from_keys);
  launch<false, kPacked, kPackedKV, kGate>(p4, blocks, 4, stream);
}

void fwd(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& page_table,
         const torch::Tensor& cu_q, const torch::Tensor& seq_k, const torch::Tensor& r, const torch::Tensor& proj,
         const torch::Tensor& out, const torch::Tensor& lse, double scale, int64_t window_left,
         const c10::optional<torch::Tensor>& projp_buf, int64_t warps,
         const c10::optional<std::vector<torch::Tensor>>& packed_kv, int64_t w8_from_keys,
         const c10::optional<torch::Tensor>& gate, const c10::optional<torch::Tensor>& sinks,
         const c10::optional<torch::Tensor>& y, bool zero_tail, bool projp_ready) {
  TORCH_CHECK(warps == 4 || warps == 8, "inkling_attn: warps must be 4 or 8");
  TORCH_CHECK(w8_from_keys >= 0 && w8_from_keys < (int64_t(1) << 31), "inkling_attn: w8_from_keys out of range");
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(2) == inkling_attn::kD &&
                  q.stride(2) == 1,
              "inkling_attn: q must be CUDA bf16 [T, H, 128] with a contiguous last dim");
  const int64_t T = q.size(0), H = q.size(1);
  int64_t page_size, hkv, num_pages;
  if (packed_kv) {
    TORCH_CHECK((window_left < 0 && packed_kv->size() == 8) || (window_left >= 0 && packed_kv->size() == 2),
                "inkling_attn: invalid packed KV cache");
    const auto& sm = (*packed_kv)[0];
    if (sm.dim() == 5 && sm.size(1) == 2 && sm.size(2) == 128 && sm.size(4) == 128) {
      hkv = sm.size(3);
    } else if (sm.dim() == 4 && sm.size(1) == 128 && sm.size(3) == 192) {
      hkv = sm.size(2);
    } else {
      TORCH_CHECK(false, "inkling_attn: invalid packed SM plane");
    }
    num_pages = sm.size(0);
    page_size = 128;
  } else {
    for (const auto* c : {&k, &v}) {
      TORCH_CHECK(c->is_cuda() && c->scalar_type() == at::kBFloat16 && c->dim() == 4 && c->size(3) == inkling_attn::kD &&
                      c->stride(3) == 1,
                  "inkling_attn: k/v cache must be CUDA bf16 [pages, page_size, H_kv, 128] with a contiguous last dim");
      TORCH_CHECK(c->stride(0) % 8 == 0 && c->stride(1) % 8 == 0 && c->stride(2) % 8 == 0 && aligned(c->data_ptr(), 16),
                  "inkling_attn: k/v cache rows must be 16-byte aligned");
    }
    TORCH_CHECK(k.sizes() == v.sizes(), "inkling_attn: k and v caches differ in shape");
    page_size = k.size(1);
    hkv = k.size(2);
    num_pages = k.size(0);
    TORCH_CHECK(page_size > 0 && page_size % inkling_attn::kBN == 0, "inkling_attn: page size must be a positive multiple of 64");
  }
  TORCH_CHECK(H > 0, "inkling_attn: no heads");
  TORCH_CHECK(hkv > 0 && H % hkv == 0, "inkling_attn: q heads must be a multiple of kv heads");
  TORCH_CHECK(q.stride(0) % 2 == 0 && q.stride(1) % 2 == 0 && aligned(q.data_ptr(), 4), "inkling_attn: q alignment");
  TORCH_CHECK(page_table.is_cuda() && page_table.scalar_type() == at::kInt && page_table.dim() == 2 &&
                  page_table.stride(1) == 1,
              "inkling_attn: page_table must be CUDA int32 [B, max_pages] with a contiguous last dim");
  TORCH_CHECK(cu_q.is_cuda() && cu_q.scalar_type() == at::kInt && cu_q.dim() == 1 && cu_q.is_contiguous() &&
                  cu_q.numel() >= 1,
              "inkling_attn: cu_seqlens_q must be a contiguous CUDA int32 vector");
  const int64_t n_req = cu_q.numel() - 1;
  TORCH_CHECK(seq_k.is_cuda() && seq_k.scalar_type() == at::kInt && seq_k.dim() == 1 && seq_k.is_contiguous() &&
                  seq_k.numel() >= n_req,
              "inkling_attn: seqused_k must be a contiguous CUDA int32 vector with one entry a request");
  TORCH_CHECK(page_table.size(0) >= n_req, "inkling_attn: page_table has fewer rows than requests");
  TORCH_CHECK(num_pages > 0 && num_pages < (int64_t(1) << 31) &&
                  page_table.size(1) * page_size < (int64_t(1) << 31),
              "inkling_attn: invalid KV cache or page table size");
  TORCH_CHECK(r.is_cuda() && r.scalar_type() == at::kBFloat16 && r.dim() == 3 && r.size(0) == T && r.size(1) == H &&
                  r.size(2) == inkling_attn::kDRel && r.stride(2) == 1,
              "inkling_attn: r must be CUDA bf16 [T, H, 16] with a contiguous last dim");
  TORCH_CHECK(r.stride(0) % 2 == 0 && r.stride(1) % 2 == 0 && aligned(r.data_ptr(), 4), "inkling_attn: r alignment");
  TORCH_CHECK(proj.is_cuda() && proj.scalar_type() == at::kBFloat16 && proj.dim() == 2 &&
                  proj.size(0) == inkling_attn::kDRel && proj.is_contiguous() && proj.size(1) > 0,
              "inkling_attn: proj must be a contiguous CUDA bf16 [16, rel_extent]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.dim() == 3 && out.size(0) == T &&
                  out.size(1) == H && out.size(2) == inkling_attn::kD && out.stride(2) == 1,
              "inkling_attn: out must be CUDA fp32 [T, H, 128] with a contiguous last dim");
  TORCH_CHECK(out.stride(0) % 2 == 0 && out.stride(1) % 2 == 0 && aligned(out.data_ptr(), 8),
              "inkling_attn: out alignment");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.dim() == 2 && lse.size(0) == H &&
                  lse.size(1) == T && lse.stride(1) == 1,
              "inkling_attn: lse must be CUDA fp32 [H, T] with a contiguous last dim");
  for (const auto* t : {&k, &v, &page_table, &cu_q, &seq_k, &r, &proj, &out, &lse})
    TORCH_CHECK(t->device() == q.device(), "inkling_attn: all tensors must be on q's device");
  TORCH_CHECK(T < (int64_t(1) << 30) && n_req < (int64_t(1) << 20), "inkling_attn: too many rows");
  if (T == 0 || (n_req == 0 && !y.has_value())) return;  // gated with no requests: y is cleared after validation

  Params p{};
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.q_st = q.stride(0);
  p.q_sh = q.stride(1);
  if (packed_kv) {
    const auto pv = parse_packed_kv(*packed_kv, q.device());
    p.sm = pv.sm;
    p.ex = pv.ex;
    p.esc = pv.esc;
    p.off = pv.off;
    p.overflow_ref = pv.overflow_ref;
    p.flags = pv.flags;
    p.staging = pv.staging;
    p.overflow = pv.overflow;
    p.packed_stride = pv.packed_stride;
    p.kv_heads = pv.kv_heads;
    p.stage_slots = pv.stage_slots;
    p.overflow_slots = pv.overflow_slots;
    p.kv_mode = pv.kv_mode;
  } else {
    p.k = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
    p.k_sp = k.stride(0);
    p.k_ss = k.stride(1);
    p.k_sh = k.stride(2);
    p.v = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
    p.v_sp = v.stride(0);
    p.v_ss = v.stride(1);
    p.v_sh = v.stride(2);
  }
  p.page_table = page_table.data_ptr<int>();
  p.pt_s = page_table.stride(0);
  p.cu_q = cu_q.data_ptr<int>();
  p.seq_k = seq_k.data_ptr<int>();
  p.n_req = static_cast<int>(n_req);
  p.r = reinterpret_cast<const __nv_bfloat16*>(r.data_ptr());
  p.r_st = r.stride(0);
  p.r_sh = r.stride(1);
  p.proj = reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr());
  p.rel_extent = static_cast<int>(proj.size(1));
  p.out = out.data_ptr<float>();
  p.o_st = out.stride(0);
  p.o_sh = out.stride(1);
  p.lse = lse.data_ptr<float>();
  p.lse_sh = lse.stride(0);
  p.heads = static_cast<int>(H);
  p.group = static_cast<int>(H / hkv);
  p.page_size = static_cast<int>(page_size);
  p.total_q = static_cast<int>(T);
  p.pt_cols = static_cast<int>(page_table.size(1));
  p.num_pages = static_cast<int>(num_pages);
  p.scale = static_cast<float>(scale);
  p.window_left = static_cast<int>(window_left);
  p.sel_mode = 0;
  p.sel_keys = 0;
  const bool gated = gate.has_value();
  TORCH_CHECK(gated == sinks.has_value() && gated == y.has_value(), "inkling_attn: gate, sinks and y go together");
  if (gated) {
    const auto& g = *gate;
    const auto& sk = *sinks;
    const auto& yy = *y;
    TORCH_CHECK(g.is_cuda() && g.device() == q.device() && g.scalar_type() == at::kBFloat16 && g.dim() == 2 &&
                    g.size(0) >= T && g.size(1) == H * inkling_attn::kD && g.stride(1) == 1 && g.stride(0) % 8 == 0 &&
                    aligned(g.data_ptr(), 16),
                "inkling_attn: gate must be CUDA bf16 [>= T, H * 128], contiguous last dim, 16-byte aligned rows");
    TORCH_CHECK(sk.is_cuda() && sk.device() == q.device() && sk.scalar_type() == at::kBFloat16 && sk.dim() == 2 &&
                    sk.size(0) >= T && sk.size(1) == H && sk.stride(1) == 1,
                "inkling_attn: sinks must be CUDA bf16 [>= T, H] with a contiguous last dim");
    TORCH_CHECK(yy.is_cuda() && yy.device() == q.device() && yy.scalar_type() == at::kBFloat16 && yy.dim() == 2 &&
                    yy.size(0) == T && yy.size(1) == H * inkling_attn::kD && yy.is_contiguous() &&
                    aligned(yy.data_ptr(), 16),
                "inkling_attn: y must be a contiguous CUDA bf16 [T, H * 128]");
    {  // y is written by many CTAs: it must not overlap anything the kernel reads or writes
      const auto y0 = reinterpret_cast<uintptr_t>(yy.data_ptr()), y1 = y0 + yy.numel() * 2;
      for (const auto* t : {&q, &k, &v, &r, &proj, &out, &lse, &g, &sk}) {
        const auto t0 = reinterpret_cast<uintptr_t>(t->data_ptr());
        const auto t1 = t0 + (t->numel() ? (t->storage().nbytes() - t->storage_offset() * t->element_size()) : 0);
        TORCH_CHECK(y1 <= t0 || t1 <= y0, "inkling_attn: y overlaps an input or output buffer");
      }
    }
    if (n_req == 0) {  // no request rows: all of y is tail
      if (zero_tail) yy.zero_();
      return;
    }
    p.gate = reinterpret_cast<const __nv_bfloat16*>(g.data_ptr());
    p.g_st = g.stride(0);
    p.sink = reinterpret_cast<const __nv_bfloat16*>(sk.data_ptr());
    p.s_st = sk.stride(0);
    p.y = reinterpret_cast<__nv_bfloat16*>(yy.data_ptr());
    p.y_st = yy.stride(0);
  }

  const int64_t bm = 16 * warps;
  const int64_t tiles = (T + bm - 1) / bm + n_req;
  const int64_t grid = tiles * H;
  TORCH_CHECK(grid < (int64_t(1) << 31), "inkling_attn: grid too large");
  const int64_t grid8 = ((T + 127) / 128 + n_req) * H;
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(window_left < 0 || proj.size(1) == window_left + 1,
              "inkling_attn: sliding-window layers need rel_extent == window + 1");
  const bool packed = projp_buf.has_value();
  if (packed) {
    const auto& pb = *projp_buf;
    TORCH_CHECK(pb.is_cuda() && pb.device() == q.device() && pb.scalar_type() == at::kBFloat16 && pb.is_contiguous() &&
                    pb.numel() == (proj.size(1) + 1) * inkling_attn::kDRel && aligned(pb.data_ptr(), 16),
                "inkling_attn: projp buffer must be a contiguous 16-byte aligned bf16 [(rel_extent + 1) * 16]");
    const auto pb0 = reinterpret_cast<uintptr_t>(pb.data_ptr()), pb1 = pb0 + pb.numel() * 2;
    const auto pr0 = reinterpret_cast<uintptr_t>(proj.data_ptr()), pr1 = pr0 + proj.numel() * 2;
    TORCH_CHECK(pb1 <= pr0 || pr1 <= pb0, "inkling_attn: projp buffer overlaps proj");
    p.projp = reinterpret_cast<const __nv_bfloat16*>(pb.data_ptr());
    if (!projp_ready) {
      const int n = static_cast<int>(pb.numel());
      inkling_attn::pack_proj<<<(n + 255) / 256, 256, 0, stream>>>(p.proj, reinterpret_cast<__nv_bfloat16*>(pb.data_ptr()),
                                                                   p.rel_extent);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  const dim3 blocks(static_cast<unsigned>(grid));
  if (gated && zero_tail) {  // zero_tail=false: a second launch into the same y (it must not clear the first's rows)
    const int zb = static_cast<int>(std::min<int64_t>(T, 1024));
    zero_tail_rows<<<zb, 128, 0, stream>>>(p.y, p.y_st, static_cast<int>(H * inkling_attn::kD), p.cu_q,
                                            static_cast<int>(n_req), static_cast<int>(T));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  auto swa_w8_min_q_for_dev = [](int dev_idx) -> int {
    // SM120 mode (w8_from_keys == 1): 8-warp single-barrier double-buffered SWA beats 4-warp once grid8 fills
    // enough SM waves (> 4096 on 188-SM RTX PRO 6000; > 2048 on 82-SM RTX PRO 4500 where T=4096/5248 = 9.4/12 waves).
    static int swa_sms_cache[16] = {0};
    int sms = (dev_idx >= 0 && dev_idx < 16) ? swa_sms_cache[dev_idx] : 0;
    if (sms <= 0) {
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx));
      if (dev_idx >= 0 && dev_idx < 16) swa_sms_cache[dev_idx] = sms;
    }
    return (sms >= 128) ? 4096 : 2048;
  };
  if (packed_kv && window_left >= 0) {
    // Direct MXFP8 SWA prefill (kv_mode=3, local sliding window): 4-warp or 8-warp, gated or ungated.
    // With cp.async compact-FP8 staging, 8-warp 1-barrier beats 4-warp from T >= min_q (>= 4096 on 188 SMs, >= 2048 on 82 SMs).
    const bool use_swa_w8 = (warps == 4 && w8_from_keys == 1 && p.total_q >= swa_w8_min_q_for_dev(q.device().index()));
    const dim3 swa_blocks = use_swa_w8 ? dim3(static_cast<unsigned>(grid8)) : blocks;
    const int64_t swa_warps = use_swa_w8 ? 8 : warps;
    if (gated) {
      if (packed) launch<true, true, true, true>(p, swa_blocks, swa_warps, stream);
      else launch<true, false, true, true>(p, swa_blocks, swa_warps, stream);
    } else if (packed) launch<true, true, true, false>(p, swa_blocks, swa_warps, stream);
    else launch<true, false, true, false>(p, swa_blocks, swa_warps, stream);
  } else if (packed_kv) {
    if (gated) {
      if (packed) launch_global<true, true, true>(p, blocks, warps, w8_from_keys, grid8, stream);
      else launch_global<false, true, true>(p, blocks, warps, w8_from_keys, grid8, stream);
    } else if (packed) launch_global<true, true>(p, blocks, warps, w8_from_keys, grid8, stream);
    else launch_global<false, true>(p, blocks, warps, w8_from_keys, grid8, stream);
  } else if (window_left >= 0) {
    const bool use_swa_w8 = (warps == 4 && w8_from_keys == 1 && p.total_q > swa_w8_min_q_for_dev(q.device().index()));
    const dim3 swa_blocks = use_swa_w8 ? dim3(static_cast<unsigned>(grid8)) : blocks;
    const int64_t swa_warps = use_swa_w8 ? 8 : warps;
    if (gated) {
      if (packed) launch<true, true, false, true>(p, swa_blocks, swa_warps, stream);
      else launch<true, false, false, true>(p, swa_blocks, swa_warps, stream);
    } else if (packed) launch<true, true>(p, swa_blocks, swa_warps, stream);
    else launch<true, false>(p, swa_blocks, swa_warps, stream);
  } else {
    if (gated) {
      if (packed) launch_global<true, false, true>(p, blocks, warps, w8_from_keys, grid8, stream);
      else launch_global<false, false, true>(p, blocks, warps, w8_from_keys, grid8, stream);
    } else if (packed) launch_global<true, false>(p, blocks, warps, w8_from_keys, grid8, stream);
    else launch_global<false, false>(p, blocks, warps, w8_from_keys, grid8, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool kMXQK, bool kGate>
void launch_mx(const inkling_attn_mx::MxParams& p, int64_t T, int64_t n_req, int64_t H, cudaStream_t stream) {
  const int64_t extra = n_req > 0 ? n_req - 1 : 0;
  const dim3 blocks(static_cast<unsigned>(((T + 63) / 64 + extra) * H));
  inkling_attn_mx::prefill_fwd_mx<kMXQK, kGate, 4, 3, true><<<blocks, 128, 0, stream>>>(p);
}

void fwd_mx(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& page_table,
            const torch::Tensor& cu_q, const torch::Tensor& seq_k, const torch::Tensor& r, const torch::Tensor& proj,
            const torch::Tensor& out, const torch::Tensor& lse, double scale, const torch::Tensor& projp_buf,
            const torch::Tensor& v_fp8, const torch::Tensor& v_sf,
            const c10::optional<torch::Tensor>& k_fp8, const c10::optional<torch::Tensor>& k_sf,
            const c10::optional<torch::Tensor>& k_mean,
            const c10::optional<torch::Tensor>& gate, const c10::optional<torch::Tensor>& sinks,
            const c10::optional<torch::Tensor>& y, bool zero_tail, bool projp_ready,
            const c10::optional<torch::Tensor>& k_mean_ws) {
  const int64_t T = q.size(0), H = q.size(1);
  const int64_t num_pages = k.size(0), page_size = k.size(1), hkv = k.size(2);
  const int64_t n_req = cu_q.numel() - 1;
  const bool gated = gate.has_value();
  const bool mx_qk = k_fp8.has_value() && k_sf.has_value();
  const bool smooth_k = mx_qk && k_mean.has_value();
  if (T == 0 || (n_req == 0 && !gated)) return;
  if (gated && n_req == 0) {
    if (zero_tail) y->zero_();
    return;
  }

  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();

  if (!projp_ready) {
    const int n_proj = static_cast<int>(projp_buf.numel());
    inkling_attn::pack_proj<<<(n_proj + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(projp_buf.data_ptr()),
        static_cast<int>(proj.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const int max_v_blocks = static_cast<int>(std::min<int64_t>(num_pages * (page_size >> 5) * hkv, 3008));
  inkling_attn_mx::quantize_active_v_mxfp8<<<max_v_blocks, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()), v.stride(0), v.stride(1), v.stride(2),
      page_table.data_ptr<int>(), page_table.stride(0), cu_q.data_ptr<int>(), seq_k.data_ptr<int>(),
      static_cast<int>(n_req), static_cast<int>(page_table.size(1)), static_cast<int>(num_pages),
      static_cast<int>(page_size), static_cast<int>(hkv), v_fp8.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  float* k_mean_ptr = nullptr;
  if (mx_qk) {
    if (smooth_k) {
      TORCH_CHECK(k_mean->is_cuda() && k_mean->device() == q.device() && k_mean->scalar_type() == at::kFloat &&
                      k_mean->is_contiguous() && k_mean->numel() >= hkv * inkling_attn::kD &&
                      aligned(k_mean->data_ptr(), 16),
                  "inkling_attn: k_mean must be a 16-byte aligned CUDA fp32 [hkv, 128] buffer");
      k_mean_ptr = k_mean->data_ptr<float>();
      if (k_mean_ws.has_value() && k_mean_ws->is_cuda() && k_mean_ws->scalar_type() == at::kFloat &&
          k_mean_ws->is_contiguous() &&
          k_mean_ws->numel() >= inkling_attn_mx::kKMeanSplit * hkv * (inkling_attn::kD + 1)) {
        float* ws_ptr = k_mean_ws->data_ptr<float>();
        inkling_attn_mx::compute_k_mean_bf16_split<<<dim3(static_cast<unsigned>(hkv), inkling_attn_mx::kKMeanSplit),
                                                     128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), k.stride(1), k.stride(2),
            page_table.data_ptr<int>(), page_table.stride(0), cu_q.data_ptr<int>(), seq_k.data_ptr<int>(),
            static_cast<int>(n_req), static_cast<int>(page_table.size(1)), static_cast<int>(num_pages),
            static_cast<int>(page_size), static_cast<int>(hkv), ws_ptr);
        inkling_attn_mx::reduce_k_mean_split<<<static_cast<unsigned>(hkv), 128, 0, stream>>>(
            ws_ptr, static_cast<int>(hkv), k_mean_ptr);
      } else {
        inkling_attn_mx::compute_k_mean_bf16<<<static_cast<unsigned>(hkv), dim3(128, 4), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), k.stride(1), k.stride(2),
            page_table.data_ptr<int>(), page_table.stride(0), cu_q.data_ptr<int>(), seq_k.data_ptr<int>(),
            static_cast<int>(n_req), static_cast<int>(page_table.size(1)), static_cast<int>(num_pages),
            static_cast<int>(page_size), static_cast<int>(hkv), k_mean_ptr);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    const int max_k_blocks = static_cast<int>(std::min<int64_t>(num_pages * page_size * hkv, 3008));
    inkling_attn_mx::quantize_active_k_mxfp8<<<max_k_blocks, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), k.stride(1), k.stride(2),
        page_table.data_ptr<int>(), page_table.stride(0), cu_q.data_ptr<int>(), seq_k.data_ptr<int>(),
        static_cast<int>(n_req), static_cast<int>(page_table.size(1)), static_cast<int>(num_pages),
        static_cast<int>(page_size), static_cast<int>(hkv), k_mean_ptr,
        k_fp8->data_ptr<uint8_t>(), k_sf->data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  inkling_attn_mx::MxParams p{};
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.q_st = q.stride(0); p.q_sh = q.stride(1);
  p.k_bf16 = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  p.k_sp = k.stride(0); p.k_ss = k.stride(1); p.k_sh = k.stride(2);
  p.k_fp8 = mx_qk ? k_fp8->data_ptr<uint8_t>() : nullptr;
  p.k_sf = mx_qk ? k_sf->data_ptr<uint8_t>() : nullptr;
  p.k_mean = k_mean_ptr;
  p.v_fp8 = v_fp8.data_ptr<uint8_t>();
  p.v_sf = v_sf.data_ptr<uint8_t>();
  p.page_table = page_table.data_ptr<int>(); p.pt_s = page_table.stride(0);
  p.cu_q = cu_q.data_ptr<int>(); p.seq_k = seq_k.data_ptr<int>();
  p.n_req = static_cast<int>(n_req);
  p.r = reinterpret_cast<const __nv_bfloat16*>(r.data_ptr());
  p.r_st = r.stride(0); p.r_sh = r.stride(1);
  p.projp = reinterpret_cast<const __nv_bfloat16*>(projp_buf.data_ptr());
  p.rel_extent = static_cast<int>(proj.size(1));
  p.out = out.data_ptr<float>(); p.o_st = out.stride(0); p.o_sh = out.stride(1);
  p.lse = lse.data_ptr<float>(); p.lse_sh = lse.stride(0);
  p.heads = static_cast<int>(H); p.hkv = static_cast<int>(hkv); p.group = static_cast<int>(H / hkv);
  p.page_size = static_cast<int>(page_size); p.total_q = static_cast<int>(T);
  p.pt_cols = static_cast<int>(page_table.size(1)); p.num_pages = static_cast<int>(num_pages);
  p.scale = static_cast<float>(scale);

  if (gated) {
    p.gate = reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr()); p.g_st = gate->stride(0);
    p.sink = reinterpret_cast<const __nv_bfloat16*>(sinks->data_ptr()); p.s_st = sinks->stride(0);
    p.y = reinterpret_cast<__nv_bfloat16*>(y->data_ptr()); p.y_st = y->stride(0);
    if (zero_tail) {
      const int zb = static_cast<int>(std::min<int64_t>(T, 1024));
      zero_tail_rows<<<zb, 128, 0, stream>>>(p.y, p.y_st, static_cast<int>(H * inkling_attn::kD), p.cu_q,
                                              static_cast<int>(n_req), static_cast<int>(T));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  if (mx_qk) {
    if (gated) launch_mx<true, true>(p, T, n_req, H, stream);
    else launch_mx<true, false>(p, T, n_req, H, stream);
  } else {
    if (gated) launch_mx<false, true>(p, T, n_req, H, stream);
    else launch_mx<false, false>(p, T, n_req, H, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Direct kv12s -> MXFP8 prefill attention (skips BF16 V scratch round-trip completely;
// when mx_qk is active, skips BF16 K scratch round-trip completely too).
void fwd_mx_packed(const torch::Tensor& q, const std::vector<torch::Tensor>& packed_kv,
                   const torch::Tensor& ids, const torch::Tensor& ends, int64_t num_dst,
                   const c10::optional<torch::Tensor>& k_bf16, const torch::Tensor& local_page_table,
                   const torch::Tensor& cu_q, const torch::Tensor& seq_k, const torch::Tensor& r,
                   const torch::Tensor& proj, const torch::Tensor& out, const torch::Tensor& lse, double scale,
                   const torch::Tensor& projp_buf, const torch::Tensor& v_fp8, const torch::Tensor& v_sf,
                   const c10::optional<torch::Tensor>& k_fp8, const c10::optional<torch::Tensor>& k_sf,
                   const c10::optional<torch::Tensor>& k_mean,
                   const c10::optional<torch::Tensor>& gate, const c10::optional<torch::Tensor>& sinks,
                   const c10::optional<torch::Tensor>& y, bool zero_tail, bool projp_ready,
                   const c10::optional<torch::Tensor>& k_mean_ws) {
  const int64_t T = q.size(0), H = q.size(1);
  const int64_t n_req = cu_q.numel() - 1;
  const bool gated = gate.has_value();
  const bool mx_qk = k_fp8.has_value() && k_sf.has_value();
  const bool smooth_k = mx_qk && k_mean.has_value();
  if (T == 0 || (n_req == 0 && !gated)) return;
  if (gated && n_req == 0) {
    if (zero_tail) y->zero_();
    return;
  }

  const auto pv = parse_packed_kv(packed_kv, q.device());
  const int64_t hkv = pv.kv_heads;
  TORCH_CHECK(H > 0 && H % hkv == 0, "inkling_attn: q heads must be a multiple of kv heads");
  TORCH_CHECK(num_dst >= 0 && num_dst <= 65535 && num_dst <= ids.size(0) && num_dst <= ends.size(0) &&
                  num_dst <= v_fp8.size(0) && num_dst <= v_sf.size(0),
              "inkling_attn: invalid num_dst for fwd_mx_packed");
  TORCH_CHECK(ids.is_cuda() && ends.is_cuda() && ids.device() == q.device() && ends.device() == q.device() &&
                  ids.scalar_type() == at::kInt && ends.scalar_type() == at::kInt &&
                  ids.is_contiguous() && ends.is_contiguous(),
              "inkling_attn: ids/ends must be contiguous CUDA int32");
  if (!mx_qk) {
    TORCH_CHECK(k_bf16.has_value() && k_bf16->is_cuda() && k_bf16->device() == q.device() &&
                    k_bf16->scalar_type() == at::kBFloat16 && k_bf16->dim() == 4 &&
                    k_bf16->size(0) >= num_dst && k_bf16->size(1) == 128 && k_bf16->size(2) == hkv &&
                    k_bf16->size(3) == inkling_attn::kD && k_bf16->stride(3) == 1 &&
                    k_bf16->stride(0) % 8 == 0 && k_bf16->stride(1) % 8 == 0 && k_bf16->stride(2) % 8 == 0 &&
                    aligned(k_bf16->data_ptr(), 16),
                "inkling_attn: invalid k_bf16 scratch buffer for fwd_mx_packed");
  } else {
    TORCH_CHECK(k_fp8->size(0) >= num_dst && k_sf->size(0) >= num_dst,
                "inkling_attn: k_fp8/k_sf buffers too small for num_dst");
  }

  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();

  if (!projp_ready) {
    const int n_proj = static_cast<int>(projp_buf.numel());
    inkling_attn::pack_proj<<<(n_proj + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(projp_buf.data_ptr()),
        static_cast<int>(proj.size(1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  float* k_mean_ptr = nullptr;
  if (num_dst > 0) {
    // Page-grouped grid (4 chunks x kv_heads x num_dst) so all 32 CTAs of each page share L2/TLB metadata.
    const dim3 g_unpack(4u, static_cast<unsigned>(hkv), static_cast<unsigned>(num_dst));
    if (!mx_qk) {
      inkling_attn_mx::unpack_kv12s_kv_bf16_mxv<<<g_unpack, 128, 0, stream>>>(
          pv, ids.data_ptr<int>(), ends.data_ptr<int>(),
          reinterpret_cast<__nv_bfloat16*>(k_bf16->data_ptr()),
          k_bf16->stride(0), k_bf16->stride(1), k_bf16->stride(2),
          v_fp8.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      if (smooth_k) {
        TORCH_CHECK(k_mean->is_cuda() && k_mean->device() == q.device() && k_mean->scalar_type() == at::kFloat &&
                        k_mean->is_contiguous() && k_mean->numel() >= hkv * inkling_attn::kD &&
                        aligned(k_mean->data_ptr(), 16),
                    "inkling_attn: k_mean must be a 16-byte aligned CUDA fp32 [hkv, 128] buffer");
        k_mean_ptr = k_mean->data_ptr<float>();
        if (k_mean_ws.has_value() && k_mean_ws->is_cuda() && k_mean_ws->scalar_type() == at::kFloat &&
            k_mean_ws->is_contiguous() &&
            k_mean_ws->numel() >= inkling_attn_mx::kKMeanSplit * hkv * (inkling_attn::kD + 1)) {
          float* ws_ptr = k_mean_ws->data_ptr<float>();
          inkling_attn_mx::compute_k_mean_kv12s_split<<<dim3(static_cast<unsigned>(hkv), inkling_attn_mx::kKMeanSplit),
                                                        128, 0, stream>>>(
              pv, ids.data_ptr<int>(), ends.data_ptr<int>(), static_cast<int>(num_dst), ws_ptr);
          inkling_attn_mx::reduce_k_mean_split<<<static_cast<unsigned>(hkv), 128, 0, stream>>>(
              ws_ptr, static_cast<int>(hkv), k_mean_ptr);
        } else {
          inkling_attn_mx::compute_k_mean_kv12s<<<static_cast<unsigned>(hkv), 128, 0, stream>>>(
              pv, ids.data_ptr<int>(), ends.data_ptr<int>(), static_cast<int>(num_dst), k_mean_ptr);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      inkling_attn_mx::unpack_kv12s_kv_mxk_mxv<<<g_unpack, 128, 0, stream>>>(
          pv, ids.data_ptr<int>(), ends.data_ptr<int>(), k_mean_ptr,
          k_fp8->data_ptr<uint8_t>(), k_sf->data_ptr<uint8_t>(),
          v_fp8.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  inkling_attn_mx::MxParams p{};
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.q_st = q.stride(0); p.q_sh = q.stride(1);
  if (!mx_qk) {
    p.k_bf16 = reinterpret_cast<const __nv_bfloat16*>(k_bf16->data_ptr());
    p.k_sp = k_bf16->stride(0); p.k_ss = k_bf16->stride(1); p.k_sh = k_bf16->stride(2);
  }
  p.k_fp8 = mx_qk ? k_fp8->data_ptr<uint8_t>() : nullptr;
  p.k_sf = mx_qk ? k_sf->data_ptr<uint8_t>() : nullptr;
  p.k_mean = k_mean_ptr;
  p.v_fp8 = v_fp8.data_ptr<uint8_t>();
  p.v_sf = v_sf.data_ptr<uint8_t>();
  p.page_table = local_page_table.data_ptr<int>(); p.pt_s = local_page_table.stride(0);
  p.cu_q = cu_q.data_ptr<int>(); p.seq_k = seq_k.data_ptr<int>();
  p.n_req = static_cast<int>(n_req);
  p.r = reinterpret_cast<const __nv_bfloat16*>(r.data_ptr());
  p.r_st = r.stride(0); p.r_sh = r.stride(1);
  p.projp = reinterpret_cast<const __nv_bfloat16*>(projp_buf.data_ptr());
  p.rel_extent = static_cast<int>(proj.size(1));
  p.out = out.data_ptr<float>(); p.o_st = out.stride(0); p.o_sh = out.stride(1);
  p.lse = lse.data_ptr<float>(); p.lse_sh = lse.stride(0);
  p.heads = static_cast<int>(H); p.hkv = static_cast<int>(hkv); p.group = static_cast<int>(H / hkv);
  p.page_size = 128; p.total_q = static_cast<int>(T);
  p.pt_cols = static_cast<int>(local_page_table.size(1)); p.num_pages = static_cast<int>(num_dst);
  p.scale = static_cast<float>(scale);

  if (gated) {
    p.gate = reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr()); p.g_st = gate->stride(0);
    p.sink = reinterpret_cast<const __nv_bfloat16*>(sinks->data_ptr()); p.s_st = sinks->stride(0);
    p.y = reinterpret_cast<__nv_bfloat16*>(y->data_ptr()); p.y_st = y->stride(0);
    if (zero_tail) {
      const int zb = static_cast<int>(std::min<int64_t>(T, 1024));
      zero_tail_rows<<<zb, 128, 0, stream>>>(p.y, p.y_st, static_cast<int>(H * inkling_attn::kD), p.cu_q,
                                              static_cast<int>(n_req), static_cast<int>(T));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  if (mx_qk) {
    if (gated) launch_mx<true, true>(p, T, n_req, H, stream);
    else launch_mx<true, false>(p, T, n_req, H, stream);
  } else {
    if (gated) launch_mx<false, true>(p, T, n_req, H, stream);
    else launch_mx<false, false>(p, T, n_req, H, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_proj_only", &pack_proj_only, "Pre-pack rel_logits_proj [16, rel_extent] -> projp [(rel_extent + 1) * 16]",
        py::arg("proj"), py::arg("projp_buf"));
  m.def("fwd", &fwd, "Inkling-2-Mini prefill attention with the relative bias computed in-kernel",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("page_table"), py::arg("cu_q"), py::arg("seq_k"),
        py::arg("r"), py::arg("proj"), py::arg("out"), py::arg("lse"), py::arg("scale"), py::arg("window_left"),
        py::arg("projp_buf") = py::none(), py::arg("warps") = 4,
        py::arg("packed_kv") = py::none(), py::arg("w8_from_keys") = 0,
        py::arg("gate") = py::none(), py::arg("sinks") = py::none(), py::arg("y") = py::none(),
        py::arg("zero_tail") = true, py::arg("projp_ready") = false);
  m.def("fwd_mx", &fwd_mx, "SM120 native MXFP8 global prefill attention (2a: MXFP8-PV, 2b: MXFP8-QK+PV)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("page_table"), py::arg("cu_q"), py::arg("seq_k"),
        py::arg("r"), py::arg("proj"), py::arg("out"), py::arg("lse"), py::arg("scale"), py::arg("projp_buf"),
        py::arg("v_fp8"), py::arg("v_sf"), py::arg("k_fp8") = py::none(), py::arg("k_sf") = py::none(),
        py::arg("k_mean") = py::none(),
        py::arg("gate") = py::none(), py::arg("sinks") = py::none(), py::arg("y") = py::none(),
        py::arg("zero_tail") = true, py::arg("projp_ready") = false, py::arg("k_mean_ws") = py::none());
  m.def("fwd_mx_packed", &fwd_mx_packed,
        "SM120 direct kv12s -> MXFP8 global prefill attention (zero BF16 V round-trip)",
        py::arg("q"), py::arg("packed_kv"), py::arg("ids"), py::arg("ends"), py::arg("num_dst"),
        py::arg("k_bf16"), py::arg("local_page_table"), py::arg("cu_q"), py::arg("seq_k"),
        py::arg("r"), py::arg("proj"), py::arg("out"), py::arg("lse"), py::arg("scale"), py::arg("projp_buf"),
        py::arg("v_fp8"), py::arg("v_sf"), py::arg("k_fp8") = py::none(), py::arg("k_sf") = py::none(),
        py::arg("k_mean") = py::none(),
        py::arg("gate") = py::none(), py::arg("sinks") = py::none(), py::arg("y") = py::none(),
        py::arg("zero_tail") = true, py::arg("projp_ready") = false, py::arg("k_mean_ws") = py::none());
}

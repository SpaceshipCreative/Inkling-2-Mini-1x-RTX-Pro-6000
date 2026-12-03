// inkling_scodes: TVM-FFI entry of the scale-code NVFP4 grouped GEMM (swap_ab=true, tile_m=128, BF16 out)
// plus SM120 decode MoE glue (fused router GEMM + topk + stable counting sort + dual scodes args + routed partial).
#include <cstdint>

#include "tvm_ffi_utils.h"

#include "scodes_args.h"

namespace {

void RunScodesGroupGemm(TensorView int_workspace_buffer, TensorView float_workspace_buffer, TensorView A, TensorView B,
                        TensorView SFA, TensorView SFB, TensorView D, TensorView m_indptr, TensorView codes,
                        TensorView bases, int64_t n, int64_t k, int64_t tile_n, int64_t tile_k, int64_t expert_stride,
                        bool skip_args_kernel, uint16_t const* esc_map = nullptr, uint32_t const* esc_words = nullptr) {
  int device_id = float_workspace_buffer.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = get_stream(float_workspace_buffer.device());
  int num_groups = m_indptr.size(0) - 1;
  TVM_FFI_ICHECK(B.size(0) == num_groups) << "weights have " << B.size(0) << " experts, m_indptr " << num_groups;
  TVM_FFI_ICHECK(bases.numel() == static_cast<int64_t>(num_groups) * n) << "bases must be [experts, n]";
  if (esc_words == nullptr) {
    TVM_FFI_ICHECK(SFB.numel() * get_element_size(SFB) == static_cast<int64_t>(num_groups) * n * (k / 16))
        << "stock weight scales must be [experts, n * k/16] bytes";
  }
  TVM_FFI_ICHECK(codes.numel() >= static_cast<int64_t>(num_groups) * expert_stride + 640)
      << "codes buffer too small (needs experts * expert_stride + 640 tail bytes)";
  TVM_FFI_ICHECK(expert_stride == (n / 128) * (k / 128) * 640) << "bad expert_stride";
  inkling_scodes::ScodesArgs a{};
  a.int_buffer = int_workspace_buffer.data_ptr();
  a.int_buffer_bytes = get_element_size(int_workspace_buffer) * int_workspace_buffer.size(0);
  a.float_buffer = float_workspace_buffer.data_ptr();
  a.float_buffer_bytes = get_element_size(float_workspace_buffer) * float_workspace_buffer.size(0);
  a.weight = B.data_ptr();
  a.act = A.data_ptr();
  a.weight_scales = SFB.data_ptr();
  a.act_scales = SFA.data_ptr();
  a.out = D.data_ptr();
  a.m_indptr = static_cast<int*>(m_indptr.data_ptr());
  a.codes = static_cast<uint8_t const*>(codes.data_ptr());
  a.bases = static_cast<uint8_t const*>(bases.data_ptr());
  a.esc_map = esc_map;
  a.esc_words = esc_words;
  a.expert_stride = expert_stride;
  a.n = static_cast<int>(n);
  a.k = static_cast<int>(k);
  a.num_groups = num_groups;
  a.stream = stream;
  a.device_id = device_id;
  a.skip_args_kernel = skip_args_kernel;
  cudaError_t err = cudaErrorInvalidValue;
#define INKLING_SCODES_CASE(TN, TK) \
  if (tile_n == TN && tile_k == TK) err = inkling_scodes::ScodesGroupGemm<TN, TK>(a);
  INKLING_SCODES_CASE(32, 128)
  INKLING_SCODES_CASE(32, 256)
  INKLING_SCODES_CASE(64, 128)
  INKLING_SCODES_CASE(64, 256)
  INKLING_SCODES_CASE(128, 128)
#undef INKLING_SCODES_CASE
  TVM_FFI_ICHECK(err == cudaSuccess) << "scodes grouped GEMM failed (tile " << tile_n << "x" << tile_k
                                     << "): " << cudaGetErrorString(err);
}

}  // namespace

void ScodesGroupGemmNVFP4(TensorView int_workspace_buffer, TensorView float_workspace_buffer, TensorView A,
                          TensorView B, TensorView SFA, TensorView SFB, TensorView D, TensorView m_indptr,
                          TensorView codes, TensorView bases, int64_t n, int64_t k, int64_t tile_n,
                          int64_t tile_k, int64_t expert_stride) {
  RunScodesGroupGemm(int_workspace_buffer, float_workspace_buffer, A, B, SFA, SFB, D, m_indptr, codes, bases, n, k,
                     tile_n, tile_k, expert_stride, /*skip_args_kernel=*/false);
}

void ScodesGroupGemmNVFP4Precomputed(TensorView int_workspace_buffer, TensorView float_workspace_buffer, TensorView A,
                                     TensorView B, TensorView SFA, TensorView SFB, TensorView D, TensorView m_indptr,
                                     TensorView codes, TensorView bases, int64_t n, int64_t k, int64_t tile_n,
                                     int64_t tile_k, int64_t expert_stride) {
  RunScodesGroupGemm(int_workspace_buffer, float_workspace_buffer, A, B, SFA, SFB, D, m_indptr, codes, bases, n, k,
                     tile_n, tile_k, expert_stride, /*skip_args_kernel=*/true);
}

void ScodesDecodeRouteAndArgsEntry(TensorView x, TensorView gate_weight, TensorView gate_bias, int64_t has_bias,
                                   TensorView global_scale, double route_scale, TensorView partials,
                                   TensorView ids_scratch, TensorView weights_scratch,
                                   TensorView src2dst, TensorView dst2src, TensorView gammas, TensorView offsets,
                                   int64_t emit_scodes, TensorView w13_int_ws, TensorView w13_weight,
                                   TensorView w13_act, TensorView w13_wscale, TensorView w13_ascale, TensorView w13_out,
                                   int64_t w13_n, int64_t w13_k, TensorView w2_int_ws, TensorView w2_weight,
                                   TensorView w2_act, TensorView w2_wscale, TensorView w2_ascale, TensorView w2_out,
                                   int64_t w2_n, int64_t w2_k) {
  int device_id = x.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = get_stream(x.device());
  inkling_scodes::ScodesRouteArgs a{};
  a.x = x.data_ptr();
  a.weight = gate_weight.data_ptr();
  a.bias = has_bias ? static_cast<float const*>(gate_bias.data_ptr()) : nullptr;
  a.global_scale = static_cast<float const*>(global_scale.data_ptr());
  a.route_scale = static_cast<float>(route_scale);
  a.partials = static_cast<float*>(partials.data_ptr());
  a.ids_scratch = static_cast<int*>(ids_scratch.data_ptr());
  a.weights_scratch = static_cast<float*>(weights_scratch.data_ptr());
  a.src2dst = static_cast<int*>(src2dst.data_ptr());
  a.dst2src = static_cast<int*>(dst2src.data_ptr());
  a.gammas = static_cast<float*>(gammas.data_ptr());
  a.offsets = static_cast<int*>(offsets.data_ptr());
  a.tokens = static_cast<int>(x.size(0));
  a.experts = static_cast<int>(gate_weight.size(0));
  a.k = static_cast<int>(x.size(1));
  a.emit_scodes = (emit_scodes != 0);
  if (a.emit_scodes) {
    a.w13.int_buffer = w13_int_ws.data_ptr();
    a.w13.int_buffer_bytes = get_element_size(w13_int_ws) * w13_int_ws.size(0);
    a.w13.weight = w13_weight.data_ptr();
    a.w13.act = w13_act.data_ptr();
    a.w13.weight_scales = w13_wscale.data_ptr();
    a.w13.act_scales = w13_ascale.data_ptr();
    a.w13.out = w13_out.data_ptr();
    a.w13.n = static_cast<int>(w13_n);
    a.w13.k = static_cast<int>(w13_k);

    a.w2.int_buffer = w2_int_ws.data_ptr();
    a.w2.int_buffer_bytes = get_element_size(w2_int_ws) * w2_int_ws.size(0);
    a.w2.weight = w2_weight.data_ptr();
    a.w2.act = w2_act.data_ptr();
    a.w2.weight_scales = w2_wscale.data_ptr();
    a.w2.act_scales = w2_ascale.data_ptr();
    a.w2.out = w2_out.data_ptr();
    a.w2.n = static_cast<int>(w2_n);
    a.w2.k = static_cast<int>(w2_k);
  }
  a.stream = stream;
  cudaError_t err = inkling_scodes::ScodesDecodeRouteAndArgs(a);
  TVM_FFI_ICHECK(err == cudaSuccess) << "scodes_decode_route_and_args failed: " << cudaGetErrorString(err);
}

void ScodesPrecomputePairArgsEntry(TensorView m_indptr, TensorView w13_int_ws, TensorView w13_weight,
                                   TensorView w13_act, TensorView w13_wscale, TensorView w13_ascale, TensorView w13_out,
                                   int64_t w13_n, int64_t w13_k, TensorView w2_int_ws, TensorView w2_weight,
                                   TensorView w2_act, TensorView w2_wscale, TensorView w2_ascale, TensorView w2_out,
                                   int64_t w2_n, int64_t w2_k) {
  int device_id = m_indptr.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = get_stream(m_indptr.device());
  int num_groups = m_indptr.size(0) - 1;
  inkling_scodes::ScodesGemmDescSpec d13{
      w13_int_ws.data_ptr(), static_cast<size_t>(get_element_size(w13_int_ws) * w13_int_ws.size(0)),
      w13_weight.data_ptr(), w13_act.data_ptr(), w13_wscale.data_ptr(), w13_ascale.data_ptr(), w13_out.data_ptr(),
      static_cast<int>(w13_n), static_cast<int>(w13_k)};
  inkling_scodes::ScodesGemmDescSpec d2{
      w2_int_ws.data_ptr(), static_cast<size_t>(get_element_size(w2_int_ws) * w2_int_ws.size(0)),
      w2_weight.data_ptr(), w2_act.data_ptr(), w2_wscale.data_ptr(), w2_ascale.data_ptr(), w2_out.data_ptr(),
      static_cast<int>(w2_n), static_cast<int>(w2_k)};
  cudaError_t err = inkling_scodes::ScodesPrecomputePairArgs(static_cast<int const*>(m_indptr.data_ptr()), num_groups,
                                                             d13, d2, stream);
  TVM_FFI_ICHECK(err == cudaSuccess) << "scodes_precompute_pair_args failed: " << cudaGetErrorString(err);
}

__global__ void k_scodes_decode_swizzled(
    uint8_t const* __restrict__ codes,
    uint8_t const* __restrict__ bases,
    uint16_t const* __restrict__ esc_map,
    uint32_t const* __restrict__ esc_words,
    uint32_t* __restrict__ out_u32,
    int64_t expert_stride,
    int mt_blocks,
    int kt_chunks,
    int n_rows) {
  int const block_id = blockIdx.x;
  int const tid = threadIdx.x;  // 0..255: one 4-byte SFA word per thread
  int const chunks_per_expert = mt_blocks * kt_chunks;
  int const e = block_id / chunks_per_expert;
  int const rem = block_id - e * chunks_per_expert;
  int const mblk = rem / kt_chunks;
  int const c = rem - mblk * kt_chunks;

  int const row_in_blk = (tid & 3) * 32 + ((tid & 127) >> 2);
  int64_t const row_idx = static_cast<int64_t>(e) * n_rows + static_cast<int64_t>(mblk) * 128 + row_in_blk;
  uint32_t const base_byte = static_cast<uint32_t>(__ldg(bases + row_idx));
  uint32_t v = 0x01010101u * (base_byte & 0x7Fu);
  bool const is_esc = (base_byte & 0x80u) != 0u;

  uint32_t const* planes_u32 = reinterpret_cast<uint32_t const*>(
      codes + static_cast<int64_t>(e) * expert_stride + static_cast<int64_t>(rem) * 640) + (tid >> 3);
  int const shift = (tid & 7) * 4;
  uint32_t all_ones = 0xFu;
  #pragma unroll
  for (int b = 0; b < 5; ++b) {
    uint32_t nib = (__ldg(planes_u32 + b * 32) >> shift) & 0xFu;
    all_ones &= nib;
    v += ((nib * 0x00204081u) & 0x01010101u) << b;
  }
  if (is_esc && all_ones != 0u) {
    uint32_t const eidx = static_cast<uint32_t>(__ldg(esc_map + row_idx));
    v = __ldg(esc_words + static_cast<int64_t>(eidx) * (kt_chunks * 2) + c * 2 + (tid >> 7));
  }
  out_u32[static_cast<int64_t>(block_id) * 256 + tid] = v;
}

void ScodesGroupGemmNVFP4Compact(TensorView int_workspace_buffer, TensorView float_workspace_buffer, TensorView A,
                                 TensorView B, TensorView SFA, TensorView SFB, TensorView D, TensorView m_indptr,
                                 TensorView codes, TensorView bases, TensorView esc_map, TensorView esc_words,
                                 int64_t n, int64_t k, int64_t tile_n, int64_t tile_k, int64_t expert_stride,
                                 int64_t skip_args_kernel) {
  RunScodesGroupGemm(int_workspace_buffer, float_workspace_buffer, A, B, SFA, SFB, D, m_indptr, codes, bases, n, k,
                     tile_n, tile_k, expert_stride, skip_args_kernel != 0,
                     static_cast<uint16_t const*>(esc_map.data_ptr()),
                     static_cast<uint32_t const*>(esc_words.data_ptr()));
}

void ScodesDecodeSwizzledEntry(TensorView codes, TensorView bases, TensorView esc_map, TensorView esc_words,
                               TensorView out_u8, int64_t experts, int64_t n, int64_t k, int64_t expert_stride) {
  int device_id = out_u8.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  auto stream = get_stream(out_u8.device());
  int mt_blocks = static_cast<int>(n / 128);
  int kt_chunks = static_cast<int>(k / 128);
  int total_blocks = static_cast<int>(experts) * mt_blocks * kt_chunks;
  k_scodes_decode_swizzled<<<total_blocks, 256, 0, stream>>>(
      static_cast<uint8_t const*>(codes.data_ptr()),
      static_cast<uint8_t const*>(bases.data_ptr()),
      static_cast<uint16_t const*>(esc_map.data_ptr()),
      static_cast<uint32_t const*>(esc_words.data_ptr()),
      static_cast<uint32_t*>(out_u8.data_ptr()),
      expert_stride, mt_blocks, kt_chunks, static_cast<int>(n));
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "scodes_decode_swizzled failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_group_gemm_nvfp4, ScodesGroupGemmNVFP4);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_group_gemm_nvfp4_precomputed, ScodesGroupGemmNVFP4Precomputed);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_group_gemm_nvfp4_compact, ScodesGroupGemmNVFP4Compact);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_decode_swizzled, ScodesDecodeSwizzledEntry);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_decode_route_and_args, ScodesDecodeRouteAndArgsEntry);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scodes_precompute_pair_args, ScodesPrecomputePairArgsEntry);

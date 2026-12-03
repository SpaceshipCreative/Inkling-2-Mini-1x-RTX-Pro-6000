// inkling_draftbytes `w8gemv`: a weight-streaming GEMV for the MXFP8 draft-linear packs (draftmx8:mx) at 1-16 rows.
//
//   y[m, n] = bf16( sum_k x[m, k] * bf16(q[n, k] * 2^(s[n, k / 32] - 127)) (+ bias[n]) ),  FP32 accumulation
//
// q: FP8 e4m3 [N][K] row-major (the pack's own tensor, not re-laid), s: e8m0 [N][K/32], x: bf16 [M][K] rows of ldx,
// y: bf16 [M][N] rows of ldy. The per-output arithmetic is that of _triton._w8_mm_kernel (SCALE == 2) at <= 16
// rows: the dequantised weight is formed exactly in FP32 and rounded to BF16 (exact: FP8 times a power of two), every
// output is one chain of m16n8k16 BF16 MMAs with FP32 accumulation over k in ascending 16-wide chunks (Triton's
// MMAv2 dot chains its accumulator the same way across and within its K tiles), with Triton's operand order: its dot
// operands here are kWidth = 4 (the TTGIR of _w8_mm_kernel, Triton 3.8), so per 32-wide k tile at u = 32j + 4t the
// first MMA holds k (u, u+1) and (u+16, u+17), the second (u+2, u+3) and (u+18, u+19) (MMAv2.cpp's largeK order);
// then + bias in FP32 and one rounding to BF16. No split-K.
//
// Layout of the work: a warp owns MT n-tiles of 8 weight rows over the whole K; a CTA holds WPC warps. Per 64-byte
// step of a row a lane loads 16 contiguous bytes (lane group g = lane / 4: row n0 + g; t = lane % 4: chunk t, bytes
// [16t, 16t + 16)); four shuffles inside the lane quad (a 4x4 word transpose) give each lane bytes 4t .. 4t + 3 of
// every chunk. Weight loads run D steps ahead (a register ring), the activations (8-byte loads) XD steps ahead.
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ uint4 ldg_stream128(const uint8_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ldg_u16(const uint8_t* p) {
  unsigned short v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg_u64(const __nv_bfloat16* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// two e4m3 bytes (bits 15:0 of u) -> bf16x2 of value * scale, formed in FP32 and rounded once (exact)
__device__ __forceinline__ uint32_t dq2(uint32_t u, float scale) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u & 0xFFFFu), __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * scale, f.y * scale);
  return *reinterpret_cast<const uint32_t*>(&b);
}

// 2^(e - 127) exactly (e = 0: the FP32 subnormal 2^-127)
__device__ __forceinline__ float e8m0_scale(uint32_t e) {
  return __uint_as_float(e ? e << 23 : 0x00400000u);
}

template <int MT, int WPC, int D, int XD, bool HI>
__global__ void __launch_bounds__(32 * WPC) k_w8gemv(const __nv_bfloat16* __restrict__ x, int M, int ldx,
                                                     const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                     const __nv_bfloat16* __restrict__ bias,
                                                     __nv_bfloat16* __restrict__ y, int ldy, int N, int K) {
  static_assert(D % XD == 0, "the activation ring slot of step s0 + j is j % XD (s0 a multiple of D)");
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = (blockIdx.x * WPC + (threadIdx.x >> 5)) * 8 * MT;
  if (n_base >= N) return;  // whole warp (N is a multiple of 8 * MT)
  const int steps = K >> 6;
  const int quad = lane & ~3;
  const bool live = g < M, live2 = HI && g + 8 < M;  // HI: a launch for 9..16 rows
  // lane's activations of chunk c of step s: x[row][64 s + 16 c + 4 t .. + 4) (Triton's kWidth-4 operand order)
  const __nv_bfloat16* xr = x + (size_t)(live ? g : 0) * ldx + 4 * t;
  const __nv_bfloat16* xr2 = x + (size_t)(live2 ? g + 8 : 0) * ldx + 4 * t;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    wrow[i] = W + (size_t)(n_base + 8 * i + g) * K + 16 * t;
    srow[i] = S + (size_t)(n_base + 8 * i + g) * (K >> 5);
  }
  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint4 ring[D][MT];
  uint32_t sring[D][MT];
#pragma unroll
  for (int j = 0; j < D; ++j)
    if (j < steps)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        ring[j][i] = ldg_stream128(wrow[i] + 64 * j);
        sring[j][i] = ldg_u16(srow[i] + 2 * j);
      }
  // activations XD steps ahead: xa[q][ch] (row g), xb[q][ch] (row g + 8, HI only) for the steps s with s % XD == q
  uint2 xa[XD][4], xb[HI ? XD : 1][4];
  auto load_x = [&](int q, int s) {
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      xa[q][ch] = live ? ldg_u64(xr + 64 * s + 16 * ch) : make_uint2(0u, 0u);
      if constexpr (HI) xb[q][ch] = live2 ? ldg_u64(xr2 + 64 * s + 16 * ch) : make_uint2(0u, 0u);
    }
  };
#pragma unroll
  for (int q = 0; q < XD; ++q)
    if (q < steps) load_x(q, q);

  for (int s0 = 0; s0 < steps; s0 += D) {
#pragma unroll
    for (int j = 0; j < D; ++j) {
      const int s = s0 + j;
      if (s >= steps) break;
      const int xq = j % XD;  // s0 is a multiple of D, hence of XD: the activation slot of s
      uint4 w[MT];
      uint32_t sc[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) w[i] = ring[j][i], sc[i] = sring[j][i];
      if (s + D < steps)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          ring[j][i] = ldg_stream128(wrow[i] + 64 * (s + D));
          sring[j][i] = ldg_u16(srow[i] + 2 * (s + D));
        }
      uint2 xs[4], xs2[4];
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        xs[ch] = xa[xq][ch];
        if constexpr (HI) xs2[ch] = xb[xq][ch];
        else xs2[ch] = make_uint2(0u, 0u);
      }
      if (s + XD < steps) load_x(xq, s + XD);
      // the quad exchange (a 4x4 transpose of 32-bit words): lane t loaded chunk t (bytes [16t, 16t + 16) of the
      // step) and needs word t (bytes 4t .. 4t + 3) of every chunk; in round r it receives chunk (t + r) % 4's
      uint32_t v[MT][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int d = (t - r) & 3;  // the lane this lane's word goes to in round r
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint32_t lo = (d & 1) ? w[i].y : w[i].x;
          const uint32_t hi = (d & 1) ? w[i].w : w[i].z;
          v[i][r] = __shfl_sync(0xffffffffu, (d & 2) ? hi : lo, quad | ((t + r) & 3));
        }
      }
      // Triton's kWidth-4 MMAv2 order, per 32-wide k tile T of the step (chunks 2T, 2T + 1; u = 32T + 4t): the first
      // MMA takes k (u, u+1) in slots (2t, 2t+1) and (u+16, u+17) in (2t+8, 2t+9), the second (u+2, u+3) and
      // (u+18, u+19); A and B alike. One MMA chain per output, tiles in ascending k.
#pragma unroll
      for (int T = 0; T < 2; ++T) {
        const int i0 = (2 * T - t) & 3, i1 = (2 * T + 1 - t) & 3;  // rounds in which chunks 2T, 2T + 1 arrived
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint32_t q0 = (i0 & 2) ? ((i0 & 1) ? v[i][3] : v[i][2]) : ((i0 & 1) ? v[i][1] : v[i][0]);
          const uint32_t q1 = (i1 & 2) ? ((i1 & 1) ? v[i][3] : v[i][2]) : ((i1 & 1) ? v[i][1] : v[i][0]);
          const float scale = e8m0_scale((sc[i] >> (8 * T)) & 0xFFu);  // MX block 2s + T covers both chunks
          mma_bf16(c[i], xs[2 * T].x, xs2[2 * T].x, xs[2 * T + 1].x, xs2[2 * T + 1].x, dq2(q0, scale), dq2(q1, scale));
          mma_bf16(c[i], xs[2 * T].y, xs2[2 * T].y, xs[2 * T + 1].y, xs2[2 * T + 1].y, dq2(q0 >> 16, scale),
                   dq2(q1 >> 16, scale));
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n_base + 8 * i + 2 * t;
    float b0 = 0.f, b1 = 0.f;
    const bool hb = bias != nullptr;
    if (hb) b0 = __bfloat162float(bias[n]), b1 = __bfloat162float(bias[n + 1]);
    if (live) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(hb ? c[i][0] + b0 : c[i][0], hb ? c[i][1] + b1 : c[i][1]);
      *reinterpret_cast<__nv_bfloat162*>(y + (size_t)g * ldy + n) = o;
    }
    if (live2) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(hb ? c[i][2] + b0 : c[i][2], hb ? c[i][3] + b1 : c[i][3]);
      *reinterpret_cast<__nv_bfloat162*>(y + (size_t)(g + 8) * ldy + n) = o;
    }
  }
}

template <int MT, int WPC, int D, int XD>
void launch(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& s, const __nv_bfloat16* bias,
            const torch::Tensor& y, cudaStream_t st) {
  const int N = (int)q.size(0), K = (int)q.size(1);
  const int warps = N / (8 * MT);
  const int ctas = (warps + WPC - 1) / WPC;
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* qp = reinterpret_cast<const uint8_t*>(q.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  if (x.size(0) > 8)
    k_w8gemv<MT, WPC, D, XD, true><<<ctas, 32 * WPC, 0, st>>>(xp, (int)x.size(0), (int)x.stride(0), qp,
                                                              s.data_ptr<uint8_t>(), bias, yp, (int)y.stride(0), N, K);
  else
    k_w8gemv<MT, WPC, D, XD, false><<<ctas, 32 * WPC, 0, st>>>(xp, (int)x.size(0), (int)x.stride(0), qp,
                                                               s.data_ptr<uint8_t>(), bias, yp, (int)y.stride(0), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// cfg = MT * 1000 + WPC * 100 + D * 10 + XD: the compiled variants (w8gemv.VARIANTS); each has a <= 8-row and a
// 9..16-row kernel
#define W8G_VARIANTS(X) \
  X(1, 1, 4, 2) X(1, 1, 4, 4) X(1, 1, 8, 2) X(1, 1, 8, 4) X(1, 2, 4, 2) X(1, 2, 4, 4) X(1, 2, 8, 2) X(1, 2, 8, 4) \
  X(1, 4, 4, 2) X(1, 4, 4, 4) X(1, 4, 8, 2) X(1, 4, 8, 4)

void w8gemv(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& s, const c10::optional<torch::Tensor>& bias,
            const torch::Tensor& y, int64_t cfg) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1,
              "w8gemv: x must be CUDA bf16 [M, K] with contiguous rows");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 16, "w8gemv: rows ", x.size(0), " not in [1, 16]");
  TORCH_CHECK(q.is_cuda() && q.dim() == 2 && q.is_contiguous() && q.device() == x.device() &&
                  (q.scalar_type() == at::kFloat8_e4m3fn || q.scalar_type() == at::kByte),
              "w8gemv: q must be a contiguous CUDA [N, K] float8_e4m3fn (or its uint8 view) matrix");
  const int64_t N = q.size(0), K = q.size(1);
  TORCH_CHECK(N > 0 && N <= INT32_MAX / 2, "w8gemv: N=", N);
  TORCH_CHECK(x.stride(0) <= INT32_MAX / 32 && y.stride(0) <= INT32_MAX / 32, "w8gemv: row strides too large");
  TORCH_CHECK(x.size(1) == K && K > 0 && K % 64 == 0 && K <= INT32_MAX / 2, "w8gemv: K=", K, " (x has ", x.size(1), ")");
  TORCH_CHECK(x.size(0) == 1 || x.stride(0) >= K, "w8gemv: x rows overlap");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0 && (x.size(0) == 1 || x.stride(0) % 4 == 0),
              "w8gemv: x rows must be 8-byte aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0, "w8gemv: q not 16-byte aligned");
  TORCH_CHECK(s.is_cuda() && s.scalar_type() == at::kByte && s.dim() == 2 && s.is_contiguous() && s.size(0) == N &&
                  s.size(1) == K / 32 && s.device() == x.device() && reinterpret_cast<uintptr_t>(s.data_ptr()) % 2 == 0,
              "w8gemv: s must be contiguous, 2-byte aligned uint8 [N, K / 32]");
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.dim() == 2 && y.size(0) == x.size(0) &&
                  y.size(1) == N && y.stride(1) == 1 && (y.size(0) == 1 || y.stride(0) >= N) &&
                  (y.size(0) == 1 || y.stride(0) % 2 == 0) && reinterpret_cast<uintptr_t>(y.data_ptr()) % 4 == 0 &&
                  y.device() == x.device(),
              "w8gemv: y must be CUDA bf16 [M, N] with contiguous, 4-byte aligned rows");
  const __nv_bfloat16* bp = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == at::kBFloat16 && bias->dim() == 1 && bias->size(0) == N &&
                    bias->is_contiguous() && bias->device() == x.device(),
                "w8gemv: bias must be contiguous CUDA bf16 [N]");
    bp = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }
  const c10::cuda::CUDAGuard guard(x.device());
  const auto st = at::cuda::getCurrentCUDAStream();
#define W8G_CASE(MT_, WPC_, D_, XD_)                                                  \
  if (cfg == MT_ * 1000 + WPC_ * 100 + D_ * 10 + XD_) {                               \
    TORCH_CHECK(N % (8 * MT_) == 0, "w8gemv: N=", N, " not a multiple of ", 8 * MT_); \
    launch<MT_, WPC_, D_, XD_>(x, q, s, bp, y, st);                                   \
    return;                                                                           \
  }
  W8G_VARIANTS(W8G_CASE)
#undef W8G_CASE
  TORCH_CHECK(false, "w8gemv: no compiled variant cfg=", cfg);
}

__device__ __forceinline__ uint4 ldg_u128(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ldg_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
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

// two e4m3 bytes (bits 15:0 of u) -> bf16x2 (unscaled, exact since e4m3 has 3 mantissa bits vs bf16's 7)
__device__ __forceinline__ uint32_t dq2_unscaled(uint32_t u) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u & 0xFFFFu), __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&b);
}

template <int SCALE_KIND, bool PDL>
__global__ void __launch_bounds__(128) k_w8_reduce_fp32_to_bf16(
    const float* __restrict__ partial, const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
    int M, int N, int ldy, int split_k) {
  if constexpr (PDL) {
    pdl_wait();
  }
  const int idx4 = blockIdx.x * 128 + threadIdx.x;
  const int n_vec = N >> 2;
  const int total_vec = M * n_vec;
  if (idx4 >= total_vec) return;
  const int m = idx4 / n_vec;
  const int col = (idx4 % n_vec) * 4;
  const size_t stride_sk = (size_t)M * N;
  const float* p = partial + (size_t)m * N + col;

  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int sk = 0; sk < split_k; ++sk) {
    const float4 v = *reinterpret_cast<const float4*>(p + (size_t)sk * stride_sk);
    s.x += v.x;
    s.y += v.y;
    s.z += v.z;
    s.w += v.w;
  }
  if constexpr (SCALE_KIND == 1) {
    const float4 rs = *reinterpret_cast<const float4*>(row_scale + col);
    s.x *= rs.x; s.y *= rs.y; s.z *= rs.z; s.w *= rs.w;
  }
  if (bias != nullptr) {
    const uint2 bv = *reinterpret_cast<const uint2*>(bias + col);
    const float2 bf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
    const float2 bf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
    s.x += bf0.x; s.y += bf0.y; s.z += bf1.x; s.w += bf1.y;
  }
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(s.x, s.y);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(s.z, s.w);
  uint2 out2;
  out2.x = *reinterpret_cast<const uint32_t*>(&o0);
  out2.y = *reinterpret_cast<const uint32_t*>(&o1);
  *reinterpret_cast<uint2*>(y + (size_t)m * ldy + col) = out2;
  if constexpr (PDL) {
    pdl_launch_dependents();
  }
}

template <typename KernelFn, typename... Args>
void launch_with_pdl(KernelFn fn, dim3 grid, dim3 block, cudaStream_t st, bool pdl, Args... args) {
  if (pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
  } else {
    fn<<<grid, block, 0, st>>>(args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// 1-kernel in-CTA split-K SM120 zero-shuffle FP8/MXFP8 GEMV (adapted from inkling_wide's k_narrow_sm120).
// Each CTA owns MT*8 output rows; WK warps split K into contiguous 128-byte cacheline pairs and reduce
// in shared memory (zero 2nd kernel launch, zero workspace, 100% deterministic ascending-K reduction).
template <int M_TILE, int MT, int WK, int SCALE_KIND, bool PDL>
__global__ void __launch_bounds__(32 * WK) k_w8_narrow_sm120(
    const __nv_bfloat16* __restrict__ x, int M, int ldx,
    const uint8_t* __restrict__ W, const void* __restrict__ S_void,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y, int ldy, int N, int K) {
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }
  constexpr int MB = (M_TILE <= 8) ? 1 : (M_TILE / 16);
  constexpr bool HI = (M_TILE > 8);
  constexpr int kVals = HI ? 4 : 2;

  const int wk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_cta = blockIdx.x * (MT * 8);
  if (n_cta >= N) return;

  const int total_pairs = K >> 7;
  const int p0 = (total_pairs * wk) / WK;
  const int p1 = (total_pairs * (wk + 1)) / WK;

  const uint8_t* w_base[MT];
  const uint8_t* s_base[MT];
  bool n_ok[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n_row = n_cta + i * 8 + g;
    n_ok[i] = (n_cta + i * 8) < N;
    const int nr = n_ok[i] ? n_row : 0;
    w_base[i] = W + (size_t)nr * K + 16 * t;
    s_base[i] = (SCALE_KIND == 2) ? (reinterpret_cast<const uint8_t*>(S_void) + (size_t)nr * (K >> 5)) : nullptr;
  }
  const int s_shift0 = (t >> 1) * 8;
  const int s_shift1 = 16 + (t >> 1) * 8;

  bool live0[MB], live1[MB];
  const __nv_bfloat16* xr0[MB];
  const __nv_bfloat16* xr1[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int r0 = mb * 16 + g, r1 = r0 + 8;
    live0[mb] = r0 < M;
    live1[mb] = HI && (r1 < M);
    xr0[mb] = x + (size_t)(live0[mb] ? r0 : 0) * ldx + 16 * t;
    xr1[mb] = x + (size_t)(live1[mb] ? r1 : 0) * ldx + 16 * t;
  }

  float acc[MT][MB][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) acc[i][mb][0] = acc[i][mb][1] = acc[i][mb][2] = acc[i][mb][3] = 0.f;

  // Double-buffered pair prefetch (2 pairs = 4x uint4 per MT in flight)
  uint4 wa0[MT], wa1[MT], wb0[MT], wb1[MT];
  uint32_t sa[MT], sb[MT];

  auto load_pair = [&](uint4 (&w0)[MT], uint4 (&w1)[MT], uint32_t (&sc)[MT], int p) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (!n_ok[i]) continue;
      w0[i] = ldg_stream128(w_base[i] + (size_t)p * 128);
      w1[i] = ldg_stream128(w_base[i] + (size_t)p * 128 + 64);
      if constexpr (SCALE_KIND == 2) {
        sc[i] = ldg_u32(s_base[i] + (size_t)p * 4);
      }
    }
  };

  auto comp_pair = [&](const uint4 (&w0)[MT], const uint4 (&w1)[MT], const uint32_t (&sc)[MT], int p)
                       __attribute__((always_inline)) {
    // Step 0: k = p * 128 + [0..63]
    {
      uint32_t b00[MT], b01[MT], b10[MT], b11[MT], b20[MT], b21[MT], b30[MT], b31[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        if constexpr (SCALE_KIND == 2) {
          const float sf = e8m0_scale((sc[i] >> s_shift0) & 0xFFu);
          b00[i] = dq2(w0[i].x, sf);       b01[i] = dq2(w0[i].x >> 16, sf);
          b10[i] = dq2(w0[i].y, sf);       b11[i] = dq2(w0[i].y >> 16, sf);
          b20[i] = dq2(w0[i].z, sf);       b21[i] = dq2(w0[i].z >> 16, sf);
          b30[i] = dq2(w0[i].w, sf);       b31[i] = dq2(w0[i].w >> 16, sf);
        } else {
          b00[i] = dq2_unscaled(w0[i].x);       b01[i] = dq2_unscaled(w0[i].x >> 16);
          b10[i] = dq2_unscaled(w0[i].y);       b11[i] = dq2_unscaled(w0[i].y >> 16);
          b20[i] = dq2_unscaled(w0[i].z);       b21[i] = dq2_unscaled(w0[i].z >> 16);
          b30[i] = dq2_unscaled(w0[i].w);       b31[i] = dq2_unscaled(w0[i].w >> 16);
        }
      }
      const size_t koff = (size_t)p * 128;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 xa0 = live0[mb] ? ldg_u128(xr0[mb] + koff) : make_uint4(0, 0, 0, 0);
        const uint4 xa1 = live0[mb] ? ldg_u128(xr0[mb] + koff + 8) : make_uint4(0, 0, 0, 0);
        uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = make_uint4(0, 0, 0, 0);
        if constexpr (HI) {
          if (live1[mb]) {
            xb0 = ldg_u128(xr1[mb] + koff);
            xb1 = ldg_u128(xr1[mb] + koff + 8);
          }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma_bf16(acc[i][mb], xa0.x, xb0.x, xa0.y, xb0.y, b00[i], b01[i]);
          mma_bf16(acc[i][mb], xa0.z, xb0.z, xa0.w, xb0.w, b10[i], b11[i]);
          mma_bf16(acc[i][mb], xa1.x, xb1.x, xa1.y, xb1.y, b20[i], b21[i]);
          mma_bf16(acc[i][mb], xa1.z, xb1.z, xa1.w, xb1.w, b30[i], b31[i]);
        }
      }
    }
    // Step 1: k = p * 128 + [64..127]
    {
      uint32_t b00[MT], b01[MT], b10[MT], b11[MT], b20[MT], b21[MT], b30[MT], b31[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        if constexpr (SCALE_KIND == 2) {
          const float sf = e8m0_scale((sc[i] >> s_shift1) & 0xFFu);
          b00[i] = dq2(w1[i].x, sf);       b01[i] = dq2(w1[i].x >> 16, sf);
          b10[i] = dq2(w1[i].y, sf);       b11[i] = dq2(w1[i].y >> 16, sf);
          b20[i] = dq2(w1[i].z, sf);       b21[i] = dq2(w1[i].z >> 16, sf);
          b30[i] = dq2(w1[i].w, sf);       b31[i] = dq2(w1[i].w >> 16, sf);
        } else {
          b00[i] = dq2_unscaled(w1[i].x);       b01[i] = dq2_unscaled(w1[i].x >> 16);
          b10[i] = dq2_unscaled(w1[i].y);       b11[i] = dq2_unscaled(w1[i].y >> 16);
          b20[i] = dq2_unscaled(w1[i].z);       b21[i] = dq2_unscaled(w1[i].z >> 16);
          b30[i] = dq2_unscaled(w1[i].w);       b31[i] = dq2_unscaled(w1[i].w >> 16);
        }
      }
      const size_t koff = (size_t)p * 128 + 64;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 xa0 = live0[mb] ? ldg_u128(xr0[mb] + koff) : make_uint4(0, 0, 0, 0);
        const uint4 xa1 = live0[mb] ? ldg_u128(xr0[mb] + koff + 8) : make_uint4(0, 0, 0, 0);
        uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = make_uint4(0, 0, 0, 0);
        if constexpr (HI) {
          if (live1[mb]) {
            xb0 = ldg_u128(xr1[mb] + koff);
            xb1 = ldg_u128(xr1[mb] + koff + 8);
          }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma_bf16(acc[i][mb], xa0.x, xb0.x, xa0.y, xb0.y, b00[i], b01[i]);
          mma_bf16(acc[i][mb], xa0.z, xb0.z, xa0.w, xb0.w, b10[i], b11[i]);
          mma_bf16(acc[i][mb], xa1.x, xb1.x, xa1.y, xb1.y, b20[i], b21[i]);
          mma_bf16(acc[i][mb], xa1.z, xb1.z, xa1.w, xb1.w, b30[i], b31[i]);
        }
      }
    }
  };

  if (p0 < p1) load_pair(wa0, wa1, sa, p0);
  for (int p = p0; p < p1; p += 2) {
    if (p + 1 < p1) load_pair(wb0, wb1, sb, p + 1);
    comp_pair(wa0, wa1, sa, p);
    if (p + 1 >= p1) break;
    if (p + 2 < p1) load_pair(wa0, wa1, sa, p + 2);
    comp_pair(wb0, wb1, sb, p + 1);
  }

  __shared__ float s_acc[WK][MT][MB][32][kVals];
  if constexpr (WK > 1) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (!n_ok[i]) continue;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        s_acc[wk][i][mb][lane][0] = acc[i][mb][0];
        s_acc[wk][i][mb][lane][1] = acc[i][mb][1];
        if constexpr (HI) {
          s_acc[wk][i][mb][lane][2] = acc[i][mb][2];
          s_acc[wk][i][mb][lane][3] = acc[i][mb][3];
        }
      }
    }
    __syncthreads();
    if (wk != 0) return;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (!n_ok[i]) continue;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
        for (int w = 1; w < WK; ++w) {
          acc[i][mb][0] += s_acc[w][i][mb][lane][0];
          acc[i][mb][1] += s_acc[w][i][mb][lane][1];
          if constexpr (HI) {
            acc[i][mb][2] += s_acc[w][i][mb][lane][2];
            acc[i][mb][3] += s_acc[w][i][mb][lane][3];
          }
        }
      }
    }
  }

  const bool hb = bias != nullptr;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    if (!n_ok[i]) continue;
    const int n_out = n_cta + i * 8 + 2 * t;
    float rs0 = 1.f, rs1 = 1.f;
    if constexpr (SCALE_KIND == 1) {
      const float* sf = reinterpret_cast<const float*>(S_void);
      rs0 = __ldg(sf + n_out);
      rs1 = __ldg(sf + n_out + 1);
    }
    float b0 = 0.f, b1 = 0.f;
    if (hb) {
      b0 = __bfloat162float(__ldg(bias + n_out));
      b1 = __bfloat162float(__ldg(bias + n_out + 1));
    }
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      if (live0[mb]) {
        const int r0 = mb * 16 + g;
        float v0 = (SCALE_KIND == 1) ? (acc[i][mb][0] * rs0) : acc[i][mb][0];
        float v1 = (SCALE_KIND == 1) ? (acc[i][mb][1] * rs1) : acc[i][mb][1];
        if (hb) { v0 += b0; v1 += b1; }
        *reinterpret_cast<__nv_bfloat162*>(y + (size_t)r0 * ldy + n_out) = __floats2bfloat162_rn(v0, v1);
      }
      if constexpr (HI) {
        if (live1[mb]) {
          const int r1 = mb * 16 + g + 8;
          float v2 = (SCALE_KIND == 1) ? (acc[i][mb][2] * rs0) : acc[i][mb][2];
          float v3 = (SCALE_KIND == 1) ? (acc[i][mb][3] * rs1) : acc[i][mb][3];
          if (hb) { v2 += b0; v3 += b1; }
          *reinterpret_cast<__nv_bfloat162*>(y + (size_t)r1 * ldy + n_out) = __floats2bfloat162_rn(v2, v3);
        }
      }
    }
  }
}

void w8gemv_narrow_sm120(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& s,
                         const c10::optional<torch::Tensor>& bias, const torch::Tensor& y,
                         int64_t scale_kind, int64_t mt, int64_t wk, bool pdl) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)q.size(0);
  TORCH_CHECK(M >= 1 && M <= 64 && K % 128 == 0 && N % 8 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && (M == 1 || x.stride(0) % 8 == 0));
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && q.is_contiguous());
  TORCH_CHECK(scale_kind == 1 || scale_kind == 2);
  const __nv_bfloat16* bp = (bias.has_value() && bias->defined())
                                ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
                                : nullptr;
  const c10::cuda::CUDAGuard guard(x.device());
  const auto st = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* qp = reinterpret_cast<const uint8_t*>(q.data_ptr());
  const void* sp = s.data_ptr();
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const int ldx = (int)x.stride(0), ldy = (int)y.stride(0);

#define LAUNCH_NARROW(M_T_, MT_, WK_, SK_)                                                                        \
  do {                                                                                                            \
    dim3 grid((N + (MT_ * 8) - 1) / (MT_ * 8));                                                                   \
    dim3 block(32 * WK_);                                                                                         \
    if (pdl)                                                                                                      \
      launch_with_pdl(k_w8_narrow_sm120<M_T_, MT_, WK_, SK_, true>, grid, block, st, true,                        \
                      xp, M, ldx, qp, sp, bp, yp, ldy, N, K);                                                     \
    else                                                                                                          \
      launch_with_pdl(k_w8_narrow_sm120<M_T_, MT_, WK_, SK_, false>, grid, block, st, false,                      \
                      xp, M, ldx, qp, sp, bp, yp, ldy, N, K);                                                     \
    return;                                                                                                       \
  } while (0)

#define DISPATCH_MT_WK(M_T_, SK_)                                         \
  do {                                                                    \
    if (mt == 1 && wk == 2) LAUNCH_NARROW(M_T_, 1, 2, SK_);               \
    if (mt == 1 && wk == 4) LAUNCH_NARROW(M_T_, 1, 4, SK_);               \
    if (mt == 1 && wk == 8) LAUNCH_NARROW(M_T_, 1, 8, SK_);               \
    if (mt == 2 && wk == 1) LAUNCH_NARROW(M_T_, 2, 1, SK_);               \
    if (mt == 2 && wk == 2) LAUNCH_NARROW(M_T_, 2, 2, SK_);               \
    if (mt == 2 && wk == 4) LAUNCH_NARROW(M_T_, 2, 4, SK_);               \
    if (mt == 2 && wk == 8) LAUNCH_NARROW(M_T_, 2, 8, SK_);               \
  } while (0)

#define DISPATCH_M(SK_)                   \
  do {                                    \
    if (M <= 8) DISPATCH_MT_WK(8, SK_);   \
    else if (M <= 16) DISPATCH_MT_WK(16, SK_); \
    else if (M <= 32) DISPATCH_MT_WK(32, SK_); \
    else DISPATCH_MT_WK(64, SK_);         \
  } while (0)

  if (scale_kind == 2) {
    DISPATCH_M(2);
  } else {
    DISPATCH_M(1);
  }
#undef DISPATCH_M
#undef DISPATCH_MT_WK
#undef LAUNCH_NARROW
  TORCH_CHECK(false, "w8gemv_narrow_sm120: unsupported mt=", mt, " wk=", wk);
}

__device__ __forceinline__ void cp_async16_zfill(void* smem_ptr, const void* gmem_ptr, bool live) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = live ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// SM120 3-stage cp.async SMEM X-staged streaming FP8/MXFP8 GEMV with 2-kernel PDL L2 split-K.
// Mirrors PR #1 inkling_wide's k_smem_narrow_sm120: all WPC warps cooperatively cp.async X[0..M_TILE-1, k..k+127]
// into bank-conflict-free SMEM (zero redundant global X traffic across warps/MT), while each warp owns MT N-tiles
// (MT*8 rows) and double-buffers 128-byte weight cachelines + 32-bit MX scales in registers.
template <int M_TILE, int WPC, int MT, int SCALE_KIND, bool SPLIT_K, bool PDL>
__global__ void __launch_bounds__(32 * WPC, 2) k_w8_smem_sm120(
    const __nv_bfloat16* __restrict__ x, int M, int ldx,
    const uint8_t* __restrict__ W, const void* __restrict__ S_void,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ out_void, int ldy, int N, int K, int split_k) {
  constexpr int MB = (M_TILE <= 8) ? 1 : (M_TILE / 16);
  constexpr bool HI = (M_TILE > 8);
  constexpr int kStages = (M_TILE <= 32) ? 3 : 2;
  constexpr int kThreads = 32 * WPC;
  constexpr int kRowU4 = 16;  // 128 BF16s = 256 bytes = 16 uint4s per row

  __shared__ __align__(16) uint4 sX[kStages][M_TILE][kRowU4];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_warp = (blockIdx.x * WPC + warp) * (MT * 8);

  const int total_pairs = K >> 7;
  int p0 = 0, p1 = total_pairs;
  int sk = 0;
  if constexpr (SPLIT_K) {
    sk = blockIdx.y;
    p0 = (total_pairs * sk) / split_k;
    p1 = (total_pairs * (sk + 1)) / split_k;
  }

  bool n_ok[MT];
  const uint8_t* w_base[MT];
  const uint8_t* s_base[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    n_ok[i] = (n_warp + i * 8) < N;
    const int nr = n_ok[i] ? (n_warp + i * 8 + g) : 0;
    w_base[i] = W + (size_t)nr * K + 16 * t;
    s_base[i] = (SCALE_KIND == 2) ? (reinterpret_cast<const uint8_t*>(S_void) + (size_t)nr * (K >> 5)) : nullptr;
  }
  const int s_shift0 = (t >> 1) * 8;
  const int s_shift1 = 16 + (t >> 1) * 8;

  float acc[MT][MB][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) acc[i][mb][0] = acc[i][mb][1] = acc[i][mb][2] = acc[i][mb][3] = 0.f;

  auto issue_x = [&](int p, int stg) __attribute__((always_inline)) {
    const __nv_bfloat16* src_base = x + (size_t)p * 128;
    constexpr int total_u4 = M_TILE * kRowU4;
#pragma unroll
    for (int idx = threadIdx.x; idx < total_u4; idx += kThreads) {
      const int r = idx >> 4, c = idx & 15;
      const bool live = r < M;
      cp_async16_zfill(&sX[stg][r][c ^ (r & 1)], src_base + (size_t)(live ? r : 0) * ldx + c * 8, live);
    }
  };

  uint4 wa0[MT], wa1[MT], wb0[MT], wb1[MT];
  uint32_t sa[MT], sb[MT];

  auto load_w = [&](uint4 (&w0)[MT], uint4 (&w1)[MT], uint32_t (&sc)[MT], int p) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (!n_ok[i]) continue;
      w0[i] = ldg_stream128(w_base[i] + (size_t)p * 128);
      w1[i] = ldg_stream128(w_base[i] + (size_t)p * 128 + 64);
      if constexpr (SCALE_KIND == 2) sc[i] = ldg_u32(s_base[i] + (size_t)p * 4);
    }
  };

  auto comp = [&](const uint4 (&w0)[MT], const uint4 (&w1)[MT], const uint32_t (&sc)[MT], int stg)
                  __attribute__((always_inline)) {
    // Step 0: k = [0..63]
    {
      uint32_t b00[MT], b01[MT], b10[MT], b11[MT], b20[MT], b21[MT], b30[MT], b31[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        if constexpr (SCALE_KIND == 2) {
          const float sf = e8m0_scale((sc[i] >> s_shift0) & 0xFFu);
          b00[i] = dq2(w0[i].x, sf);       b01[i] = dq2(w0[i].x >> 16, sf);
          b10[i] = dq2(w0[i].y, sf);       b11[i] = dq2(w0[i].y >> 16, sf);
          b20[i] = dq2(w0[i].z, sf);       b21[i] = dq2(w0[i].z >> 16, sf);
          b30[i] = dq2(w0[i].w, sf);       b31[i] = dq2(w0[i].w >> 16, sf);
        } else {
          b00[i] = dq2_unscaled(w0[i].x);       b01[i] = dq2_unscaled(w0[i].x >> 16);
          b10[i] = dq2_unscaled(w0[i].y);       b11[i] = dq2_unscaled(w0[i].y >> 16);
          b20[i] = dq2_unscaled(w0[i].z);       b21[i] = dq2_unscaled(w0[i].z >> 16);
          b30[i] = dq2_unscaled(w0[i].w);       b31[i] = dq2_unscaled(w0[i].w >> 16);
        }
      }
      const int c0 = (2 * t) ^ (g & 1);
      const int c1 = (2 * t + 1) ^ (g & 1);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int r0 = mb * 16 + g;
        const uint4 xa0 = sX[stg][r0][c0];
        const uint4 xa1 = sX[stg][r0][c1];
        if constexpr (HI) {
          const int r1 = r0 + 8;
          const uint4 xb0 = sX[stg][r1][c0];
          const uint4 xb1 = sX[stg][r1][c1];
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            mma_bf16(acc[i][mb], xa0.x, xb0.x, xa0.y, xb0.y, b00[i], b01[i]);
            mma_bf16(acc[i][mb], xa0.z, xb0.z, xa0.w, xb0.w, b10[i], b11[i]);
            mma_bf16(acc[i][mb], xa1.x, xb1.x, xa1.y, xb1.y, b20[i], b21[i]);
            mma_bf16(acc[i][mb], xa1.z, xb1.z, xa1.w, xb1.w, b30[i], b31[i]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            mma_bf16(acc[i][mb], xa0.x, 0u, xa0.y, 0u, b00[i], b01[i]);
            mma_bf16(acc[i][mb], xa0.z, 0u, xa0.w, 0u, b10[i], b11[i]);
            mma_bf16(acc[i][mb], xa1.x, 0u, xa1.y, 0u, b20[i], b21[i]);
            mma_bf16(acc[i][mb], xa1.z, 0u, xa1.w, 0u, b30[i], b31[i]);
          }
        }
      }
    }
    // Step 1: k = [64..127]
    {
      uint32_t b00[MT], b01[MT], b10[MT], b11[MT], b20[MT], b21[MT], b30[MT], b31[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        if constexpr (SCALE_KIND == 2) {
          const float sf = e8m0_scale((sc[i] >> s_shift1) & 0xFFu);
          b00[i] = dq2(w1[i].x, sf);       b01[i] = dq2(w1[i].x >> 16, sf);
          b10[i] = dq2(w1[i].y, sf);       b11[i] = dq2(w1[i].y >> 16, sf);
          b20[i] = dq2(w1[i].z, sf);       b21[i] = dq2(w1[i].z >> 16, sf);
          b30[i] = dq2(w1[i].w, sf);       b31[i] = dq2(w1[i].w >> 16, sf);
        } else {
          b00[i] = dq2_unscaled(w1[i].x);       b01[i] = dq2_unscaled(w1[i].x >> 16);
          b10[i] = dq2_unscaled(w1[i].y);       b11[i] = dq2_unscaled(w1[i].y >> 16);
          b20[i] = dq2_unscaled(w1[i].z);       b21[i] = dq2_unscaled(w1[i].z >> 16);
          b30[i] = dq2_unscaled(w1[i].w);       b31[i] = dq2_unscaled(w1[i].w >> 16);
        }
      }
      const int c0 = (8 + 2 * t) ^ (g & 1);
      const int c1 = (8 + 2 * t + 1) ^ (g & 1);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int r0 = mb * 16 + g;
        const uint4 xa0 = sX[stg][r0][c0];
        const uint4 xa1 = sX[stg][r0][c1];
        if constexpr (HI) {
          const int r1 = r0 + 8;
          const uint4 xb0 = sX[stg][r1][c0];
          const uint4 xb1 = sX[stg][r1][c1];
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            mma_bf16(acc[i][mb], xa0.x, xb0.x, xa0.y, xb0.y, b00[i], b01[i]);
            mma_bf16(acc[i][mb], xa0.z, xb0.z, xa0.w, xb0.w, b10[i], b11[i]);
            mma_bf16(acc[i][mb], xa1.x, xb1.x, xa1.y, xb1.y, b20[i], b21[i]);
            mma_bf16(acc[i][mb], xa1.z, xb1.z, xa1.w, xb1.w, b30[i], b31[i]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            mma_bf16(acc[i][mb], xa0.x, 0u, xa0.y, 0u, b00[i], b01[i]);
            mma_bf16(acc[i][mb], xa0.z, 0u, xa0.w, 0u, b10[i], b11[i]);
            mma_bf16(acc[i][mb], xa1.x, 0u, xa1.y, 0u, b20[i], b21[i]);
            mma_bf16(acc[i][mb], xa1.z, 0u, xa1.w, 0u, b30[i], b31[i]);
          }
        }
      }
    }
  };

  if (p0 < p1) load_w(wa0, wa1, sa, p0);
  if constexpr (PDL && !SPLIT_K) pdl_launch_dependents();
  if constexpr (PDL) pdl_wait();

  if (p0 < p1) issue_x(p0, 0);
  cp_async_commit();
  if constexpr (kStages == 3) {
    if (p0 + 1 < p1) issue_x(p0 + 1, 1);
    cp_async_commit();
  }
  int stage = 0;
  for (int p = p0; p < p1; p += 2) {
    if (p + 1 < p1) load_w(wb0, wb1, sb, p + 1);
    if constexpr (kStages == 3) {
      cp_async_wait<1>();
      __syncthreads();
      if (p + 2 < p1) issue_x(p + 2, (stage == 0) ? 2 : (stage - 1));
      cp_async_commit();
    } else {
      cp_async_wait<0>();
      __syncthreads();
      if (p + 1 < p1) issue_x(p + 1, stage ^ 1);
      cp_async_commit();
    }
    comp(wa0, wa1, sa, stage);
    stage = (kStages == 3) ? ((stage == 2) ? 0 : (stage + 1)) : (stage ^ 1);
    if (p + 1 >= p1) break;
    if (p + 2 < p1) load_w(wa0, wa1, sa, p + 2);
    if constexpr (kStages == 3) {
      cp_async_wait<1>();
      __syncthreads();
      if (p + 3 < p1) issue_x(p + 3, (stage == 0) ? 2 : (stage - 1));
      cp_async_commit();
    } else {
      cp_async_wait<0>();
      __syncthreads();
      if (p + 2 < p1) issue_x(p + 2, stage ^ 1);
      cp_async_commit();
    }
    comp(wb0, wb1, sb, stage);
    stage = (kStages == 3) ? ((stage == 2) ? 0 : (stage + 1)) : (stage ^ 1);
  }
  cp_async_wait<0>();

  if constexpr (SPLIT_K) {
    if constexpr (PDL) pdl_launch_dependents();
    float* partial = reinterpret_cast<float*>(out_void);
    const size_t sk_base = (size_t)sk * M * N;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (!n_ok[i]) continue;
      const int n_out = n_warp + i * 8 + 2 * t;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int r0 = mb * 16 + g;
        if (r0 < M)
          *reinterpret_cast<float2*>(partial + sk_base + (size_t)r0 * N + n_out) = make_float2(acc[i][mb][0], acc[i][mb][1]);
        if constexpr (HI) {
          const int r1 = r0 + 8;
          if (r1 < M)
            *reinterpret_cast<float2*>(partial + sk_base + (size_t)r1 * N + n_out) = make_float2(acc[i][mb][2], acc[i][mb][3]);
        }
      }
    }
  } else {
    const bool hb = bias != nullptr;
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out_void);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (!n_ok[i]) continue;
      const int n_out = n_warp + i * 8 + 2 * t;
      float rs0 = 1.f, rs1 = 1.f;
      if constexpr (SCALE_KIND == 1) {
        const float* sf = reinterpret_cast<const float*>(S_void);
        rs0 = __ldg(sf + n_out);
        rs1 = __ldg(sf + n_out + 1);
      }
      float b0 = 0.f, b1 = 0.f;
      if (hb) {
        b0 = __bfloat162float(__ldg(bias + n_out));
        b1 = __bfloat162float(__ldg(bias + n_out + 1));
      }
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int r0 = mb * 16 + g;
        if (r0 < M) {
          float v0 = (SCALE_KIND == 1) ? (acc[i][mb][0] * rs0) : acc[i][mb][0];
          float v1 = (SCALE_KIND == 1) ? (acc[i][mb][1] * rs1) : acc[i][mb][1];
          if (hb) { v0 += b0; v1 += b1; }
          *reinterpret_cast<__nv_bfloat162*>(y + (size_t)r0 * ldy + n_out) = __floats2bfloat162_rn(v0, v1);
        }
        if constexpr (HI) {
          const int r1 = r0 + 8;
          if (r1 < M) {
            float v2 = (SCALE_KIND == 1) ? (acc[i][mb][2] * rs0) : acc[i][mb][2];
            float v3 = (SCALE_KIND == 1) ? (acc[i][mb][3] * rs1) : acc[i][mb][3];
            if (hb) { v2 += b0; v3 += b1; }
            *reinterpret_cast<__nv_bfloat162*>(y + (size_t)r1 * ldy + n_out) = __floats2bfloat162_rn(v2, v3);
          }
        }
      }
    }
  }
}

template <int M_TILE, int WPC, int MT, int SCALE_KIND>
void dispatch_smem_sm120(const __nv_bfloat16* xp, int M, int ldx, const uint8_t* qp, const void* sp,
                         const __nv_bfloat16* bp, __nv_bfloat16* yp, int ldy, int N, int K,
                         float* partial, int split_k, bool pdl, cudaStream_t st) {
  const int ctas_n = (N + (WPC * MT * 8) - 1) / (WPC * MT * 8);
  dim3 block(32 * WPC);
  if (split_k <= 1) {
    dim3 grid(ctas_n);
    if (pdl)
      launch_with_pdl(k_w8_smem_sm120<M_TILE, WPC, MT, SCALE_KIND, false, true>, grid, block, st, true,
                      xp, M, ldx, qp, sp, bp, (void*)yp, ldy, N, K, 1);
    else
      launch_with_pdl(k_w8_smem_sm120<M_TILE, WPC, MT, SCALE_KIND, false, false>, grid, block, st, false,
                      xp, M, ldx, qp, sp, bp, (void*)yp, ldy, N, K, 1);
  } else {
    dim3 grid(ctas_n, split_k);
    if (pdl)
      launch_with_pdl(k_w8_smem_sm120<M_TILE, WPC, MT, SCALE_KIND, true, true>, grid, block, st, true,
                      xp, M, ldx, qp, sp, nullptr, (void*)partial, N, N, K, split_k);
    else
      launch_with_pdl(k_w8_smem_sm120<M_TILE, WPC, MT, SCALE_KIND, true, false>, grid, block, st, false,
                      xp, M, ldx, qp, sp, nullptr, (void*)partial, N, N, K, split_k);
    const int total_vec = M * (N >> 2);
    dim3 rgrid((total_vec + 127) / 128);
    dim3 rblock(128);
    const float* rs = (SCALE_KIND == 1) ? reinterpret_cast<const float*>(sp) : nullptr;
    if (pdl)
      launch_with_pdl(k_w8_reduce_fp32_to_bf16<SCALE_KIND, true>, rgrid, rblock, st, true,
                      partial, rs, bp, yp, M, N, ldy, split_k);
    else
      launch_with_pdl(k_w8_reduce_fp32_to_bf16<SCALE_KIND, false>, rgrid, rblock, st, false,
                      partial, rs, bp, yp, M, N, ldy, split_k);
  }
}

void w8gemv_smem_sm120(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& s,
                       const c10::optional<torch::Tensor>& bias, const torch::Tensor& y,
                       const c10::optional<torch::Tensor>& workspace,
                       int64_t scale_kind, int64_t split_k, int64_t wpc, int64_t mt, bool pdl) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)q.size(0);
  TORCH_CHECK(M >= 1 && M <= 64 && K % 128 == 0 && N % 8 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && (M == 1 || x.stride(0) % 8 == 0));
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && q.is_contiguous());
  TORCH_CHECK(scale_kind == 1 || scale_kind == 2);
  const __nv_bfloat16* bp = (bias.has_value() && bias->defined())
                                ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
                                : nullptr;
  float* partial = nullptr;
  if (split_k > 1) {
    TORCH_CHECK(workspace.has_value() && workspace->defined() && workspace->scalar_type() == at::kFloat &&
                workspace->numel() >= (int64_t)split_k * M * N);
    partial = workspace->data_ptr<float>();
  }
  const c10::cuda::CUDAGuard guard(x.device());
  const auto st = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* qp = reinterpret_cast<const uint8_t*>(q.data_ptr());
  const void* sp = s.data_ptr();
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const int ldx = (int)x.stride(0), ldy = (int)y.stride(0);
  const int sk = (int)split_k;

#define RUN_SMEM(M_T_, WPC_, MT_, SK_) \
  dispatch_smem_sm120<M_T_, WPC_, MT_, SK_>(xp, M, ldx, qp, sp, bp, yp, ldy, N, K, partial, sk, pdl, st)

#define DISPATCH_SMEM_CFG(M_T_, SK_)                         \
  do {                                                       \
    if (wpc == 4 && mt == 1) RUN_SMEM(M_T_, 4, 1, SK_);      \
    else if (wpc == 4 && mt == 2) RUN_SMEM(M_T_, 4, 2, SK_); \
    else if (wpc == 8 && mt == 1) RUN_SMEM(M_T_, 8, 1, SK_); \
    else RUN_SMEM(M_T_, 8, 2, SK_);                          \
  } while (0)

#define DISPATCH_SMEM_M(SK_)                    \
  do {                                          \
    if (M <= 8) DISPATCH_SMEM_CFG(8, SK_);      \
    else if (M <= 16) DISPATCH_SMEM_CFG(16, SK_); \
    else if (M <= 32) DISPATCH_SMEM_CFG(32, SK_); \
    else DISPATCH_SMEM_CFG(64, SK_);            \
  } while (0)

  if (scale_kind == 2) {
    DISPATCH_SMEM_M(2);
  } else {
    DISPATCH_SMEM_M(1);
  }
#undef DISPATCH_SMEM_M
#undef DISPATCH_SMEM_CFG
#undef RUN_SMEM
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "inkling_draftbytes w8gemv: MXFP8 weight-streaming GEMV (1-16 rows) + SM120 zero-shuffle split-K kernels";
  m.def("w8gemv", &w8gemv, "y[M, N] = x[M, K] @ dequant(q, s)^T (+ bias), bf16 out");
  m.def("w8gemv_narrow_sm120", &w8gemv_narrow_sm120, "SM120 1-kernel in-CTA split-K MXFP8/FP8-row GEMV (1-64 rows)");
  m.def("w8gemv_smem_sm120", &w8gemv_smem_sm120, "SM120 3-stage cp.async SMEM L2 split-K MXFP8/FP8-row GEMV (1-64 rows)");
}

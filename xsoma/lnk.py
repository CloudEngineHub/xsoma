"""Own CUDA kernels for the normalized dense layers of the imagined step (`--fast 1 --kin 1|4 --lnk 1`).

A normalized layer is  a = act(LayerNorm(u + bias) * gain + shift)  with u = the GEMM's output. XLA runs it as three chained
kernels forward (two row reductions, one elementwise pass) and three backward (fast.LN_ACT). Here it is ONE kernel per
direction, straight from the GEMM's output to the next GEMM's input type and back:
  xs_ln_fwd  in : u (B, N), bias, gain, shift (N)                       out: a (B, N)
  xs_ln_bwd  in : da (B, N), u (B, N), bias, gain, shift                out: dh (B, N) = cotangent of u (and of the layer's
                                                                             tap), scr (blocks, 2, N) partial column sums of
                                                                             [dz * xh, dz] = the gain and shift gradients
The backward kernel recomputes the row statistics from u, so the scan stores nothing but u (which it holds anyway).
One thread serves CPT columns of a row, one thread block serves RB rows one after the other (TRACK-LEARNER's layout of
xmimic native/xmk.cpp, LEARNER_01). The kernel text is written here and compiled by NVRTC through native/xtk.cpp
(xtk_set_source2), the handlers XtkLnFwd / XtkLnBwd are registered as command-buffer compatible (tailk._register_cmd_buffer).
Same math as fast.LN_ACT, the fp32 sums run in another order (tools/check_lnk.py measures the difference).
GENERATION 8: the same kernel pair for RMSNorm layers (TRACK NN's --wm_norm rms / --pi_norm rms: a = act(u' * rsqrt(mean(u'^2)
+ eps) * gain), u' = u + bias, no mean pass and no shift): the kernels of norm "rms" skip the mean reduction and never read
the shift pointer. Same math as fast.RMS_ACT.
"""

from __future__ import annotations

import ctypes
import functools
import os
import re

import jax
import jax.numpy as jnp
import numpy as np

F32 = jnp.float32
NS = (512, 384, 256, 128)  # supported normalized layer widths (512: default WM & pi0; 384/256/128: compact 1-warp widths)
N = 512  # default width (for backward compat)
CPT = int(os.environ.get("XS_LNK_CPT", "4"))  # columns per thread for N=512 (N / CPT threads per block, a multiple of 32)
RB = int(os.environ.get("XS_LNK_RB", "2"))  # rows per thread block
T = N // CPT
KINDS = (("silu", 1e-5, "ln"), ("elu", 1e-6, "ln"), ("silu", 1e-5, "rms"), ("elu", 1e-6, "rms"))  # (activation, epsilon, norm):
#   the world model's and the policy's layers with LayerNorm (published) and with RMSNorm (TRACK NN)
DTS = ("bf16", "f32", "mix")  # types of (u and dh, a and da): both bf16, both f32, or f32 GEMM output with bf16 activation
_LIB = _ERR = None
MODE = "none"


def _layout(n: int) -> tuple[int, int]:
    """(CPT, T) for width n: N=512 honors XS_LNK_CPT; 384, 256, and 128 always use 1 warp (32 threads, zero __syncthreads)."""
    if n == 512:
        return CPT, 512 // CPT
    return n // 32, 32

_HEAD = r"""
typedef unsigned short u16; typedef unsigned int u32;
#define RB @RB@
__device__ __forceinline__ float ld_f32(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ld_bf16(const u16* p, size_t i) { return __uint_as_float(((u32)p[i]) << 16); }
__device__ __forceinline__ void st_f32(float* p, size_t i, float f) { p[i] = f; }
__device__ __forceinline__ void st_bf16(u16* p, size_t i, float f) {  // round to nearest even, as XLA's convert
#if __CUDA_ARCH__ >= 800
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  p[i] = r;
#else
  u32 x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) { p[i] = (u16)((x >> 31) ? 0xffc0u : 0x7fc0u); return; }
  x += 0x7fffu + ((x >> 16) & 1u);
  p[i] = (u16)(x >> 16);
#endif
}
__device__ __forceinline__ u16 f2bf_val(float f) {
#if __CUDA_ARCH__ >= 800
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
#else
  u32 x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (u16)((x >> 31) ? 0xffc0u : 0x7fc0u);
  x += 0x7fffu + ((x >> 16) & 1u);
  return (u16)(x >> 16);
#endif
}
__device__ __forceinline__ void ld_bf16x8(const u16* __restrict__ p, float out[8]) {
  const uint4 v = *(const uint4*)p;
  out[0] = __uint_as_float((v.x & 0xffffu) << 16); out[1] = __uint_as_float((v.x >> 16) << 16);
  out[2] = __uint_as_float((v.y & 0xffffu) << 16); out[3] = __uint_as_float((v.y >> 16) << 16);
  out[4] = __uint_as_float((v.z & 0xffffu) << 16); out[5] = __uint_as_float((v.z >> 16) << 16);
  out[6] = __uint_as_float((v.w & 0xffffu) << 16); out[7] = __uint_as_float((v.w >> 16) << 16);
}
__device__ __forceinline__ void st_bf16x8(u16* __restrict__ p, const float in[8]) {
  uint4 v;
  v.x = (u32)f2bf_val(in[0]) | ((u32)f2bf_val(in[1]) << 16);
  v.y = (u32)f2bf_val(in[2]) | ((u32)f2bf_val(in[3]) << 16);
  v.z = (u32)f2bf_val(in[4]) | ((u32)f2bf_val(in[5]) << 16);
  v.w = (u32)f2bf_val(in[6]) | ((u32)f2bf_val(in[7]) << 16);
  *(uint4*)p = v;
}
__device__ __forceinline__ void ld_f32x8(const float* __restrict__ p, float out[8]) {
  const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
  out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}
__device__ __forceinline__ void st_f32x8(float* __restrict__ p, const float in[8]) {
  float4 a = {in[0], in[1], in[2], in[3]}, b = {in[4], in[5], in[6], in[7]};
  *(float4*)p = a;
  *(float4*)(p + 4) = b;
}
__device__ __forceinline__ void ld_bf16x4(const u16* __restrict__ p, float out[4]) {
  const uint2 v = *(const uint2*)p;
  out[0] = __uint_as_float((v.x & 0xffffu) << 16); out[1] = __uint_as_float((v.x >> 16) << 16);
  out[2] = __uint_as_float((v.y & 0xffffu) << 16); out[3] = __uint_as_float((v.y >> 16) << 16);
}
__device__ __forceinline__ void st_bf16x4(u16* __restrict__ p, const float in[4]) {
  uint2 v;
  v.x = (u32)f2bf_val(in[0]) | ((u32)f2bf_val(in[1]) << 16);
  v.y = (u32)f2bf_val(in[2]) | ((u32)f2bf_val(in[3]) << 16);
  *(uint2*)p = v;
}
__device__ __forceinline__ void ld_f32x4(const float* __restrict__ p, float out[4]) {
  const float4 a = *(const float4*)p;
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
}
__device__ __forceinline__ void st_f32x4(float* __restrict__ p, const float in[4]) {
  float4 a = {in[0], in[1], in[2], in[3]};
  *(float4*)p = a;
}
__device__ __forceinline__ float wsum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16); v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 1); return v;
}
__device__ __forceinline__ float act_silu(float y) {
#if XFAST
  return y * __fdividef(1.0f, 1.0f + __expf(-y));
#else
  return y * (1.0f / (1.0f + expf(-y)));
#endif
}
__device__ __forceinline__ float dact_silu(float y) {
#if XFAST
  const float s = __fdividef(1.0f, 1.0f + __expf(-y));
#else
  const float s = 1.0f / (1.0f + expf(-y));
#endif
  return s * (1.0f + y * (1.0f - s));
}
__device__ __forceinline__ float act_elu(float y) {
#if XFAST
  return y > 0.0f ? y : (__expf(y) - 1.0f);
#else
  return y > 0.0f ? y : expm1f(y);
#endif
}
__device__ __forceinline__ float dact_elu(float y) {
#if XFAST
  return y > 0.0f ? 1.0f : __expf(y);
#else
  return y > 0.0f ? 1.0f : expf(y);
#endif
}
// the sum of one value per thread over the whole thread block (= one row): a warp reduction, then the warps' partial sums
#define BSUM_M(v, sh, nw) { v = wsum(v); if (lane == 0) sh[wid] = v; __syncthreads(); v = 0.f; for (int w_ = 0; w_ < nw; ++w_) v += sh[w_]; }
#define BSUM2_M(v1, v2, sa, sb, nw) { v1 = wsum(v1); v2 = wsum(v2); if (lane == 0) { sa[wid] = v1; sb[wid] = v2; } __syncthreads(); \
  v1 = 0.f; v2 = 0.f; for (int w_ = 0; w_ < nw; ++w_) { v1 += sa[w_]; v2 += sb[w_]; } }
#define BSUM_1(v, sh) { v = wsum(v); }
#define BSUM2_1(v1, v2, sa, sb) { v1 = wsum(v1); v2 = wsum(v2); }
"""

_FWD = r"""
extern "C" __global__ void xl_fwd_@K@(const @IT@* __restrict__ u, const float* __restrict__ bd, const float* __restrict__ g,
    const float* __restrict__ lb, @OT@* __restrict__ a, int B) {
#if @NW@ > 1
  __shared__ float s0[@NW@], s1[@NW@];
#endif
  const int tid = threadIdx.x;
#if @NW@ > 1
  const int lane = tid & 31, wid = tid >> 5;
#endif
  const float invn = 1.0f / (float)(@N@);
  float bj[@CPT@], gj[@CPT@], h[@CPT@];
#if @LN@
  float lj[@CPT@];
#endif
#if @VEC8@ || @VEC4@
#if @VEC8@
#define LDF_V(p, o) ld_f32x8(p, o)
#define STF_V(p, o) st_f32x8(p, o)
#define LDB_V(p, o) ld_bf16x8(p, o)
#define STB_V(p, o) st_bf16x8(p, o)
#define VW 8
#else
#define LDF_V(p, o) ld_f32x4(p, o)
#define STF_V(p, o) st_f32x4(p, o)
#define LDB_V(p, o) ld_bf16x4(p, o)
#define STB_V(p, o) st_bf16x4(p, o)
#define VW 4
#endif
  const int col0 = tid * @CPT@;
  #pragma unroll
  for (int v = 0; v < @CPT@ / VW; ++v) {
    LDF_V(bd + col0 + v * VW, bj + v * VW);
    LDF_V(g + col0 + v * VW, gj + v * VW);
#if @LN@
    LDF_V(lb + col0 + v * VW, lj + v * VW);
#endif
  }
  const int r0 = blockIdx.x * RB;
  for (int k = 0; k < RB; ++k) {
    const int row = r0 + k;
    if (row >= B) break;
    const size_t base = (size_t)row * @N@ + col0;
    #pragma unroll
    for (int v = 0; v < @CPT@ / VW; ++v) LDB_V(u + base + v * VW, h + v * VW);
#if @LN@
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] += bj[c]; t += h[c]; }
#if @NW@ > 1
    BSUM_M(t, s0, @NW@)
#else
    BSUM_1(t, s0)
#endif
    const float mu = t * invn;
    t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] -= mu; t += h[c] * h[c]; }
#else
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] += bj[c]; t += h[c] * h[c]; }
#endif
#if @NW@ > 1
    BSUM_M(t, s1, @NW@)
#else
    BSUM_1(t, s1)
#endif
#if XFAST
    const float rs = rsqrtf(t * invn + @EPS@);
#else
    const float rs = 1.0f / sqrtf(t * invn + @EPS@);
#endif
    float ov[@CPT@];
#if @LN@
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) ov[c] = act_@ACT@(h[c] * rs * gj[c] + lj[c]);
#else
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) ov[c] = act_@ACT@(h[c] * rs * gj[c]);
#endif
    #pragma unroll
    for (int v = 0; v < @CPT@ / VW; ++v) STB_V(a + base + v * VW, ov + v * VW);
#if @NW@ > 1
    if (RB > 1) __syncthreads();
#endif
  }
#undef LDF_V
#undef STF_V
#undef LDB_V
#undef STB_V
#undef VW
#else
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) {
    const int j = tid + c * @T@;
    bj[c] = bd[j]; gj[c] = g[j];
#if @LN@
    lj[c] = lb[j];
#endif
  }
  const int r0 = blockIdx.x * RB;
  for (int k = 0; k < RB; ++k) {
    const int row = r0 + k;
    if (row >= B) break;
    const size_t base = (size_t)row * @N@ + tid;
#if @LN@
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] = ld_@ID@(u, base + c * @T@) + bj[c]; t += h[c]; }
#if @NW@ > 1
    BSUM_M(t, s0, @NW@)
#else
    BSUM_1(t, s0)
#endif
    const float mu = t * invn;
    t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] -= mu; t += h[c] * h[c]; }
#else
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] = ld_@ID@(u, base + c * @T@) + bj[c]; t += h[c] * h[c]; }
#endif
#if @NW@ > 1
    BSUM_M(t, s1, @NW@)
#else
    BSUM_1(t, s1)
#endif
#if XFAST
    const float rs = rsqrtf(t * invn + @EPS@);
#else
    const float rs = 1.0f / sqrtf(t * invn + @EPS@);
#endif
#if @LN@
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) st_@OD@(a, base + c * @T@, act_@ACT@(h[c] * rs * gj[c] + lj[c]));
#else
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) st_@OD@(a, base + c * @T@, act_@ACT@(h[c] * rs * gj[c]));
#endif
#if @NW@ > 1
    if (RB > 1) __syncthreads();
#endif
  }
#endif
}
"""

_BWD = r"""
extern "C" __global__ void xl_bwd_@K@(const @OT@* __restrict__ da, const @IT@* __restrict__ u, const float* __restrict__ bd,
    const float* __restrict__ g, const float* __restrict__ lb, @IT@* __restrict__ dh, float* __restrict__ scr, int B) {
#if @NW@ > 1
  __shared__ float s0[@NW@], s1[@NW@], s2[@NW@], s3[@NW@];
#endif
  const int tid = threadIdx.x;
#if @NW@ > 1
  const int lane = tid & 31, wid = tid >> 5;
#endif
  const float invn = 1.0f / (float)(@N@);
  float bj[@CPT@], gj[@CPT@], h[@CPT@], dz[@CPT@];
#if @LN@
  float lj[@CPT@];
#endif
#if @SUMS@
  float ag[@CPT@];
#if @LN@
  float ab[@CPT@];
#endif
#endif
#if @VEC8@ || @VEC4@
#if @VEC8@
#define LDF_V(p, o) ld_f32x8(p, o)
#define STF_V(p, o) st_f32x8(p, o)
#define LDB_V(p, o) ld_bf16x8(p, o)
#define STB_V(p, o) st_bf16x8(p, o)
#define VW 8
#else
#define LDF_V(p, o) ld_f32x4(p, o)
#define STF_V(p, o) st_f32x4(p, o)
#define LDB_V(p, o) ld_bf16x4(p, o)
#define STB_V(p, o) st_bf16x4(p, o)
#define VW 4
#endif
  const int col0 = tid * @CPT@;
  #pragma unroll
  for (int v = 0; v < @CPT@ / VW; ++v) {
    LDF_V(bd + col0 + v * VW, bj + v * VW);
    LDF_V(g + col0 + v * VW, gj + v * VW);
#if @LN@
    LDF_V(lb + col0 + v * VW, lj + v * VW);
#endif
  }
#if @SUMS@
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) {
    ag[c] = 0.f;
#if @LN@
    ab[c] = 0.f;
#endif
  }
#endif
  const int r0 = blockIdx.x * RB;
  for (int k = 0; k < RB; ++k) {
    const int row = r0 + k;
    if (row >= B) break;
    const size_t base = (size_t)row * @N@ + col0;
    float dv[@CPT@], ov[@CPT@];
    #pragma unroll
    for (int v = 0; v < @CPT@ / VW; ++v) {
      LDB_V(u + base + v * VW, h + v * VW);
      LDB_V(da + base + v * VW, dv + v * VW);
    }
#if @LN@
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] += bj[c]; t += h[c]; }
#if @NW@ > 1
    BSUM_M(t, s0, @NW@)
#else
    BSUM_1(t, s0)
#endif
    const float mu = t * invn;
    t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] -= mu; t += h[c] * h[c]; }
#else
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] += bj[c]; t += h[c] * h[c]; }
#endif
#if @NW@ > 1
    BSUM_M(t, s1, @NW@)
#else
    BSUM_1(t, s1)
#endif
#if XFAST
    const float rs = rsqrtf(t * invn + @EPS@);
#else
    const float rs = 1.0f / sqrtf(t * invn + @EPS@);
#endif
#if @LN@
    float t1 = 0.f, t2 = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      const float xh = h[c] * rs;
      dz[c] = dv[c] * dact_@ACT@(xh * gj[c] + lj[c]);
      const float dx = dz[c] * gj[c];
      h[c] = xh; t1 += dx; t2 += dx * xh;
    }
#if @NW@ > 1
    BSUM2_M(t1, t2, s2, s3, @NW@)
#else
    BSUM2_1(t1, t2, s2, s3)
#endif
    const float m1 = t1 * invn, m2 = t2 * invn;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      ov[c] = rs * (dz[c] * gj[c] - m1 - h[c] * m2);
#if @SUMS@
      ag[c] += dz[c] * h[c]; ab[c] += dz[c];
#endif
    }
#else
    float t2 = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      const float xh = h[c] * rs;
      dz[c] = dv[c] * dact_@ACT@(xh * gj[c]);
      const float dx = dz[c] * gj[c];
      h[c] = xh; t2 += dx * xh;
    }
#if @NW@ > 1
    BSUM_M(t2, s2, @NW@)
#else
    BSUM_1(t2, s2)
#endif
    const float m2 = t2 * invn;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      ov[c] = rs * (dz[c] * gj[c] - h[c] * m2);
#if @SUMS@
      ag[c] += dz[c] * h[c];
#endif
    }
#endif
    #pragma unroll
    for (int v = 0; v < @CPT@ / VW; ++v) STB_V(dh + base + v * VW, ov + v * VW);
#if @NW@ > 1
    if (RB > 1) __syncthreads();
#endif
  }
#if @SUMS@
  float* p = scr + (size_t)blockIdx.x * 2 * @N@ + col0;
  #pragma unroll
  for (int v = 0; v < @CPT@ / VW; ++v) {
    STF_V(p + v * VW, ag + v * VW);
#if @LN@
    STF_V(p + @N@ + v * VW, ab + v * VW);
#endif
  }
#endif
#undef LDF_V
#undef STF_V
#undef LDB_V
#undef STB_V
#undef VW
#else
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) {
    const int j = tid + c * @T@;
    bj[c] = bd[j]; gj[c] = g[j];
#if @LN@
    lj[c] = lb[j];
#endif
#if @SUMS@
    ag[c] = 0.f;
#if @LN@
    ab[c] = 0.f;
#endif
#endif
  }
  const int r0 = blockIdx.x * RB;
  for (int k = 0; k < RB; ++k) {
    const int row = r0 + k;
    if (row >= B) break;
    const size_t base = (size_t)row * @N@ + tid;
#if @LN@
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] = ld_@ID@(u, base + c * @T@) + bj[c]; t += h[c]; }
#if @NW@ > 1
    BSUM_M(t, s0, @NW@)
#else
    BSUM_1(t, s0)
#endif
    const float mu = t * invn;
    t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] -= mu; t += h[c] * h[c]; }
#else
    float t = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) { h[c] = ld_@ID@(u, base + c * @T@) + bj[c]; t += h[c] * h[c]; }
#endif
#if @NW@ > 1
    BSUM_M(t, s1, @NW@)
#else
    BSUM_1(t, s1)
#endif
#if XFAST
    const float rs = rsqrtf(t * invn + @EPS@);
#else
    const float rs = 1.0f / sqrtf(t * invn + @EPS@);
#endif
#if @LN@
    float t1 = 0.f, t2 = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      const float xh = h[c] * rs;
      dz[c] = ld_@OD@(da, base + c * @T@) * dact_@ACT@(xh * gj[c] + lj[c]);
      const float dx = dz[c] * gj[c];
      h[c] = xh; t1 += dx; t2 += dx * xh;
    }
#if @NW@ > 1
    BSUM2_M(t1, t2, s2, s3, @NW@)
#else
    BSUM2_1(t1, t2, s2, s3)
#endif
    const float m1 = t1 * invn, m2 = t2 * invn;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      st_@ID@(dh, base + c * @T@, rs * (dz[c] * gj[c] - m1 - h[c] * m2));
#if @SUMS@
      ag[c] += dz[c] * h[c]; ab[c] += dz[c];
#endif
    }
#else
    float t2 = 0.f;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      const float xh = h[c] * rs;
      dz[c] = ld_@OD@(da, base + c * @T@) * dact_@ACT@(xh * gj[c]);
      const float dx = dz[c] * gj[c];
      h[c] = xh; t2 += dx * xh;
    }
#if @NW@ > 1
    BSUM_M(t2, s2, @NW@)
#else
    BSUM_1(t2, s2)
#endif
    const float m2 = t2 * invn;
    #pragma unroll
    for (int c = 0; c < @CPT@; ++c) {
      st_@ID@(dh, base + c * @T@, rs * (dz[c] * gj[c] - h[c] * m2));
#if @SUMS@
      ag[c] += dz[c] * h[c];
#endif
    }
#endif
#if @NW@ > 1
    if (RB > 1) __syncthreads();
#endif
  }
#if @SUMS@
  float* p = scr + (size_t)blockIdx.x * 2 * @N@ + tid;
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) {
    p[c * @T@] = ag[c];
#if @LN@
    p[@N@ + c * @T@] = ab[c];
#endif
  }
#endif
#endif
}
"""


def kid_of(kind: str, eps: float, dt: str, sums: bool, norm: str = "ln", n: int = 512) -> int | None:
    """The number of the kernel pair for an activation, epsilon, array type, with or without the column sums, norm, and width n."""
    if n not in NS:
        return None
    base = NS.index(n) * len(KINDS) * len(DTS) * 2
    for i, (k, e, nm) in enumerate(KINDS):
        if k == kind and abs(e - float(eps)) < 1e-12 and nm == norm and dt in DTS:
            return base + (i * len(DTS) + DTS.index(dt)) * 2 + int(bool(sums))
    return None


def c_text() -> str:
    """The CUDA C text of all kernel pairs across supported widths NS."""
    assert N % CPT == 0 and T % 32 == 0 and 32 <= T <= 1024 and RB >= 1, f"XS_LNK_CPT={CPT}: N / CPT must be a multiple of 32"
    ctype = {"bf16": "u16", "f32": "float"}
    io = {"bf16": ("bf16", "bf16"), "f32": ("f32", "f32"), "mix": ("f32", "bf16")}
    fast_math = int(os.environ.get("XS_LNK_FAST", "0"))  # 1: __expf / __fdividef / rsqrtf (matches xmimic xm_rms_silu)
    use_vec = int(os.environ.get("XS_LNK_VEC", "0"))  # 1: 128-bit uint4 (8 x bf16) vectorized loads/stores when cpt % 8 == 0
    parts = [f"#define XFAST {fast_math}\n" + _HEAD.replace("@RB@", str(RB))]
    for n in NS:
        cpt, th = _layout(n)
        for kind, eps, norm in KINDS:
            for dt in DTS:
                vec8 = int(bool(use_vec and dt == "bf16" and cpt % 8 == 0))
                vec4 = int(bool(use_vec and dt == "bf16" and cpt % 4 == 0 and cpt % 8 != 0))
                for sums in (0, 1):
                    rep = {"@K@": str(kid_of(kind, eps, dt, sums, norm, n)), "@N@": str(n), "@CPT@": str(cpt), "@T@": str(th), "@NW@": str(th // 32),
                           "@IT@": ctype[io[dt][0]], "@OT@": ctype[io[dt][1]], "@ID@": io[dt][0], "@OD@": io[dt][1],
                           "@ACT@": kind, "@EPS@": repr(float(eps)) + "f", "@SUMS@": str(sums), "@LN@": str(int(norm == "ln")), "@VEC8@": str(vec8), "@VEC4@": str(vec4)}  # fmt: skip
                    for tpl in (_FWD, _BWD):
                        for a, b in rep.items():
                            tpl = tpl.replace(a, b)
                        parts.append(tpl)
    # the layout constant RB gets the prefix X in the C text
    return re.sub(r"\b(RB)\b", r"X\1", "".join(parts))


def _load():
    global _LIB, _ERR, MODE
    if _LIB is not None or _ERR is not None:
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.environ.get("XSOMA_TAIL_LIB") or os.path.join(root, "native", "bin", "libxtk.so")
    lib = None
    try:
        if jax.default_backend() != "gpu":  # also initializes the backends, so the CUDA plugin is loaded
            raise RuntimeError("backend " + jax.default_backend())
        from . import tailk

        lib = ctypes.CDLL(path)
        lib.xtk_set_source2.argtypes = [ctypes.c_char_p]
        lib.xtk_last_error.restype = ctypes.c_char_p
        text = c_text()
        if os.environ.get("XS_LNK_DUMP"):
            with open(os.environ["XS_LNK_DUMP"], "w") as fh:
                fh.write(text)
        lib.xtk_set_source2(text.encode())
        for name, sym in (("xs_ln_fwd", lib.XtkLnFwd), ("xs_ln_bwd", lib.XtkLnBwd)):
            if os.environ.get("XS_TAIL_NOCB", "0") == "1":
                jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(sym), platform="CUDA")
                MODE = "plain"
            else:
                tailk._register_cmd_buffer(name, ctypes.cast(sym, ctypes.c_void_p).value)
                MODE = "cmd_buffer"
        # compile now and load every kernel into the CUDA context of EVERY card, in programs too small for a CUDA graph
        # (all kernels live in ONE module per CUDA context: the first call on a card compiles the text and loads the module,
        # a later first call of another kernel only looks its function up. XS_LNK_WARM_ALL=1 runs every pair once, as before.)
        # This loader runs WHILE A TRAINING PROGRAM IS TRACED: without ensure_compile_time_eval the small programs below are staged
        # into that trace as dead code and never run, and the first training call compiles and loads the module inside the clock.
        warm_all = os.environ.get("XS_LNK_WARM_ALL", "0") == "1"
        with jax.ensure_compile_time_eval():
            for dev in jax.devices():
                for kind, eps, norm in KINDS if warm_all else KINDS[:1]:
                    for dt in DTS if warm_all else DTS[:1]:
                        for sums in (False, True):
                            kid, jdt, adt = kid_of(kind, eps, dt, sums, norm), (jnp.bfloat16 if dt == "bf16" else F32), (F32 if dt == "f32" else jnp.bfloat16)
                            u, v = jax.device_put(jnp.zeros((2 * RB, N), jdt), dev), jax.device_put(jnp.ones((N,), F32), dev)
                            a = jax.jit(lambda u_, v_: _fwd(kid, u_, v_, v_, v_, adt))(u, v)  # noqa: B023
                            jax.block_until_ready(jax.jit(lambda a_, u_, v_: _bwd(kid, sums, a_, u_, v_, v_, v_))(a, u, v))  # noqa: B023
        _LIB = lib
        print(f"[lnk] LayerNorm / RMSNorm kernels: {MODE}, N {N}, {CPT} columns per thread, {T} threads per block, {RB} rows per block", flush=True)
    except Exception as e:  # noqa: BLE001
        _LIB, _ERR = None, repr(e) + ((" | " + lib.xtk_last_error().decode(errors="replace")) if lib is not None else "")
        print("[lnk] LayerNorm kernels NOT available:", _ERR[:600], flush=True)


def available() -> bool:
    _load()
    return _LIB is not None


def why_not() -> str:
    return _ERR or ("ok, registered as " + MODE)


def _dt(u_dtype, a_dtype) -> str | None:
    u, a = (("bf16" if x == jnp.bfloat16 else ("f32" if x == jnp.float32 else None)) for x in (u_dtype, a_dtype))
    return u if (u == a and u is not None) else ("mix" if (u == "f32" and a == "bf16") else None)


def ok(kind, eps, n, u_dtype, a_dtype, norm="ln") -> bool:
    """Can the kernels serve a layer of width n whose GEMM output has type u_dtype and whose activation leaves as a_dtype?"""
    if not (n in NS and _dt(u_dtype, a_dtype) is not None and kid_of(kind, eps, _dt(u_dtype, a_dtype), False, norm, n) is not None):
        return False
    if not available():
        raise RuntimeError("--lnk 1 needs native/bin/libxtk.so on a GPU (bash native/build_xtk.sh): " + why_not())
    return True


def _fwd(kid, u, b, g, lb, a_dtype):
    _, th = _layout(int(u.shape[1]))
    return jax.ffi.ffi_call("xs_ln_fwd", jax.ShapeDtypeStruct(u.shape, a_dtype))(u, b, g, lb, kid=np.int32(kid), rb=np.int32(RB), threads=np.int32(th))


def _bwd(kid, sums, da, u, b, g, lb):
    n = int(u.shape[1])
    _, th = _layout(n)
    sds, nb = jax.ShapeDtypeStruct, (-(-u.shape[0] // RB) if sums else 1)
    return jax.ffi.ffi_call("xs_ln_bwd", (sds(u.shape, u.dtype), sds((nb, 2, n), F32)))(da, u, b, g, lb, kid=np.int32(kid), rb=np.int32(RB), threads=np.int32(th))


@functools.lru_cache(maxsize=None)
def _op(kid: int, sums: bool, has_tap: bool, a_name: str):
    a_dtype = jnp.dtype(a_name)

    def back(res, da):
        u, b, g, lb = res
        dh, scr = _bwd(kid, sums, da, u, b, g, lb)
        dg, dlb = (scr[:, 0].sum(0), scr[:, 1].sum(0)) if sums else (jnp.zeros_like(g), jnp.zeros_like(lb))
        return dh, dh.astype(F32).sum(0), dg, dlb

    if has_tap:
        f = jax.custom_vjp(lambda u, tap, b, g, lb: _fwd(kid, u, b, g, lb, a_dtype))

        def bwd_tap(res, da):
            dh, db, dg, dlb = back(res, da)
            return dh, dh.astype(da.dtype), db, dg, dlb  # the tap has the activation's type (a cast only for the mixed types)

        f.defvjp(lambda u, tap, b, g, lb: (_fwd(kid, u, b, g, lb, a_dtype), (u, b, g, lb)), bwd_tap)
    else:
        f = jax.custom_vjp(lambda u, b, g, lb: _fwd(kid, u, b, g, lb, a_dtype))
        f.defvjp(lambda u, b, g, lb: (_fwd(kid, u, b, g, lb, a_dtype), (u, b, g, lb)), back)
    return f


def ln_act(kind, eps, u, tap, b, g, lb, sums: bool, a_dtype, norm="ln"):
    """a = a_dtype(act(LayerNorm(f32(u) + b) * g + lb)) for a GEMM output u of shape (B, N), with the kernels' backward pass.
    norm="rms": a = a_dtype(act(RMSNorm(f32(u) + b) * g)), lb is None (the kernel never reads its shift pointer).
    `tap` (zeros of u's shape and type, or None) receives the cotangent of u as well (fast.dense's tap for the deferred weight
    gradients). sums=False: the gain and shift gradients are NOT computed (zeros): only for stop-gradient'ed gain and shift."""
    kid = kid_of(kind, eps, _dt(u.dtype, a_dtype), sums, norm, int(u.shape[1]))
    b, g = b.astype(F32), g.astype(F32)
    lb = jax.lax.stop_gradient(g) if lb is None else lb.astype(F32)  # RMSNorm: any valid pointer, its cotangent is dropped
    f = _op(kid, bool(sums), tap is not None, jnp.dtype(a_dtype).name)
    return f(u, tap, b, g, lb) if tap is not None else f(u, b, g, lb)

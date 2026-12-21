"""Fused world-model input assembly + delay select/blend + normalize + bf16 CUDA FFI kernels (`XS_FUSED_WM_IN=1`).

Replaces 5-7 tiny XLA kernels per step (fwd and bwd) in `lean.imagine` and `lean.wm_rollout` with ONE command-buffer-compatible
CUDA kernel per direction, compiled by NVRTC through `native/xtk.cpp` (`xtk_set_source3`):
  xs_wmin_fwd       (Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf) -> x_in (B, D_body + nxi) bf16
  xs_wmin_bwd       (g_xin, a, al, delay_f, ii_b)                          -> (gFe, gS, ga, gal) f32
  xs_wmin_blend_bwd (g_xin, a, al, ap2, delay_f, ii_b)                     -> (gFe, gS, ga, gal, gap2) f32
  xs_wmin_fit_fwd   (Fe, S, q_tgt, xi, im, ii)                             -> x_in (B, D_body + nxi) bf16
  xs_wmin_fit_bwd   (g_xin, ii)                                            -> (gFe, gS) f32
"""

from __future__ import annotations

import ctypes
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import task

F32 = jnp.float32
BF16 = jnp.bfloat16
_LIB = _ERR = None
MODE = "none"

_SRC = r"""
typedef unsigned short wm_u16;
typedef unsigned int wm_u32;

__device__ __forceinline__ float wm_ld_bf16(const wm_u16* p, size_t i) { return __uint_as_float(((wm_u32)p[i]) << 16); }
__device__ __forceinline__ void wm_st_bf16(wm_u16* p, size_t i, float f) {
#if __CUDA_ARCH__ >= 800
  wm_u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  p[i] = r;
#else
  wm_u32 x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) { p[i] = (wm_u16)((x >> 31) ? 0xffc0u : 0x7fc0u); return; }
  x += 0x7fffu + ((x >> 16) & 1u);
  p[i] = (wm_u16)(x >> 16);
#endif
}

__device__ __forceinline__ void delay_weights(float delay, int use_blend, float dec, float& w0, float& w1, float& w2) {
  if (use_blend) {
    const float d = delay / dec;
    w0 = fminf(fmaxf(1.0f - d, 0.0f), 1.0f);
    w2 = fminf(fmaxf(d - 1.0f, 0.0f), 1.0f);
    w1 = 1.0f - w0 - w2;
  } else {
    w0 = (delay == 0.0f) ? 1.0f : 0.0f;
    w1 = 1.0f - w0;
    w2 = 0.0f;
  }
}

extern "C" __global__ void xs_wmin_fwd(
    const float* __restrict__ Fe, const float* __restrict__ S,
    const float* __restrict__ A, const float* __restrict__ AL, const float* __restrict__ AP2,
    const float* __restrict__ delay, const float* __restrict__ im_b, const float* __restrict__ ii_b,
    const float* __restrict__ def_q, const wm_u16* __restrict__ xi_bf, wm_u16* __restrict__ X,
    int B, int J, int ns, int nxi, int use_blend, float act_scale, float act_clip, float dec) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= B) return;
  const int FS = 13, SQ = 18;
  const int nF = FS + ns + 3, NS = SQ + 2 * J;
  const int d_body = FS + 2 * J + ns + J;
  const int d_in = d_body + nxi;
  const float* pFe = Fe + (size_t)row * nF;
  const float* pS = S + (size_t)row * NS;
  const float* pA = A + (size_t)row * J;
  const float* pAL = AL + (size_t)row * J;
  const float* pAP2 = AP2 + (size_t)row * J;
  const wm_u16* pXi = xi_bf + (size_t)row * nxi;
  wm_u16* qX = X + (size_t)row * d_in;
  float w0, w1, w2;
  delay_weights(delay[row], use_blend, dec, w0, w1, w2);
  for (int k = threadIdx.x; k < d_in; k += 32) {
    if (k < d_body) {
      float v;
      if (k < FS) {
        v = pFe[k];
      } else if (k < FS + 2 * J) {
        v = pS[SQ + (k - FS)];
      } else if (k < FS + 2 * J + ns) {
        v = pFe[FS + (k - FS - 2 * J)];
      } else {
        const int j = k - (FS + 2 * J + ns);
        const float raw = w0 * pA[j] + w1 * pAL[j] + (use_blend ? w2 * pAP2[j] : 0.0f);
        const float tgt = fminf(fmaxf(raw, -act_clip), act_clip);
        v = (def_q[j] + act_scale * tgt) - pS[SQ + j];
      }
      wm_st_bf16(qX, k, (v - im_b[k]) * ii_b[k]);
    } else {
      qX[k] = pXi[k - d_body];
    }
  }
}

extern "C" __global__ void xs_wmin_bwd(
    const wm_u16* __restrict__ GX, const float* __restrict__ A, const float* __restrict__ AL,
    const float* __restrict__ AP2, const float* __restrict__ delay, const float* __restrict__ ii_b,
    float* __restrict__ GFE, float* __restrict__ GS, float* __restrict__ GA, float* __restrict__ GAL,
    float* __restrict__ GAP2,
    int B, int J, int ns, int nxi, int use_blend, float act_scale, float act_clip, float dec) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= B) return;
  const int FS = 13, SQ = 18;
  const int nF = FS + ns + 3, NS = SQ + 2 * J;
  const int d_body = FS + 2 * J + ns + J;
  const int d_in = d_body + nxi;
  const int o_soles = FS + 2 * J, o_tgt = o_soles + ns;
  const wm_u16* pGX = GX + (size_t)row * d_in;
  const float* pA = A + (size_t)row * J;
  const float* pAL = AL + (size_t)row * J;
  const float* pAP2 = use_blend ? (AP2 + (size_t)row * J) : nullptr;
  float* qGFE = GFE + (size_t)row * nF;
  float* qGS = GS + (size_t)row * NS;
  float* qGA = GA + (size_t)row * J;
  float* qGAL = GAL + (size_t)row * J;
  float* qGAP2 = use_blend ? (GAP2 + (size_t)row * J) : nullptr;
  float w0, w1, w2;
  delay_weights(delay[row], use_blend, dec, w0, w1, w2);
  const int lane = threadIdx.x;
  if (lane < FS) qGFE[lane] = wm_ld_bf16(pGX, lane) * ii_b[lane];
  for (int i = lane; i < ns; i += 32) qGFE[FS + i] = wm_ld_bf16(pGX, o_soles + i) * ii_b[o_soles + i];
  if (lane < 3) qGFE[FS + ns + lane] = 0.0f;
  if (lane < SQ) qGS[lane] = 0.0f;
  for (int j = lane; j < J; j += 32) {
    const float gt = wm_ld_bf16(pGX, o_tgt + j) * ii_b[o_tgt + j];
    qGS[SQ + j] = wm_ld_bf16(pGX, FS + j) * ii_b[FS + j] - gt;
    qGS[SQ + J + j] = wm_ld_bf16(pGX, FS + J + j) * ii_b[FS + J + j];
    const float raw = w0 * pA[j] + w1 * pAL[j] + (use_blend ? w2 * pAP2[j] : 0.0f);
    const float m = (raw > -act_clip && raw < act_clip) ? (act_scale * gt) : 0.0f;
    qGA[j] = w0 * m;
    qGAL[j] = w1 * m;
    if (use_blend) qGAP2[j] = w2 * m;
  }
}

extern "C" __global__ void xs_wmin_fit_fwd(
    const float* __restrict__ Fe, const float* __restrict__ S, const float* __restrict__ q_tgt,
    const float* __restrict__ xi, const float* __restrict__ im, const float* __restrict__ ii,
    wm_u16* __restrict__ X, int B, int J, int ns, int nxi) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= B) return;
  const int FS = 13, SQ = 18;
  const int nF = FS + ns + 3, NS = SQ + 2 * J;
  const int o_soles = FS + 2 * J, o_tgt = o_soles + ns, d_body = o_tgt + J;
  const int d_in = d_body + nxi;
  const float* pFe = Fe + (size_t)row * nF;
  const float* pS = S + (size_t)row * NS;
  const float* pT = q_tgt + (size_t)row * J;
  const float* pXi = xi + (size_t)row * nxi;
  wm_u16* qX = X + (size_t)row * d_in;
  for (int k = threadIdx.x; k < d_in; k += 32) {
    float v;
    if (k < FS) v = pFe[k];
    else if (k < o_soles) v = pS[SQ + (k - FS)];
    else if (k < o_tgt) v = pFe[FS + (k - o_soles)];
    else if (k < d_body) v = pT[k - o_tgt] - pS[SQ + (k - o_tgt)];
    else v = pXi[k - d_body];
    wm_st_bf16(qX, k, (v - im[k]) * ii[k]);
  }
}

extern "C" __global__ void xs_wmin_fit_bwd(
    const wm_u16* __restrict__ GX, const float* __restrict__ ii,
    float* __restrict__ GFE, float* __restrict__ GS, int B, int J, int ns, int nxi) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= B) return;
  const int FS = 13, SQ = 18;
  const int nF = FS + ns + 3, NS = SQ + 2 * J;
  const int o_soles = FS + 2 * J, o_tgt = o_soles + ns;
  const int d_in = o_tgt + J + nxi;
  const wm_u16* pGX = GX + (size_t)row * d_in;
  float* qGFE = GFE + (size_t)row * nF;
  float* qGS = GS + (size_t)row * NS;
  const int lane = threadIdx.x;
  if (lane < FS) qGFE[lane] = wm_ld_bf16(pGX, lane) * ii[lane];
  for (int i = lane; i < ns; i += 32) qGFE[FS + i] = wm_ld_bf16(pGX, o_soles + i) * ii[o_soles + i];
  if (lane < 3) qGFE[FS + ns + lane] = 0.0f;
  if (lane < SQ) qGS[lane] = 0.0f;
  for (int j = lane; j < J; j += 32) {
    const float gt = wm_ld_bf16(pGX, o_tgt + j) * ii[o_tgt + j];
    qGS[SQ + j] = wm_ld_bf16(pGX, FS + j) * ii[FS + j] - gt;
    qGS[SQ + J + j] = wm_ld_bf16(pGX, FS + J + j) * ii[FS + J + j];
  }
}
"""


def _load():
    global _LIB, _ERR, MODE
    if _LIB is not None or _ERR is not None:
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.environ.get("XSOMA_TAIL_LIB") or os.path.join(root, "native", "bin", "libxtk.so")
    lib = None
    try:
        if jax.default_backend() != "gpu":
            raise RuntimeError("backend " + jax.default_backend())
        from . import tailk

        lib = ctypes.CDLL(path)
        lib.xtk_set_source3.argtypes = [ctypes.c_char_p]
        lib.xtk_last_error.restype = ctypes.c_char_p
        lib.xtk_set_source3(_SRC.encode())
        syms = (
            ("xs_wmin_fwd", lib.XtkWmInFwd),
            ("xs_wmin_bwd", lib.XtkWmInBwd),
            ("xs_wmin_blend_bwd", lib.XtkWmInBlendBwd),
            ("xs_wmin_fit_fwd", lib.XtkWmInFitFwd),
            ("xs_wmin_fit_bwd", lib.XtkWmInFitBwd),
        )
        for name, sym in syms:
            if os.environ.get("XS_TAIL_NOCB", "0") == "1":
                jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(sym), platform="CUDA")
                MODE = "plain"
            else:
                tailk._register_cmd_buffer(name, ctypes.cast(sym, ctypes.c_void_p).value)
                MODE = "cmd_buffer"
        # Warm NVRTC compile + module load into every device context outside the training clock
        with jax.ensure_compile_time_eval():
            for dev in jax.devices():
                B, J, ns, nxi = 32, task.J, 4, 8
                db = 13 + 3 * J + ns
                z = lambda sh, dt=F32: jax.device_put(jnp.zeros(sh, dt), dev)  # noqa: E731
                x = jax.jit(lambda Fe, S, a, xi, im, ii: _fit_fwd(Fe, S, a, xi, im, ii, J, ns, nxi))(
                    z((B, 13 + ns + 3)), z((B, 18 + 2 * J)), z((B, J)), z((B, nxi)), z((db + nxi,)), z((db + nxi,))
                )
                jax.block_until_ready(x)
        _LIB = lib
        print(f"[wmink] fused wm_in kernels: {MODE}, rpb={os.environ.get('XS_WMIN_RPB', '1')}", flush=True)
    except Exception as e:  # noqa: BLE001
        _LIB, _ERR = None, repr(e) + ((" | " + lib.xtk_last_error().decode(errors="replace")) if lib is not None else "")
        print("[wmink] fused wm_in kernels NOT available:", _ERR[:600], flush=True)


def available() -> bool:
    _load()
    return _LIB is not None


def why_not() -> str:
    return _ERR or ("ok, registered as " + MODE)


def _rpb(B: int) -> int:
    env = os.environ.get("XS_WMIN_RPB")
    if env:
        return max(1, min(32, int(env)))
    return 4 if B >= 1024 else 1


def _fwd(Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf, J: int, ns: int, nxi: int, use_blend: int):
    B, d_in = S.shape[0], 13 + 3 * J + ns + nxi
    return jax.ffi.ffi_call("xs_wmin_fwd", jax.ShapeDtypeStruct((B, d_in), BF16))(
        Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf,
        j=np.int32(J), ns=np.int32(ns), nxi=np.int32(nxi), use_blend=np.int32(use_blend),
        rpb=np.int32(_rpb(B)), act_scale=np.float32(task.ACTION_SCALE), act_clip=np.float32(task.ACTION_CLIP), dec=np.float32(task.DECIMATION),
    )


def _bwd(gx, a, al, delay_f, ii_b, J: int, ns: int, nxi: int):
    B, sds = gx.shape[0], jax.ShapeDtypeStruct
    out = (sds((B, 13 + ns + 3), F32), sds((B, 18 + 2 * J), F32), sds((B, J), F32), sds((B, J), F32))
    return jax.ffi.ffi_call("xs_wmin_bwd", out)(
        gx, a, al, delay_f, ii_b,
        j=np.int32(J), ns=np.int32(ns), nxi=np.int32(nxi),
        rpb=np.int32(_rpb(B)), act_scale=np.float32(task.ACTION_SCALE), act_clip=np.float32(task.ACTION_CLIP), dec=np.float32(task.DECIMATION),
    )


def _blend_bwd(gx, a, al, ap2, delay_f, ii_b, J: int, ns: int, nxi: int):
    B, sds = gx.shape[0], jax.ShapeDtypeStruct
    out = (sds((B, 13 + ns + 3), F32), sds((B, 18 + 2 * J), F32), sds((B, J), F32), sds((B, J), F32), sds((B, J), F32))
    return jax.ffi.ffi_call("xs_wmin_blend_bwd", out)(
        gx, a, al, ap2, delay_f, ii_b,
        j=np.int32(J), ns=np.int32(ns), nxi=np.int32(nxi),
        rpb=np.int32(_rpb(B)), act_scale=np.float32(task.ACTION_SCALE), act_clip=np.float32(task.ACTION_CLIP), dec=np.float32(task.DECIMATION),
    )


def _fit_fwd(Fe, S, q_tgt, xi, im, ii, J: int, ns: int, nxi: int):
    B, d_in = S.shape[0], 13 + 3 * J + ns + nxi
    return jax.ffi.ffi_call("xs_wmin_fit_fwd", jax.ShapeDtypeStruct((B, d_in), BF16))(
        Fe, S, q_tgt, xi, im, ii,
        j=np.int32(J), ns=np.int32(ns), nxi=np.int32(nxi), rpb=np.int32(_rpb(B)),
    )


def _fit_bwd(gx, ii, J: int, ns: int, nxi: int):
    B, sds = gx.shape[0], jax.ShapeDtypeStruct
    out = (sds((B, 13 + ns + 3), F32), sds((B, 18 + 2 * J), F32))
    return jax.ffi.ffi_call("xs_wmin_fit_bwd", out)(
        gx, ii, j=np.int32(J), ns=np.int32(ns), nxi=np.int32(nxi), rpb=np.int32(_rpb(B)),
    )


@functools.lru_cache(maxsize=None)
def _op(J: int, ns: int, nxi: int):
    def f_fwd(Fe, S, a, al, delay_f, im_b, ii_b, def_q, xi_bf):
        return _fwd(Fe, S, a, al, al, delay_f, im_b, ii_b, def_q, xi_bf, J, ns, nxi, 0), (a, al, delay_f, ii_b)

    def f_bwd(res, gx):
        a, al, delay_f, ii_b = res
        gFe, gS, ga, gal = _bwd(gx, a, al, delay_f, ii_b, J, ns, nxi)
        d_body = 13 + 3 * J + ns
        return (gFe, gS, ga, gal, jnp.zeros_like(delay_f), jnp.zeros_like(ii_b), jnp.zeros_like(ii_b),
                jnp.zeros((J,), F32), jnp.zeros((gx.shape[0], gx.shape[1] - d_body), BF16))

    op = jax.custom_vjp(lambda Fe, S, a, al, delay_f, im_b, ii_b, def_q, xi_bf: _fwd(Fe, S, a, al, al, delay_f, im_b, ii_b, def_q, xi_bf, J, ns, nxi, 0))
    op.defvjp(f_fwd, f_bwd)
    return op


@functools.lru_cache(maxsize=None)
def _op_blend(J: int, ns: int, nxi: int):
    def f_fwd(Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf):
        return _fwd(Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf, J, ns, nxi, 1), (a, al, ap2, delay_f, ii_b)

    def f_bwd(res, gx):
        a, al, ap2, delay_f, ii_b = res
        gFe, gS, ga, gal, gap2 = _blend_bwd(gx, a, al, ap2, delay_f, ii_b, J, ns, nxi)
        d_body = 13 + 3 * J + ns
        return (gFe, gS, ga, gal, gap2, jnp.zeros_like(delay_f), jnp.zeros_like(ii_b), jnp.zeros_like(ii_b),
                jnp.zeros((J,), F32), jnp.zeros((gx.shape[0], gx.shape[1] - d_body), BF16))

    op = jax.custom_vjp(lambda Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf: _fwd(Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf, J, ns, nxi, 1))
    op.defvjp(f_fwd, f_bwd)
    return op


@functools.lru_cache(maxsize=None)
def _op_fit(J: int, ns: int, nxi: int):
    def f_fwd(Fe, S, q_tgt, xi, im, ii):
        return _fit_fwd(Fe, S, q_tgt, xi, im, ii, J, ns, nxi), ii

    def f_bwd(ii, gx):
        gFe, gS = _fit_bwd(gx, ii, J, ns, nxi)
        d_body = 13 + 3 * J + ns
        return (gFe, gS, jnp.zeros((gx.shape[0], J), F32), jnp.zeros((gx.shape[0], gx.shape[1] - d_body), F32),
                jnp.zeros_like(ii), jnp.zeros_like(ii))

    op = jax.custom_vjp(lambda Fe, S, q_tgt, xi, im, ii: _fit_fwd(Fe, S, q_tgt, xi, im, ii, J, ns, nxi))
    op.defvjp(f_fwd, f_bwd)
    return op


def apply(Fe, S, a, al, ap2, delay_f, im_b, ii_b, def_q, xi_bf, use_blend: bool, ns: int):
    """Fused delay select/blend + clip + concat + normalize + bf16 for `lean.imagine`."""
    if not available():
        raise RuntimeError("XS_FUSED_WM_IN=1 needs native/bin/libxtk.so on a GPU (bash native/build_xtk.sh): " + why_not())
    J, nxi = a.shape[1], xi_bf.shape[1]
    if use_blend:
        return _op_blend(J, ns, nxi)(Fe, S, a.astype(F32), al.astype(F32), ap2.astype(F32), delay_f, im_b, ii_b, def_q, xi_bf)
    return _op(J, ns, nxi)(Fe, S, a.astype(F32), al.astype(F32), delay_f, im_b, ii_b, def_q, xi_bf)


def apply_fit(Fe, S, q_tgt, xi, im, ii, ns: int):
    """Fused wm_in concat + normalize + bf16 for `lean.wm_rollout`."""
    if not available():
        raise RuntimeError("XS_FUSED_WM_IN=1 needs native/bin/libxtk.so on a GPU (bash native/build_xtk.sh): " + why_not())
    J, nxi = q_tgt.shape[1], xi.shape[1]
    return _op_fit(J, ns, nxi)(Fe, S, q_tgt.astype(F32), xi.astype(F32), im, ii)

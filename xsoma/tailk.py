"""The one-kernel tail of the lean imagined step (`--fast 1 --kin 4`): lean.Lean.tail_raw as one own CUDA kernel per direction.

xsoma/tailgen.py writes the CUDA C text from the simulator's constants, native/xtk.cpp (built by native/build_xtk.sh) compiles
it with NVRTC and launches it on XLA's stream. The handlers are registered as command-buffer compatible, so the launches land
inside XLA's CUDA graphs. Not usable under jax.vmap (so not with --pi_grads above 1) and not on the plane terrain.
tools/check_tail.py compares the kernels with lean.Lean.tail_raw and its vector-Jacobian product on the GPU.
"""

from __future__ import annotations

import ctypes
import dataclasses
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import nets, tailgen, task

F32 = jnp.float32
_LIB = _ERR = _K = _FACTS = None
MODE = "none"


def _register_cmd_buffer(name: str, handler_addr: int) -> None:
    """Register an FFI handler for CUDA WITH the command-buffer trait through the plugin's PJRT FFI extension (the Python
    route of jaxlib 0.7.2 refuses traits for the CUDA plugin). After TRACK-LEARNER's xmimic/ffi_kernels.py."""
    import jax_plugins.xla_cuda12 as plug

    so = ctypes.CDLL(os.path.join(os.path.dirname(plug.__file__), "xla_cuda_plugin.so"))  # the handle JAX already holds
    so.GetPjrtApi.restype = ctypes.c_void_p
    api = so.GetPjrtApi()

    class Base(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("type", ctypes.c_int), ("next", ctypes.c_void_p)]

    class Args(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("target_name", ctypes.c_char_p), ("target_name_size", ctypes.c_size_t),
                    ("handler", ctypes.c_void_p), ("platform_name", ctypes.c_char_p), ("platform_name_size", ctypes.c_size_t),
                    ("traits", ctypes.c_uint32)]  # fmt: skip

    ext, seen = ctypes.cast(api + 8, ctypes.POINTER(ctypes.c_void_p))[0], []
    while ext:
        base = Base.from_address(ext)
        seen.append((base.type, base.struct_size))
        if base.type == 5 and base.struct_size == ctypes.sizeof(Base) + 3 * ctypes.sizeof(ctypes.c_void_p):
            break
        ext = base.next
    if not ext:
        raise RuntimeError(f"no PJRT FFI extension with register_handler (extensions: {seen})")
    fn = ctypes.cast(ext + ctypes.sizeof(Base) + 2 * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))[0]
    nm, pf = name.encode(), b"CUDA"
    args = Args(ctypes.sizeof(Args), nm, len(nm), handler_addr, pf, len(pf), 1)
    err = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(Args))(fn)(ctypes.byref(args))
    if err:
        raise RuntimeError(f"PJRT register_handler returned an error for {name}")


def consts_of(xs) -> tailgen.Consts:
    """The constants of the tail as plain Python numbers."""
    sim, kin = xs.sim, xs.sim.kin
    f = lambda a: [float(x) for x in np.asarray(a).reshape(-1)]  # noqa: E731
    order = [int(b) for b in kin.order]
    return tailgen.Consts(
        J=task.J, DT=float(task.DT), DRIFT_W=float(nets.DRIFT_W), x0=float(sim.x0), hs=float(sim.hs), order=order,
        parent={b: int(kin.parent[b]) for b in order}, pos={b: f(kin.pos[b]) for b in order},
        rot={b: [f(kin.rot[b][i]) for i in range(3)] for b in order}, axis={b: (f(kin.axis[b]) if kin.col[b] >= 0 else None) for b in order},
        col={b: int(kin.col[b]) for b in order}, out=[int(b) for b in kin.out], maxsplit=int(os.environ.get("XS_TAIL_SPLIT", "2")), solesplit=int(os.environ.get("XS_TAIL_SOLES", "1")), sole_bias=int(os.environ.get("XS_TAIL_SOLE_BIAS", "0")),
        coll_frame=[int(x) for x in sim.coll_frame], coll_local=[f(x) for x in sim.coll_local], coll_radius=f(sim.coll_radius),
        sole_frame=[int(x) for x in sim.sole_frame], sole_local=[f(x) for x in sim.sole_local], sole_radius=f(sim.sole_radius),
        rcfg={k: float(v) for k, v in dataclasses.asdict(sim.reward_cfg).items()}, term_tau=float(xs.cfg.term_tau),
        track_dense=float(xs.cfg.track_dense), close_feet_st=float(xs.cfg.close_feet_st), close_feet_bw=float(xs.cfg.close_feet_bw), close_feet_st_start=float(xs.cfg.close_feet_st_start), cur_init=float(sim.curriculum_cfg.initial), cur_max=float(sim.curriculum_cfg.max),
        strapdown=int(getattr(xs.cfg, "wm_strapdown", 0)), default_q=f(task.DEFAULT_Q), pose_w=f(task.POSE_W))  # fmt: skip


def _load(xs):
    global _LIB, _ERR, _K, _FACTS, MODE
    if _LIB is not None:  # the native module and its FFI names are process-global: never reuse one simulator's constants for another
        if vars(consts_of(xs)) != vars(_K):
            raise ValueError("the kernel tail was built for another simulator in this process: use a separate process")
        return
    if _ERR is not None:
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.environ.get("XSOMA_TAIL_LIB") or os.path.join(root, "native", "bin", "libxtk.so")
    try:
        if jax.default_backend() != "gpu":  # also initializes the backends, so the CUDA plugin is loaded
            raise RuntimeError("backend " + jax.default_backend())
        assert tuple(task.PENALTIES) == ("ang_vel_xy", "orientation", "action_rate", "pose", "close_feet_xy", "feet_ori"), "tailgen's penalty terms"
        assert xs.sim.terrain is not None, "the kernel tail needs the terrain table"
        K = consts_of(xs)
        text, facts = tailgen.c_text(K)
        if os.environ.get("XS_TAIL_DUMP"):
            with open(os.environ["XS_TAIL_DUMP"], "w") as fh:
                fh.write(text)
        lib = ctypes.CDLL(path)
        lib.xtk_set_source.argtypes = [ctypes.c_char_p]
        lib.xtk_last_error.restype = ctypes.c_char_p
        lib.xtk_set_source(text.encode())
        targets = [("xs_tail_fwd", lib.XtkTailFwd), ("xs_tail_bwd", lib.XtkTailBwd), ("xs_tail_wm_fwd", lib.XtkTailWmFwd), ("xs_tail_wm_bwd", lib.XtkTailWmBwd)]
        if facts.get("obs"):
            targets += [("xs_tail_obs_fwd", lib.XtkTailObsFwd), ("xs_tail_obs_bwd", lib.XtkTailObsBwd)]
        for name, sym in targets:
            if os.environ.get("XS_TAIL_NOCB", "0") == "1":
                jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(sym), platform="CUDA")
                MODE = "plain"
            else:
                _register_cmd_buffer(name, ctypes.cast(sym, ctypes.c_void_p).value)
                MODE = "cmd_buffer"
        _LIB, _K, _FACTS = lib, K, facts
        print("[tailk] kernel tail:", MODE, facts, flush=True)
        # compile now and load the module into the CUDA context of EVERY card, in a program too small for a CUDA graph.
        # This loader runs WHILE A TRAINING PROGRAM IS TRACED: without ensure_compile_time_eval the small program is staged into
        # that trace as dead code and never runs, and the first training call compiles and loads the module inside the clock.
        tiny = jax.jit(lambda S, y, a, cx, tab, C: fwd(S, y, a, a, cx, tab, C))
        with jax.ensure_compile_time_eval():
            for dev in jax.devices():
                z = lambda *s: jax.device_put(jnp.zeros(s, F32), dev)  # noqa: E731
                C = jax.device_put(jnp.concatenate((jnp.ones((2 * K.NY,), F32), jnp.asarray([1.0, 2.0, 2.0], F32))), dev)
                jax.block_until_ready(tiny(z(32, K.NS), z(32, K.NY), z(32, K.J), z(32, K.NCX), z(2, 2, 4), C))
    except Exception as e:  # noqa: BLE001
        _LIB, _ERR = None, repr(e) + ((" | " + _LIB.xtk_last_error().decode(errors="replace")) if _LIB is not None else "")


def available(xs) -> bool:
    _load(xs)
    return _LIB is not None


def why_not() -> str:
    return _ERR or ("ok, registered as " + MODE)


def fwd(S, y, a, a_last, cx, tab, C):
    """(S1, Fe, r, dn, EX) of the forward kernel."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.nF), F32), sds((B,), F32), sds((B,), F32), sds((B, K.nE), F32))
    return jax.ffi.ffi_call("xs_tail_fwd", out)(S, y, a, a_last, cx, tab, C, lanes=np.int32(K.L))


def bwd(S, y, S1, EX, a, a_last, cx, tab, C, gS1, gFe, gr, gdn):
    """(dS, dy, da, da_last): the reverse sweep of fwd for the cotangents of S1, Fe, r, dn."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.NY), F32), sds((B, K.J), F32), sds((B, K.J), F32))
    return jax.ffi.ffi_call("xs_tail_bwd", out)(S, y, S1, EX, a, a_last, cx, tab, C, gS1, gFe, gr, gdn, lanes=np.int32(K.L))


def pack_consts(tab, scale, out_std, out_mean):
    """The kernel's constant row C (compute it once, outside the scan)."""
    return jnp.concatenate((out_std.astype(F32), out_mean.astype(F32), jnp.stack((jnp.asarray(scale, F32), F32(tab.shape[0]), F32(tab.shape[1])))))


def make(xs):
    """tail(S, y, a, a_last, cx, (tab, C)) -> (S1, Fe, r, dn) with the kernels and their backward pass."""
    if not available(xs):
        raise RuntimeError("--kin 4 needs native/bin/libxtk.so on a GPU (bash native/build_xtk.sh): " + why_not())

    def core_fwd(S, y, a, a_last, cx, aux):
        tab, C = aux
        S1, Fe, r, dn, EX = fwd(S, y, a, a_last, cx, tab, C)
        return (S1, Fe, r, dn), (S, y, a, a_last, cx, aux, S1, EX)

    def core_bwd(res, ct):
        S, y, a, a_last, cx, aux, S1, EX = res
        tab, C = aux
        g = bwd(S, y, S1, EX, a, a_last, cx, tab, C, *ct)
        return (*g, jnp.zeros_like(cx), jax.tree.map(jnp.zeros_like, aux))

    core = jax.custom_vjp(lambda S, y, a, a_last, cx, aux: fwd(S, y, a, a_last, cx, *aux)[:4])
    core.defvjp(core_fwd, core_bwd)
    return lambda S, y, a, a_last, cx, aux: core(S, y.astype(F32), a.astype(F32), a_last.astype(F32), cx, aux)


def wm_fwd(S, y, tab, C):
    """(S1, Fe) of the lightweight world-model tail kernel (zero colliders, zero arms, zero reward/termination)."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.nF), F32))
    return jax.ffi.ffi_call("xs_tail_wm_fwd", out)(S, y, tab, C, lanes=np.int32(K.L_wm))


def wm_bwd(S, y, S1, tab, C, gS1, gFe):
    """(dS, dy) of the lightweight world-model tail kernel."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.NY), F32))
    return jax.ffi.ffi_call("xs_tail_wm_bwd", out)(S, y, S1, tab, C, gS1, gFe, lanes=np.int32(K.L_wm))


def make_wm(xs):
    """tail_wm(S, y, (tab, C)) -> (S1, Fe) with lightweight WM kernels and backward pass."""
    if not available(xs):
        raise RuntimeError("--kin 5 needs native/bin/libxtk.so on a GPU (bash native/build_xtk.sh): " + why_not())

    def core_fwd(S, y, aux):
        tab, C = aux
        S1, Fe = wm_fwd(S, y, tab, C)
        return (S1, Fe), (S, y, aux, S1)

    def core_bwd(res, ct):
        S, y, aux, S1 = res
        tab, C = aux
        gS, gy = wm_bwd(S, y, S1, tab, C, *ct)
        return gS, gy, jax.tree.map(jnp.zeros_like, aux)

    core = jax.custom_vjp(lambda S, y, aux: wm_fwd(S, y, *aux))
    core.defvjp(core_fwd, core_bwd)
    return lambda S, y, aux: core(S, y.astype(F32), aux)


def obs_fwd(S, y, a, a_last, cx, cxn, tab, C):
    """(S1, Fe, r, dn, EX, obs_bf16) of the fused tail+obs forward kernel."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    obs_w = 13 + 3 * K.J
    out = (sds((B, K.NS), F32), sds((B, K.nF), F32), sds((B,), F32), sds((B,), F32), sds((B, K.nE), F32), sds((B, obs_w), jnp.bfloat16))
    return jax.ffi.ffi_call("xs_tail_obs_fwd", out)(S, y, a, a_last, cx, cxn, tab, C, lanes=np.int32(K.L))


def obs_bwd(S, y, S1, EX, a, a_last, cx, cxn, tab, C, gS1, gFe, gr, gdn, gObs):
    """(dS, dy, da, da_last) of the fused tail+obs backward kernel."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.NY), F32), sds((B, K.J), F32), sds((B, K.J), F32))
    return jax.ffi.ffi_call("xs_tail_obs_bwd", out)(S, y, S1, EX, a, a_last, cx, cxn, tab, C, gS1, gFe, gr, gdn, gObs, lanes=np.int32(K.L))


def make_obs(xs):
    """tail_obs(S, y, a, a_last, cx, cxn, (tab, C)) -> (S1, Fe, r, dn, obs_bf16) with fused obs assembly/clip/bf16."""
    if not available(xs):
        raise RuntimeError("XS_TAIL_OBS=1 needs native/bin/libxtk.so on a GPU (bash native/build_xtk.sh): " + why_not())
    if not _FACTS.get("obs"):
        raise RuntimeError("XS_TAIL_OBS=1 was not set before tailk loaded; set XS_TAIL_OBS=1 before launching")

    def core_fwd(S, y, a, a_last, cx, cxn, aux):
        tab, C = aux
        S1, Fe, r, dn, EX, obs = obs_fwd(S, y, a, a_last, cx, cxn, tab, C)
        return (S1, Fe, r, dn, obs), (S, y, a, a_last, cx, cxn, aux, S1, EX)

    def core_bwd(res, ct):
        S, y, a, a_last, cx, cxn, aux, S1, EX = res
        tab, C = aux
        g = obs_bwd(S, y, S1, EX, a, a_last, cx, cxn, tab, C, ct[0], ct[1], ct[2], ct[3], ct[4].astype(jnp.bfloat16))
        return (*g, jnp.zeros_like(cx), jnp.zeros_like(cxn), jax.tree.map(jnp.zeros_like, aux))

    def _obs_p(S, y, a, a_last, cx, cxn, aux):
        o = obs_fwd(S, y, a, a_last, cx, cxn, *aux)
        return (*o[:4], o[5])

    core = jax.custom_vjp(_obs_p)
    core.defvjp(core_fwd, core_bwd)
    return lambda S, y, a, a_last, cx, cxn, aux: core(S, y.astype(F32), a.astype(F32), a_last.astype(F32), cx, cxn, aux)

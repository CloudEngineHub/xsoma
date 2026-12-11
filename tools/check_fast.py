"""Equality check of the fast learner (xsoma/fast.py) against train.XSoma.imagine on the GPU (xm campaign, TRACK-XSOMA).

It trains `warm` iterations with the reference programs, then compares on the same starts and keys:
  view   fast.view_state against sim.Sim.view_state on the simulator's states (largest absolute difference)
  fp32   loss and policy gradient of both with every matmul in float32 (the machinery alone; nets.BF16 = fast.BF16 = float32)
  bf16   the fast learner's bf16 gradient against the reference's fp32 gradient, next to the reference's own bf16 error

    python tools/check_fast.py [warm=260] [trials=2] [out=check_fast.json]
"""

import copy
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false").strip()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import xsoma.train as T  # noqa: E402
from xsoma import fast, nets  # noqa: E402
from xsoma.sim import unflatten  # noqa: E402


def flat(g):
    return np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree.leaves(g)])


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def main():
    warm, trials = int(kw.get("warm", 260)), int(kw.get("trials", 2))
    fields = {f.name: f for f in dataclasses.fields(T.Config)}  # every Config field is an argument (kin=5 lnk=1 wm_norm=rms pi_batch=512 ...)
    cfg = T.Config(**{"wm_eval": 0, **{k: type(fields[k].default)(v) for k, v in kw.items() if k in fields}})
    xs = T.XSoma(cfg)
    carry = xs.init(jax.random.PRNGKey(0))
    progs = xs.compile_programs(carry)
    for _ in range(cfg.warmup_steps):
        carry, _ = progs["collect"](carry)
    while int(carry["it"]) < warm:
        for _ in range(20):
            for name in ("collect", "wm", "pi"):
                carry, _ = progs[name](carry)
    env, buf, pi, wm, wm_b = carry["env"], carry["buf"], carry["pi"], carry["wm"], carry["wm_b"]
    heights = env.world.heights
    res = {"it": int(carry["it"]), "device": jax.devices()[0].device_kind}
    S = unflatten(env.data.qpos, env.data.qvel)
    v_ref = jax.jit(lambda S_, h: xs.sim.view_state(S_, h))(S, heights)
    v_fast = jax.jit(lambda S_, h: fast.view_state(xs.sim, S_, h))(S, heights)
    res["view_max_abs_diff"] = max(float(jnp.abs(a - b).max()) for a, b in zip(jax.tree.leaves(v_ref), jax.tree.leaves(v_fast)))
    res["view_max_abs_value"] = max(float(jnp.abs(a).max()) for a in jax.tree.leaves(v_ref))
    print("view", res["view_max_abs_diff"], "of values up to", res["view_max_abs_value"], flush=True)
    if cfg.kin:  # the lean step's features against the reference view
        from xsoma import lean

        Fl, fh, cl = jax.jit(lambda S_, h: lean.get(xs).features(S_, h))(S, heights)
        Fr = jnp.concatenate((nets.invariant_features(S, v_ref.height)[:, :13], v_ref.soles, T.task.projected_gravity(S[1])), -1)
        res["lean_feat_max_abs_diff"] = float(jnp.abs(Fl - Fr).max())
        res["lean_feat_diff_per_col"] = [float(x) for x in jnp.abs(Fl - Fr).max(0)]
        res["lean_foot_h_max_abs_diff"] = float(jnp.abs(fh - v_ref.foot_h).max())
        res["lean_clearance_max_abs_diff"] = float(jnp.abs(cl - v_ref.clearance).max())
        print("lean features", res["lean_feat_max_abs_diff"], "foot_h", res["lean_foot_h_max_abs_diff"], "clearance", res["lean_clearance_max_abs_diff"], flush=True)
    starts = jax.jit(xs.sample_starts)
    xs_d = copy.copy(xs)
    xs_d.cfg = dataclasses.replace(cfg, imag_remat="dots")
    names = [f"{i}/{k}" for i, layer in enumerate(pi) for k in sorted(layer)]
    out = {}
    for mode in ("fp32", "bf16"):
        nets.BF16 = fast.BF16 = jnp.float32 if mode == "fp32" else jnp.bfloat16
        jax.config.update("jax_default_matmul_precision", "float32" if mode == "fp32" else "bfloat16")
        ref = jax.jit(lambda *a: jax.value_and_grad(xs.imagine, has_aux=True)(*a))
        fst = jax.jit(lambda *a: fast.imagine_grad(xs, *a))
        ref_d = jax.jit(lambda *a: jax.value_and_grad(xs_d.imagine, has_aux=True)(*a))  # upstream flag --imag_remat dots
        fst_d = jax.jit(lambda *a: fast.imagine_grad(xs_d, *a))
        for tr in range(trials):
            k1, k2 = jax.random.split(jax.random.PRNGKey(100 + tr))
            args = (pi, wm, wm_b, starts(buf, k1), jax.random.split(k2, cfg.horizon), env.scale, heights)
            for name, fn in (("ref", ref), ("fast", fst), ("ref_dots", ref_d), ("fast_dots", fst_d)):
                (loss, aux), g = fn(*args)
                out[(mode, name, tr)] = (float(loss), {k: float(v) for k, v in aux.items()}, flat(g), [np.asarray(x, np.float64).ravel() for x in jax.tree.leaves(g)])
            print(mode, tr, "loss ref", out[(mode, "ref", tr)][0], "fast", out[(mode, "fast", tr)][0], flush=True)
        if cfg.kin >= 2:  # the world-model loss and its gradient with the lean rollout against the reference rollout
            xs_ref = copy.copy(xs)
            xs_ref.cfg = dataclasses.replace(cfg, kin=0)
            w = jax.jit(lambda b_, k_: T.rb.sample_windows(b_, k_, cfg.wm_batch, cfg.wm_window))(buf, jax.random.PRNGKey(7))
            f0 = jax.jit(lambda *a: jax.value_and_grad(xs_ref.wm_loss, has_aux=True)(*a))
            f1 = jax.jit(lambda *a: xs.wm_vg(*a))  # the plain gradient, or the deferred form with wm_defer=1
            (l0, _), g0 = f0(wm, wm_b, w, heights)
            (_, _), g0b = f0(wm, wm_b, w, heights)
            (l1, _), g1 = f1(wm, wm_b, w, heights)
            res[f"wm_{mode}"] = {"loss_ref": float(l0), "loss_lean": float(l1), "grad_rel_err_lean_vs_ref": rel(flat(g1), flat(g0)),
                                 "grad_rel_err_ref_repeat": rel(flat(g0b), flat(g0)), "grad_cos": cos(flat(g1), flat(g0))}  # fmt: skip
            print("wm", mode, res[f"wm_{mode}"], flush=True)
    res["trials"] = []
    for tr in range(trials):
        r32, f32, r16, f16 = (out[(m, n, tr)] for m in ("fp32", "bf16") for n in ("ref", "fast"))
        res["trials"].append({
            "loss_ref_fp32": r32[0], "loss_fast_fp32": f32[0], "loss_ref_bf16": r16[0], "loss_fast_bf16": f16[0],
            "aux_ref_fp32": r32[1], "aux_fast_fp32": f32[1],
            "fp32_grad_rel_err_fast_vs_ref": rel(f32[2], r32[2]), "fp32_grad_cos": cos(f32[2], r32[2]),
            "fp32_grad_rel_err_per_leaf": {n: rel(a, b) for n, a, b in zip(names, f32[3], r32[3])},
            "bf16_ref_own_err_vs_ref_fp32": rel(r16[2], r32[2]), "bf16_fast_err_vs_ref_fp32": rel(f16[2], r32[2]),
            "bf16_fast_vs_ref_bf16": rel(f16[2], r16[2]), "bf16_cos_fast_vs_ref_fp32": cos(f16[2], r32[2]), "bf16_cos_ref_vs_ref_fp32": cos(r16[2], r32[2]),
            "grad_norm_ref_fp32": float(np.linalg.norm(r32[2])),
            **{f"{m}_{n}_vs_ref_{m}": {"loss": out[(m, n, tr)][0], "grad_rel_err": rel(out[(m, n, tr)][2], out[(m, "ref", tr)][2])}
               for m in ("fp32", "bf16") for n in ("ref_dots", "fast_dots")},
            **{f"bf16_{n}_err_vs_ref_fp32": rel(out[("bf16", n, tr)][2], r32[2]) for n in ("ref_dots", "fast_dots")}})  # fmt: skip
    print(json.dumps(res, indent=1), flush=True)
    with open(kw.get("out", "check_fast.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

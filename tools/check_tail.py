"""Check and timing of the one-kernel tail (xsoma/tailk.py, `--kin 4`) against lean.Lean.tail_raw on the GPU (TRACK-XSOMA).

On simulator states after `steps` collection steps and random world-model outputs, actions and cotangents:
  forward   S1, Fe, r, dn of the kernel against tail_raw (largest absolute difference per output)
  backward  the kernel's cotangents of S, y, a, a_last against jax.vjp of tail_raw (relative error, and the share of rows
            whose error is above 1e-3: rows where a discrete choice flips under a rounding difference)
  time      microseconds per call inside one compiled loop of `reps` calls (kernel pair against the JAX pair)

    python tools/check_tail.py [steps=60] [rows=2048] [reps=256] [yscale=0.05] [out=check_tail.json]
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false").strip()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import xsoma.train as T  # noqa: E402
from xsoma import lean, nets, tailk, task  # noqa: E402
from xsoma.sim import unflatten  # noqa: E402


def main():
    steps, B, reps = int(kw.get("steps", 60)), int(kw.get("rows", 2048)), int(kw.get("reps", 256))
    cfg = T.Config(wm_eval=0, kin=4)
    xs = T.XSoma(cfg)
    carry = xs.init(jax.random.PRNGKey(0))
    progs = xs.compile_programs(carry)
    for _ in range(steps):
        carry, _ = progs["collect"](carry)
    env, wm_b = carry["env"], carry["wm_b"]
    heights, ln, J = env.world.heights, lean.get(xs), task.J
    t0 = time.time()
    ok = tailk.available(xs)
    res = {"device": jax.devices()[0].device_kind, "available": ok, "why": tailk.why_not(), "load_s": round(time.time() - t0, 1), "facts": tailk._FACTS}
    print("[tail]", res, flush=True)
    assert ok, tailk.why_not()
    S = lean.pack_state(unflatten(env.data.qpos, env.data.qvel))[:B]
    ks = jax.random.split(jax.random.PRNGKey(1), 12)
    nrm = lambda k, shape, s=1.0: s * jax.random.normal(k, shape, jnp.float32)  # noqa: E731
    y, a, al = nrm(ks[0], (B, 12 + 2 * J), float(kw.get("yscale", 0.05))), nrm(ks[1], (B, J), 0.5), nrm(ks[2], (B, J), 0.5)
    ph = jax.random.uniform(ks[3], (B, 2), minval=0.0, maxval=6.28)
    cx = jnp.concatenate((jax.random.uniform(ks[4], (B, 3), minval=-1.0, maxval=1.0), jnp.cos(ph), jnp.sin(ph), jax.random.uniform(ks[5], (B, 2), maxval=0.1), nrm(ks[6], (B, 2 * J), 0.01)), -1)
    tab, scale = ln.table(heights), jnp.float32(0.7)
    out_std, out_mean = nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"]
    C = jax.jit(tailk.pack_consts)(tab, scale, out_std, out_mean)
    raw = lambda S_, y_, a_, al_: ln.tail_raw(S_, y_, a_, al_, cx, tab, scale, out_std, out_mean)  # noqa: E731
    o_ref = jax.jit(raw)(S, y, a, al)
    o_ker = jax.jit(lambda *z: tailk.fwd(*z, cx, tab, C))(S, y, a, al)
    for name, r_, k_ in zip(("S1", "Fe", "r", "dn"), o_ref, o_ker):
        res[f"fwd_{name}_max_abs_diff"], res[f"fwd_{name}_max_abs"] = float(jnp.abs(r_ - k_).max()), float(jnp.abs(r_).max())
    res["dn_rows_differ"], res["dn_mean"] = int((o_ref[3] != o_ker[3]).sum()), float(o_ref[3].mean())
    print("[tail] forward", {k: v for k, v in res.items() if k.startswith(("fwd", "dn"))}, flush=True)
    ct = (nrm(ks[7], (B, 18 + 2 * J)), nrm(ks[8], o_ref[1].shape), nrm(ks[9], (B,)), nrm(ks[10], (B,)))
    g_ref = jax.jit(lambda S_, y_, a_, al_, ct_: jax.vjp(raw, S_, y_, a_, al_)[1](ct_))(S, y, a, al, ct)
    g_ker = jax.jit(lambda S_, y_, S1, EX, a_, al_, ct_: tailk.bwd(S_, y_, S1, EX, a_, al_, cx, tab, C, *ct_))(S, y, o_ker[0], o_ker[4], a, al, ct)
    for name, r_, k_ in zip(("S", "y", "a", "a_last"), g_ref, g_ker):
        r64, k64 = np.asarray(r_, np.float64), np.asarray(k_, np.float64)
        rows = np.linalg.norm(k64 - r64, axis=1) / np.maximum(np.linalg.norm(r64, axis=1), 1e-30)
        good = rows < 1e-3
        res[f"bwd_{name}"] = {"rel_err": float(np.linalg.norm(k64 - r64) / max(np.linalg.norm(r64), 1e-30)), "rows_above_1e-3": int((~good).sum()),
                              "rel_err_good_rows": float(np.linalg.norm((k64 - r64)[good]) / max(np.linalg.norm(r64[good]), 1e-30)),
                              "nan_ref": int(np.isnan(r64).sum()), "nan_ker": int(np.isnan(k64).sum())}  # fmt: skip
        print("[tail] backward", name, res[f"bwd_{name}"], flush=True)

    def loop(pair):  # reps calls in one program, each fed by the last one's result
        def body(c, _):
            S_, g_ = c
            return pair(S_, g_), None

        return jax.jit(lambda S_, g_: jax.lax.scan(body, (S_, g_), None, length=reps)[0])

    def k_pair(S_, g_):
        S1, Fe, r, dn, EX = tailk.fwd(S_, y, a, al, cx, tab, C)
        gS = tailk.bwd(S_, y, S1, EX, a, al, cx, tab, C, g_, ct[1], ct[2], ct[3])[0]
        return S + 1e-3 * jnp.tanh(S1 - S), ct[0] + 1e-3 * jnp.tanh(gS)

    def j_pair(S_, g_):
        (S1, Fe, r, dn), vjp = jax.vjp(lambda s_: raw(s_, y, a, al), S_)
        return S + 1e-3 * jnp.tanh(S1 - S), ct[0] + 1e-3 * jnp.tanh(vjp((g_, ct[1], ct[2], ct[3]))[0])

    def k_fwd(S_, g_):
        return S + 1e-3 * jnp.tanh(tailk.fwd(S_, y, a, al, cx, tab, C)[0] - S), g_

    for name, pair in (("kernel_pair", k_pair), ("kernel_fwd", k_fwd), ("jax_pair", j_pair)):
        fn = loop(pair)
        jax.block_until_ready(fn(S, ct[0]))
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(S, ct[0]))
            best = min(best, time.perf_counter() - t0)
        res[f"us_per_call_{name}"] = round(best / reps * 1e6, 1)
        print("[tail] time", name, res[f"us_per_call_{name}"], "us per call (each call also holds 2 small glue kernels)", flush=True)
    with open(kw.get("out", "check_tail.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[tail] DONE", flush=True)


if __name__ == "__main__":
    main()

"""Check and timing of the LayerNorm / RMSNorm kernels (xsoma/lnk.py, `--lnk 1`) against fast.LN_ACT and fast.RMS_ACT on the
GPU (TRACK-XSOMA).

For both layer kinds (silu with eps 1e-5 = world model, elu with eps 1e-6 = policy) and both array types (bf16, f32), on
random GEMM outputs u (B, 512), biases, gains, shifts and cotangents:
  forward   a of the kernel against  type(act(LayerNorm(f32(u) + bias) * gain + shift))  (largest difference, share of
            elements that are bit-equal)
  backward  the kernel's cotangent of u and its gain and shift gradients against jax.vjp of the same expression
  time      microseconds per call inside one compiled loop of `reps` calls (kernel pair against the JAX pair)

    python tools/check_lnk.py [rows=2048] [reps=256] [time=1] [out=check_lnk.json]      (time=0: no timing loops)
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xsoma import fast, lnk  # noqa: E402

F32 = jnp.float32


def main():
    B, reps, N = int(kw.get("rows", 2048)), int(kw.get("reps", 256)), lnk.N
    t0 = time.time()
    ok = lnk.available()
    res = {"device": jax.devices()[0].device_kind, "available": ok, "why": lnk.why_not(), "load_s": round(time.time() - t0, 1), "rows": B, "cpt": lnk.CPT, "rb": lnk.RB}
    print("[lnk]", res, flush=True)
    assert ok, lnk.why_not()
    ks = jax.random.split(jax.random.PRNGKey(3), 8)
    for kind, eps, norm in lnk.KINDS:
        for dt in lnk.DTS:
            rms = norm == "rms"
            jdt, udt = (F32 if dt == "f32" else jnp.bfloat16), (jnp.bfloat16 if dt == "bf16" else F32)  # types of a and of u
            u = (1.5 * jax.random.normal(ks[0], (B, N), F32)).astype(udt)
            b, g, lb = 0.2 * jax.random.normal(ks[1], (N,), F32), 1 + 0.2 * jax.random.normal(ks[2], (N,), F32), 0.2 * jax.random.normal(ks[3], (N,), F32)
            da = jax.random.normal(ks[4], (B, N), F32).astype(jdt)
            tap = jnp.zeros((B, N), jdt)

            def ref(u_, b_, g_, lb_):
                if rms:  # noqa: B023
                    return fast.RMS_ACT[kind](u_.astype(F32) + b_, g_, eps).astype(jdt) + 0.0 * lb_.sum().astype(jdt)  # noqa: B023
                return fast.LN_ACT[kind](u_.astype(F32) + b_, g_, lb_, eps).astype(jdt)  # noqa: B023

            def ker(u_, tap_, b_, g_, lb_):
                return lnk.ln_act(kind, eps, u_, tap_, b_, g_, None if rms else lb_, True, jdt, norm) + (0.0 * lb_.sum().astype(jdt) if rms else 0.0)  # noqa: B023

            a_ref, a_ker = jax.jit(ref)(u, b, g, lb), jax.jit(ker)(u, tap, b, g, lb)
            r64, k64 = np.asarray(a_ref.astype(F32), np.float64), np.asarray(a_ker.astype(F32), np.float64)
            tag = f"{kind}_{norm}_{dt}"
            res[tag] = {"fwd_max_abs_diff": float(np.abs(r64 - k64).max()), "fwd_max_abs": float(np.abs(r64).max()), "fwd_bit_equal_share": float((r64 == k64).mean()),
                        "fwd_nan": int(np.isnan(k64).sum())}  # fmt: skip
            g_ref = jax.jit(lambda u_, b_, g_, lb_, da_: jax.vjp(ref, u_, b_, g_, lb_)[1](da_))(u, b, g, lb, da)  # noqa: B023
            g_ker = jax.jit(lambda u_, tap_, b_, g_, lb_, da_: jax.vjp(ker, u_, tap_, b_, g_, lb_)[1](da_))(u, tap, b, g, lb, da)  # noqa: B023
            g_ker = (g_ker[0], g_ker[2], g_ker[3], g_ker[4], g_ker[1])
            for name, r_, k_ in zip(("du", "dbias", "dgain", "dshift", "dtap_vs_du"), (*g_ref, g_ref[0]), g_ker):
                if rms and name == "dshift":
                    continue
                r64, k64 = np.asarray(r_.astype(F32), np.float64), np.asarray(k_.astype(F32), np.float64)
                res[tag][f"bwd_{name}_rel_err"] = float(np.linalg.norm(k64 - r64) / max(np.linalg.norm(r64), 1e-30))
            res[tag]["bwd_du_bit_equal_share"] = float((np.asarray(g_ref[0].astype(F32)) == np.asarray(g_ker[0].astype(F32))).mean())
            print("[lnk]", tag, res[tag], flush=True)

            if kw.get("time", "1") == "0":
                continue

            def loop(pair):  # reps calls in one program, each fed by the last one's result
                return jax.jit(lambda u_, d_: jax.lax.scan(lambda c, _: (pair(*c), None), (u_, d_), None, length=reps)[0])

            def k_pair(u_, d_):
                a_, vjp = jax.vjp(lambda z: lnk.ln_act(kind, eps, z, None, b, g, None if rms else lb, False, jdt, norm), u_)  # noqa: B023
                return a_.astype(udt), vjp(d_)[0].astype(jdt)  # noqa: B023

            def k_pair_sums(u_, d_):
                a_, vjp = jax.vjp(lambda z, g_, lb_: lnk.ln_act(kind, eps, z, None, b, g_, None if rms else lb_, True, jdt, norm) + (0.0 * lb_.sum().astype(jdt) if rms else 0.0), u_, g, lb)  # noqa: B023
                du, dg, dlb = vjp(d_)
                return a_.astype(udt), (du + (dg + dlb).astype(udt)[None]).astype(jdt)  # noqa: B023

            def j_pair(u_, d_):
                a_, vjp = jax.vjp(lambda z: ref(z, b, g, lb), u_)  # noqa: B023
                return a_.astype(udt), vjp(d_)[0].astype(jdt)

            def j_pair_sums(u_, d_):
                a_, vjp = jax.vjp(lambda z, g_, lb_: ref(z, b, g_, lb_), u_, g, lb)  # noqa: B023
                du, dg, dlb = vjp(d_)
                return a_.astype(udt), (du + (dg + dlb).astype(udt)[None]).astype(jdt)  # noqa: B023

            for name, pair in (("kernel_pair", k_pair), ("kernel_pair_sums", k_pair_sums), ("jax_pair", j_pair), ("jax_pair_sums", j_pair_sums)):
                fn = loop(pair)
                jax.block_until_ready(fn(u, da))
                best = 1e9
                for _ in range(5):
                    t0 = time.perf_counter()
                    jax.block_until_ready(fn(u, da))
                    best = min(best, time.perf_counter() - t0)
                res[tag][f"us_per_call_{name}"] = round(best / reps * 1e6, 2)
            print("[lnk] time", tag, {k: v for k, v in res[tag].items() if k.startswith("us_")}, flush=True)
    with open(kw.get("out", "check_lnk.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[lnk] DONE", flush=True)


if __name__ == "__main__":
    main()

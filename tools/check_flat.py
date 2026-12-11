"""Equality check of `--ring 1` and `--flat 1` against the programs without them, on the GPU (xm campaign, TRACK-XSOMA).

It trains `warm` iterations with the reference programs (the config given on the command line, default --fast 1), then runs on
the SAME training state, as programs that do not donate their input:
  ref       collect, wm, pi as they are (branch and loop around the policy updates, statistics returned), twice (run-to-run floor)
  ring      the same three with --ring 1 (statistics in the ring of the training state)
  flat      pi with --flat 1 --imag_unroll U, and with --ring 1 on top
and the special cases of the policy program: an iteration before wm_only_iters (also the idle program), and a failed
world-model gate. It reports the largest absolute difference and the largest difference relative to the leaf's largest value,
over all returned state leaves and over the statistics.

    python tools/check_flat.py [warm=210] [unroll=4] [mode=bf16|fp32] [out=check_flat.json] [any Config field]=value

mode=fp32 compares with every matmul in float32. With bf16 matmuls and two updates per program, a last-digit difference of the
first update changes the bf16 roundings of the second rollout, so the second update differs at bf16's own noise level; the clean
comparisons are pi_updates=1 (bf16) and mode=fp32.
"""

import copy
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false").strip()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import xsoma.train as T  # noqa: E402

PI_KEYS = ("pi", "opt_pi", "avg", "gn_ema", "nonfinite", "key", "it")
COL_KEYS = ("buf", "wm_b", "env_steps", "key", "it")
WM_KEYS = ("wm", "opt_wm", "wm_ema", "wm_ok", "key", "it")


def diff(a, b):
    """(largest absolute difference, largest difference relative to the leaf's largest absolute value) over two equal trees."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb), (len(la), len(lb))
    mx, rl = 0.0, 0.0
    for x, y in zip(la, lb):
        x, y = np.asarray(x).astype(np.float64), np.asarray(y).astype(np.float64)
        if not x.size:
            continue
        d = float(np.abs(x - y).max())
        mx, rl = max(mx, d), max(rl, d / max(float(np.abs(y).max()), 1e-30))
    return [mx, rl]


def main():
    warm, U = int(kw.get("warm", 210)), int(kw.get("unroll", 4))
    fields = {f.name: f for f in dataclasses.fields(T.Config)}
    over = {k: type(fields[k].default)(v) for k, v in kw.items() if k in fields}
    cfg = T.Config(**{"wm_eval": 0, "fast": 1, **over})
    xs = T.XSoma(cfg)
    carry = xs.init(jax.random.PRNGKey(cfg.seed))
    progs = xs.compile_programs(carry)
    for _ in range(cfg.warmup_steps):
        carry, _ = progs["collect"](carry)
    while int(carry["it"]) < warm:
        for name in ("collect", "wm", "pi"):
            carry, _ = progs[name](carry)
    jax.block_until_ready(carry)
    mode = kw.get("mode", "bf16")
    if mode == "fp32":  # every matmul in float32 from here on: the machinery alone, without bf16's rounding noise
        from xsoma import fast, nets

        nets.BF16 = fast.BF16 = jnp.float32
        jax.config.update("jax_default_matmul_precision", "float32")
    res = {"mode": mode, "it": int(carry["it"]), "device": jax.devices()[0].device_kind, "config": dataclasses.asdict(cfg), "unroll": U}
    print("state at iteration", res["it"], flush=True)

    def variant(**ch):
        x = copy.copy(xs)
        x.cfg = dataclasses.replace(cfg, **ch)
        x.stat_spec = {}
        return x

    ring0 = jnp.zeros((cfg.log_every, len(T.RING_SLOT), T.RING_W), jnp.float32)
    xr, xf, xfr = variant(ring=1), variant(flat=1, imag_unroll=U), variant(flat=1, ring=1, imag_unroll=U)

    def env_part(out):
        e = out["env"]
        return {"qpos": e.data.qpos, "qvel": e.data.qvel, "obs": e.obs}

    jitted = {}

    def call(x, name, cr, keys, with_env=False):
        """Run program `name` of the variant x on the carry cr (not donated): (state part, statistics, seconds of the 2nd call)."""
        if (id(x), name) not in jitted:
            jitted[(id(x), name)] = jax.jit(getattr(x, name))
        fn = jitted[(id(x), name)]
        if x.cfg.ring:
            cr = {**cr, "ring": ring0}
        out, st = fn(cr)
        jax.block_until_ready(out)
        t = time.perf_counter()
        out, st = fn(cr)
        jax.block_until_ready(out)
        dt = time.perf_counter() - t
        if x.cfg.ring:
            prog = "pi" if name == "pi_idle" else name.split("_")[0]
            st = T.ring_rows(x, np.asarray(out["ring"]), (prog,))[int(cr["it"]) % cfg.log_every][prog]
        part = {k: out[k] for k in keys}
        if with_env:
            part["env"] = env_part(out)
        return jax.device_get(part), jax.device_get(st), dt

    cases = {}

    def compare(label, ref, new):
        cases[label] = {"state": diff(new[0], ref[0]), "stats": diff(new[1], ref[1]), "ms_ref": 1e3 * ref[2], "ms_new": 1e3 * new[2]}
        print(f"{label:34s} state abs {cases[label]['state'][0]:.3e} rel {cases[label]['state'][1]:.3e} | stats abs {cases[label]['stats'][0]:.3e} "
              f"rel {cases[label]['stats'][1]:.3e} | {1e3 * ref[2]:.1f} ms ref, {1e3 * new[2]:.1f} ms new", flush=True)

    # collection: MuJoCo Warp writes into the simulator state it is given (MEASURED 12-09: two calls on the same carry differ
    # like two steps), so a second call cannot be compared. One call returns the statistics AND writes them into the ring:
    # the ring read back must equal them (the ring changes nothing but where the statistics go).
    def collect_both(cr):
        out, st = xs.collect_iter(cr)
        out2, _ = xr.ring_out("collect", {**out, "ring": ring0}, st, cr["it"])
        return st, out2["ring"]

    st_c, ring_c = jax.device_get(jax.jit(collect_both)(carry))
    back = T.ring_rows(xr, ring_c, ("collect",))[int(carry["it"]) % cfg.log_every]["collect"]
    cases["collect: ring read back"] = {"state": [0.0, 0.0], "stats": diff(back, st_c), "ms_ref": 0.0, "ms_new": 0.0}
    print("collect: ring read back, stats abs %.3e rel %.3e, %d values" % (*cases["collect: ring read back"]["stats"], sum(np.size(x) for x in jax.tree.leaves(st_c))), flush=True)
    # world-model fits: the same program with and without the ring
    ref_w = call(xs, "wm_iter", carry, WM_KEYS)
    compare("wm: ref again (floor)", ref_w, call(xs, "wm_iter", carry, WM_KEYS))
    compare("wm: ring", ref_w, call(xr, "wm_iter", carry, WM_KEYS))
    # the policy program in its three situations
    situations = {"update": carry, "before wm_only_iters": {**carry, "it": jnp.asarray(7, jnp.int32)}, "wm gate closed": {**carry, "wm_ok": jnp.asarray(False)}}
    for sit, cr in situations.items():
        ref_p = call(xs, "pi_iter", cr, PI_KEYS)
        if sit == "update":
            compare(f"pi {sit}: ref again (floor)", ref_p, call(xs, "pi_iter", cr, PI_KEYS))
            res["update_stats_ref"] = {k: float(v) for k, v in ref_p[1].items()}
        compare(f"pi {sit}: ring", ref_p, call(xr, "pi_iter", cr, PI_KEYS))
        compare(f"pi {sit}: flat unroll {U}", ref_p, call(xf, "pi_iter", cr, PI_KEYS))
        compare(f"pi {sit}: flat ring unroll {U}", ref_p, call(xfr, "pi_iter", cr, PI_KEYS))
        if sit == "before wm_only_iters":
            compare(f"pi {sit}: idle program", ref_p, call(xf, "pi_idle", cr, PI_KEYS))
            compare(f"pi {sit}: idle program, ring", ref_p, call(xfr, "pi_idle", cr, PI_KEYS))
    res["cases"] = cases
    res["worst_state_rel"] = max(c["state"][1] for c in cases.values())
    res["worst_stats_rel"] = max(c["stats"][1] for c in cases.values())
    print("worst relative difference: state", res["worst_state_rel"], "statistics", res["worst_stats_rel"], flush=True)
    with open(kw.get("out", "check_flat.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

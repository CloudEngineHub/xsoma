"""The simulator step on NablaEngine (SimCfg.physics="nabla") against the MuJoCo Warp reference, on one GPU.

    python tools/check_nabla.py [n=4096] [steps=100] [reps=3] [scale=0.5] [sigma=0.5] [mode=analytic] [terrain=mix|plane] [warm=25]
                                [out=check_nabla.json]

  A. speed: ms per task step of all envs (sim.Sim.step under random actions), both engines.
  B. one policy step of physics from the SAME states (the start states, and the states after `warm` task steps of the reference
     under random actions), with the start-up randomization and random PD targets: joint, root and velocity error, and the
     contact terminations of both engines on these states.
  C. statistics of `steps` task steps of each engine alone, same action noise: reward, episode ends, physics failures.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xsoma import task  # noqa: E402
from xsoma.sim import NbData, Sim, SimCfg  # noqa: E402


def quant(x, qs=(50, 90, 99, 100)):
    return [float(np.percentile(np.asarray(x), k)) for k in qs]


def main():
    n, steps, reps, sigma = int(kw.get("n", 4096)), int(kw.get("steps", 100)), int(kw.get("reps", 3)), float(kw.get("sigma", 0.5))
    warm, out = int(kw.get("warm", 25)), kw.get("out", "check_nabla.json")
    cfg = dict(num_envs=n, terrain=kw.get("terrain", "mix"), terrain_scale=float(kw.get("scale", 0.5)), preset="fast_sac", random_start=True)
    res = {"n": n, "steps": steps, "sigma": sigma, "mode": kw.get("mode", "analytic"), "terrain": cfg["terrain"], "warm": warm, "gpu": jax.devices()[0].device_kind}
    sims = {"mjwarp": Sim(SimCfg(**cfg)), "nabla": Sim(SimCfg(physics="nabla", nabla_mode=kw.get("mode", "analytic"), **cfg))}
    res["nabla_info"] = {k: str(v)[:200] for k, v in sims["nabla"].nb_info.items()}

    def save():
        json.dump(res, open(out, "w"), indent=1)

    def roll(sim):
        def run(s, key):
            def body(s, k):
                s, tr = sim.step(s, sigma * jax.random.normal(k, (n, task.J)))
                st = tr.stats
                return s, (st["reward"], st["done"] / n, st["terminated"] / n, st["diverged"], st["nacon"], st["term_geom"])

            return jax.lax.scan(body, s, jax.random.split(key, steps))

        return run

    # ---------------------------------------------------------------- A and C
    states = {}
    for name, sim in sims.items():
        t = time.time()
        s = sim.init(jax.random.PRNGKey(0))
        jax.block_until_ready(s.obs)
        t_init = time.time() - t
        states[name] = s
        t = time.time()
        prog = jax.jit(roll(sim)).lower(s, jax.random.PRNGKey(1)).compile()
        t_compile = time.time() - t
        s1, st = prog(s, jax.random.PRNGKey(2))
        jax.block_until_ready(s1.obs)
        t = time.time()
        for r in range(reps):
            s1, st = prog(s1, jax.random.PRNGKey(3 + r))
        jax.block_until_ready(s1.obs)
        dt = (time.time() - t) / reps
        st = [np.asarray(x) for x in st]
        res[name] = {"ms_per_step": 1e3 * dt / steps, "init_s": t_init, "compile_s": t_compile, "reward": float(st[0].mean()), "done_per_step": float(st[1].mean()),
                     "terminated_per_step": float(st[2].mean()), "diverged_total": float(st[3].sum()), "nacon_share": float(st[4].mean()), "term_geom": float(st[5].mean()),
                     "scale": float(s1.scale), "avg_len": float(s1.avg_len)}  # fmt: skip
        print(f"NBCHK_TIME {name}: {1e3 * dt / steps:.3f} ms per task step of {n} envs (init {t_init:.0f} s, compile {t_compile:.0f} s) | reward {st[0].mean():.4f} "
              f"done/step {st[1].mean():.5f} terminated/step {st[2].mean():.5f} diverged {st[3].sum():.0f} contact share {st[4].mean():.4f} term_geom {st[5].mean():.4f} "
              f"avg_len {float(s1.avg_len):.1f}", flush=True)  # fmt: skip
        save()
    res["speedup_task_step"] = res["mjwarp"]["ms_per_step"] / res["nabla"]["ms_per_step"]
    print(f"NBCHK speed-up of the task step: x{res['speedup_task_step']:.2f}", flush=True)

    # ---------------------------------------------------------------- B. the same states through both physics
    ref, nb = sims["mjwarp"], sims["nabla"]
    s0 = states["mjwarp"]

    @jax.jit
    def warm_roll(s, key):
        def body(s, k):
            return ref.step(s, sigma * jax.random.normal(k, (n, task.J)))[0], None

        return jax.lax.scan(body, s, jax.random.split(key, warm))[0]

    @jax.jit
    def both(s, key):
        target = jnp.clip(sigma * jax.random.normal(key, (n, task.J)), -task.ACTION_CLIP, task.ACTION_CLIP)
        d = ref.physics(s.world, s.data, target, s.kp, s.kd)
        f_ref = ref.collider_forces(d)
        d2, f_nb, _ = nb.physics_nabla(s.world, NbData(s.data.qpos, s.data.qvel, s.data.qacc_warmstart), target, s.kp, s.kd)
        return d.qpos, d.qvel, f_ref, d2.qpos, d2.qvel, f_nb

    for label, s in (("start states", s0), (f"after {warm} reference task steps", warm_roll(s0, jax.random.PRNGKey(7)))):
        q1, v1, f1, q2, v2, f2 = [np.asarray(x) for x in both(s, jax.random.PRNGKey(8))]
        ok = np.isfinite(q1).all(1) & np.isfinite(q2).all(1)
        n1, n2 = np.linalg.norm(f1, axis=-1), np.linalg.norm(f2, axis=-1)
        t1, t2 = (n1 > task.CONTACT_FORCE).any(-1), (n2 > task.CONTACT_FORCE).any(-1)
        line = {"finite_worlds": int(ok.sum()), "joint_err_rad": quant(np.abs(q1[ok, 7:] - q2[ok, 7:]).max(1)), "root_pos_err_m": quant(np.linalg.norm(q1[ok, :3] - q2[ok, :3], axis=1)),
                "qvel_err": quant(np.abs(v1[ok] - v2[ok]).max(1)), "terminated_ref": int(t1.sum()), "terminated_nabla": int(t2.sum()), "terminated_both": int((t1 & t2).sum()),
                "force_norm_err_N": quant(np.abs(n1 - n2).max(1)), "force_norm_ref_max_N": quant(n1.max(1))}  # fmt: skip
        res["eq " + label] = line
        print(f"NBCHK_EQ {label} (median, 90, 99, max): {line}", flush=True)
        save()
    try:
        res["diagnostics"] = {k: int(v) for k, v in nb.nb_ffi.read_diagnostics().items()}
        print("NBCHK diagnostics of the engine:", {k: v for k, v in res["diagnostics"].items() if v}, flush=True)
    except Exception as e:  # the counters are a help only
        print("NBCHK no diagnostics:", repr(e)[:200])
    save()
    print("NBCHK_DONE")


if __name__ == "__main__":
    main()

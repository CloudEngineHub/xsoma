"""P14 (TRACK PHYSICS): the thin physics call of xsoma against the MJX path, through the real task step (Sim.step).
One variant per process. Run from the root of an xsoma tree that has xsoma/thin.py:
  python p14_xs_thin.py --out DIR --variant thin:1:1 [--njmax 320 --nconmax 32]
variant: thin:FUSE:COND (FUSE = fused tree passes, COND = on-demand sphere kernel) or mjx (the reference against itself).
Prints: one-step equality (qpos, qvel, reward, terminations, collider forces, contact count) against the reference and the
reference's own repeat, a 12-step rollout share, and ms per task step of both (alternating repeats, T steps per program).
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.55")

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.getcwd())
from xsoma import task
from xsoma.sim import Sim, SimCfg

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--variant", default="thin:1:1")
p.add_argument("--num_envs", type=int, default=4096)
p.add_argument("--njmax", type=int, default=320)
p.add_argument("--nconmax", type=int, default=32)
p.add_argument("--T", type=int, default=100)
p.add_argument("--reps", type=int, default=6)
p.add_argument("--warm", type=int, default=30)
p.add_argument("--sigma", type=float, default=0.5)
p.add_argument("--roll", type=int, default=12)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
N, T, J = a.num_envs, a.T, task.J
RES = {"args": vars(a)}


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def save():
    with open(os.path.join(a.out, "p14.json"), "w") as f:
        json.dump(RES, f, indent=1, default=float)


def make_roll(sim, n, donate):
    def run(s, key):
        def body(s, k):
            s, tr = sim.step(s, a.sigma * jax.random.normal(k, (N, J)))
            return s, (tr.terminated.sum(), tr.diverged.sum(), tr.stats["nacon"])

        return jax.lax.scan(body, s, jax.random.split(key, n))

    return jax.jit(run, donate_argnums=(0,) if donate else ())


def share(x, y, tol=1e-4):
    d = np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))
    d = np.where(np.isfinite(d), d, np.inf)
    return float((d.reshape(d.shape[0], -1).max(-1) > tol).mean()), float(np.nanmax(np.where(np.isfinite(d), d, np.nan)))


base = dict(num_envs=N, terrain_scale=0.5, preset="fast_sac", njmax=a.njmax, nconmax=a.nconmax)
simR = Sim(SimCfg(**base))
s0 = simR.init(jax.random.PRNGKey(0))
sW, _ = make_roll(simR, a.warm, False)(s0, jax.random.PRNGKey(1))  # the state of the comparison: a.warm random-action steps
jax.block_until_ready(sW.data.qpos)
a1 = a.sigma * jax.random.normal(jax.random.PRNGKey(7), (N, J))
tgt = jnp.clip(jnp.where(sW.delay[:, None] == 0, a1, sW.a_last), -task.ACTION_CLIP, task.ACTION_CLIP)


def ref_phys(s, tg):
    d = simR.physics(s.world, s.data, tg, s.kp, s.kd)
    return d.qpos, d.qvel, d.qacc_warmstart, simR.collider_forces(d), d._impl.nacon


physR = jax.jit(ref_phys)
stepR = jax.jit(lambda s, x: simR.step(s, x)[1])
rollR = make_roll(simR, a.roll, False)
ref = [np.asarray(x) for x in physR(sW, tgt)]
rep = [np.asarray(x) for x in physR(sW, tgt)]
trA, trB = stepR(sW, a1), stepR(sW, a1)
r12A = np.asarray(rollR(sW, jax.random.PRNGKey(11))[0].data.qpos)
r12B = np.asarray(rollR(sW, jax.random.PRNGKey(11))[0].data.qpos)
say("reference built: %d contacts, terminated in one step %d, diverged %d" % (int(ref[4][0]), int(trA.terminated.sum()), int(trA.diverged.sum())))

v = a.variant.split(":")
if v[0] == "thin":
    fuse, cond = int(v[1]) if len(v) > 1 else 0, int(v[2]) if len(v) > 2 else 0
    if cond:  # DIAGNOSTIC, not a flag of the tree: the on-demand sphere kernel of the tool xsoma_hf/xsoma/hfcull.py (copy it next to this script)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import hfcull

        HF = hfcull.install("cond")
    simT = Sim(SimCfg(**base, phys_call="thin", phys_fuse=fuse))
    physT = jax.jit(lambda s, tg: simT.thin.call(s.data.qpos, s.data.qvel, s.data.qacc_warmstart, tg, s.kp, s.kd, s.world.body_mass,
                                                 s.world.body_inertia, s.world.body_ipos, s.world.geom_friction))  # fmt: skip
else:
    simT, physT = Sim(SimCfg(**base)), None
stepT = jax.jit(lambda s, x: simT.step(s, x)[1])
rollT = make_roll(simT, a.roll, False)

E = {}
if physT is not None:
    out = [np.asarray(x) for x in physT(sW, tgt)]
    termR = (np.linalg.norm(ref[3], axis=-1) > task.CONTACT_FORCE).any(-1)
    termT = (np.linalg.norm(out[3], axis=-1) > task.CONTACT_FORCE).any(-1)
    E["phys_qpos"], E["phys_qpos_rep"] = share(out[0], ref[0]), share(rep[0], ref[0])
    E["phys_qvel"], E["phys_qvel_rep"] = share(out[1], ref[1], 1e-2), share(rep[1], ref[1], 1e-2)
    same = np.abs(out[0] - ref[0]).reshape(N, -1).max(-1) <= 1e-6  # worlds whose physics agrees: there the forces must agree
    E["force_maxabs_all"] = float(np.abs(out[3] - ref[3]).max())
    E["force_maxabs_same_worlds"] = float(np.abs(out[3] - ref[3])[same].max())
    E["force_rep_maxabs"] = float(np.abs(rep[3] - ref[3]).max())
    E["force_largest"] = float(np.abs(ref[3]).max())
    E["term_contact_differs"], E["term_contact_differs_rep"] = int((termR != termT).sum()), int(((np.linalg.norm(rep[3], axis=-1) > task.CONTACT_FORCE).any(-1) != termR).sum())
    E["term_contact_count"] = int(termR.sum())
    E["nacon"], E["nacon_ref"], E["nacon_rep"] = int(out[4][0]), int(ref[4][0]), int(rep[4][0])
    say("physics call, one policy step: qpos share above 1e-4 %.4f (max %.2e), reference repeat %.4f (max %.2e). qvel share above 1e-2 %.4f, repeat %.4f"
        % (*E["phys_qpos"], *E["phys_qpos_rep"], E["phys_qvel"][0], E["phys_qvel_rep"][0]))
    say("collider forces: max abs difference %.3e N in all worlds, %.3e N in the %d worlds with equal physics (largest force %.0f N, reference repeat %.3e). "
        "Contact terminations: %d worlds, %d differ (reference repeat %d). Contacts %d against %d (repeat %d)"
        % (E["force_maxabs_all"], E["force_maxabs_same_worlds"], int(same.sum()), E["force_largest"], E["force_rep_maxabs"], E["term_contact_count"],
           E["term_contact_differs"], E["term_contact_differs_rep"], E["nacon"], E["nacon_ref"], E["nacon_rep"]))  # fmt: skip
trT = stepT(sW, a1)
for name, tol in (("qpos1", 1e-4), ("qvel1", 1e-2), ("reward", 1e-3)):
    E["step_" + name], E["step_" + name + "_rep"] = share(getattr(trT, name), getattr(trA, name), tol), share(getattr(trB, name), getattr(trA, name), tol)
E["step_terminated_differs"] = int((np.asarray(trT.terminated) != np.asarray(trA.terminated)).sum())
E["step_terminated_differs_rep"] = int((np.asarray(trB.terminated) != np.asarray(trA.terminated)).sum())
r12T = np.asarray(rollT(sW, jax.random.PRNGKey(11))[0].data.qpos)
E["roll_qpos"], E["roll_qpos_rep"] = share(r12T, r12A), share(r12B, r12A)
say("task step: qpos1 share above 1e-4 %.4f (repeat %.4f), reward share above 1e-3 %.4f (repeat %.4f), terminated differs in %d worlds (repeat %d)"
    % (E["step_qpos1"][0], E["step_qpos1_rep"][0], E["step_reward"][0], E["step_reward_rep"][0], E["step_terminated_differs"], E["step_terminated_differs_rep"]))
say("rollout of %d policy steps: qpos share above 1e-4 %.4f, reference repeat %.4f" % (a.roll, E["roll_qpos"][0], E["roll_qpos_rep"][0]))
RES["equal"] = E
save()

# ------------------------------------------------------------------ time per task step, alternating
progR, progT = make_roll(simR, T, True), make_roll(simT, T, True)
sR, sT = jax.tree.map(jnp.copy, sW), jax.tree.map(jnp.copy, sW)
del sW
sR, _ = progR(sR, jax.random.PRNGKey(1))
sT, _ = progT(sT, jax.random.PRNGKey(1))
jax.block_until_ready((sR.data.qpos, sT.data.qpos))
stat0 = None
hf = globals().get("HF")
if hf is not None and hasattr(hf, "_XS_STAT"):
    stat0 = sum(int(x.numpy()[0]) for x in hf._XS_STAT.values())
tR, tT, term = [], [], []
for r in range(a.reps):
    t = time.perf_counter()
    sR, o = progR(sR, jax.random.PRNGKey(2 + r))
    jax.block_until_ready(sR.data.qpos)
    tR.append(1e3 * (time.perf_counter() - t) / T)
    t = time.perf_counter()
    sT, o2 = progT(sT, jax.random.PRNGKey(2 + r))
    jax.block_until_ready(sT.data.qpos)
    tT.append(1e3 * (time.perf_counter() - t) / T)
    term.append((float(np.asarray(o[0]).mean()), float(np.asarray(o2[0]).mean()), float(np.asarray(o[2]).mean()), float(np.asarray(o2[2]).mean())))
RES["time"] = {"ref_ms": tR, "var_ms": tT, "ref_min": min(tR), "var_min": min(tT), "ref_median": float(np.median(tR)), "var_median": float(np.median(tT)),
               "terminated_per_step_ref_var_nacon_share_ref_var": term}  # fmt: skip
say("ms per task step (%d worlds, njmax %d, pool %d): reference %.3f (median %.3f), %s %.3f (median %.3f). Terminated per step %.1f against %.1f"
    % (N, a.njmax, a.nconmax, min(tR), np.median(tR), a.variant, min(tT), np.median(tT), np.mean([x[0] for x in term]), np.mean([x[1] for x in term])))
if stat0 is not None:
    fired = sum(int(x.numpy()[0]) for x in hf._XS_STAT.values()) - stat0
    RES["sphere_kernel_substeps"] = {"fired": fired, "of": a.reps * T * task.DECIMATION}
    say("on-demand sphere kernel ran in %d of %d substeps of the timed thin rollouts" % (fired, a.reps * T * task.DECIMATION))
save()
say("P14 done")

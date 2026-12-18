"""11-test harsh 500 Hz elliptic-contact rough-terrain MuJoCo sim2real stress suite for XSoma checkpoints.

Tests a checkpoint on full MuJoCo C physics at 500 Hz (dt=0.002, cone=ELLIPTIC, impratio=10,
iterations=100, ls_iterations=50, integrator=IMPLICITFAST) on rough terrain across latency (0-40 ms),
friction (0.45-1.20), mass (1.12x), PD gain mismatch (+-15%), +3 deg IMU bias + observation noise,
and velocity pushes. Reports survival, linear velocity tracking error, and action smoothness (rms_da, rms_jerk).

Usage:
    python tools/eval_sim2real.py path/to/0007.npz [--terrain_scale 0.5] [--seconds 10.0] [--speed_limit 0]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from xsoma import nets, scene, task, terrain

TESTS = [
    ("01_nominal_500hz_elliptic", dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("02_delay_10ms",             dict(delay_ms=10, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("03_delay_20ms",             dict(delay_ms=20, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("04_delay_40ms",             dict(delay_ms=40, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("05_low_mu_0.45",            dict(delay_ms=0, mu=0.45, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("06_high_mu_1.20",           dict(delay_ms=0, mu=1.20, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("07_mass_1.12x",             dict(delay_ms=0, mu=0.8, mass_s=1.12, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.0)),
    ("08_pd_plus_15pct",          dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.15, kd_s=1.15, imu_deg=0.0, noise=False, push=0.0)),
    ("09_pd_minus_15pct",         dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=0.85, kd_s=0.85, imu_deg=0.0, noise=False, push=0.0)),
    ("10_imu_3deg_plus_noise",    dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=3.0, noise=True, push=0.0)),
    ("11_vel_push_0.5ms",         dict(delay_ms=0, mu=0.8, mass_s=1.0, kp_s=1.0, kd_s=1.0, imu_deg=0.0, noise=False, push=0.5)),
]


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def eval_ckpt(ckpt: str, terrain_scale: float = 0.5, seconds: float = 10.0, speed_limit: int = 0) -> tuple[int, int]:
    z = np.load(ckpt)
    n_layers = 1 + max(int(k.split("/")[1]) for k in z.files if k.startswith("avg/"))
    params = [{k.split("/")[2]: jnp.asarray(z[k]) for k in z.files if k.startswith(f"avg/{i}/")} for i in range(n_layers)]
    act_fn = jax.jit(lambda o: nets.pi_apply(params, o))

    tr = terrain.generate(terrain.TerrainCfg.scaled(terrain_scale, 42)) if terrain_scale > 0 else None
    org = tr.origins[1, 4] if tr is not None else np.zeros(3, dtype=np.float32)
    steps = int(round(seconds / task.DT))
    cmds = np.tile(np.asarray([[0.7, 0.0, 0.2]], np.float32), (steps, 1))
    cmds[:50] = [0.6, 0.0, 0.0]
    if steps > 350:
        cmds[250:350] = [0.0, 0.5, -0.3]

    print(f"\n=== XSOMA 500Hz ELLIPTIC SIM2REAL SUITE: {os.path.basename(ckpt)} "
          f"(terrain_scale={terrain_scale}, speed_lim={speed_limit}, {seconds}s) ===")
    passed = 0
    for name, tc in TESTS:
        m = scene.spec(terrain=tr, visual=False).compile()
        m.opt.timestep = 0.002
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 10.0
        m.opt.iterations = 100
        m.opt.ls_iterations = 50
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.geom_friction[:, 0] = tc["mu"]
        m.body_mass[:] *= tc["mass_s"]
        m.body_inertia[:] *= tc["mass_s"]
        d = mujoco.MjData(m)
        if tc["mass_s"] != 1.0:
            mujoco.mj_setConst(m, d)
        d.qpos[:3] = [org[0], org[1], org[2] + 0.80]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[7:] = task.DEFAULT_Q
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

        # mj_step can leave derived fields at the previous substep. Read the
        # current free-joint quaternion before observing and again after stepping.
        def pelvis_rotation():
            mat = np.empty(9, np.float64)
            mujoco.mju_quat2Mat(mat, d.qpos[3:7])
            return mat.reshape(3, 3).astype(np.float32)

        r_bias = _rot_y(tc["imu_deg"])
        delay_sub = int(round(tc["delay_ms"] / 2.0))
        a_buf = [np.zeros(task.J, np.float32) for _ in range(delay_sub)]
        a_last = np.zeros(task.J, np.float32)
        freq = jnp.asarray([1.0], jnp.float32)
        offsets = jnp.asarray([[0.0, math.pi]], jnp.float32)
        alive, fail_t = True, -1
        acts, vel_errs = [], []
        for step in range(steps):
            R_true = pelvis_rotation()
            R_obs = R_true @ r_bias
            rob = task.Robot(
                p=jnp.asarray(d.qpos[:3], jnp.float32)[None],
                R=jnp.asarray(R_obs, jnp.float32)[None],
                v=jnp.asarray(d.qvel[:3], jnp.float32)[None],
                w=jnp.asarray(d.qvel[3:6], jnp.float32)[None],
                q=jnp.asarray(d.qpos[7:], jnp.float32)[None],
                qd=jnp.asarray(d.qvel[6:], jnp.float32)[None],
                foot_p=jnp.zeros((1, 2, 3)), feet_p=jnp.zeros((1, 2, 3)), feet_R=jnp.zeros((1, 2, 3, 3)),
            )
            c = jnp.asarray(cmds[step : step + 1], jnp.float32)
            ph = task.gait_phase(jnp.asarray([step], jnp.int32), freq, offsets, c)
            key = jax.random.PRNGKey(step) if tc["noise"] else None
            obs, _ = task.observations(rob, jnp.asarray(a_last)[None], c, ph, key)
            a = np.clip(np.asarray(act_fn(obs)[0], np.float32), -task.ACTION_CLIP, task.ACTION_CLIP)
            acts.append(a)
            for sub in range(10):
                a_buf.append(a)
                a_app = a_buf.pop(0)
                if tc["push"] > 0 and step in (100, 250) and sub == 0:
                    d.qvel[:2] += [tc["push"], 0.3 * tc["push"]]
                q_now, qd_now = d.qpos[7:], d.qvel[6:]
                tau = tc["kp_s"] * task.KP * (task.ACTION_SCALE * a_app + task.DEFAULT_Q - q_now) - tc["kd_s"] * task.KD * qd_now
                if speed_limit:
                    vspan = 0.5 * task.VMAX
                    lim_hi = task.EFFORT * np.clip((task.VMAX - qd_now) / vspan, 0.0, 1.0)
                    lim_lo = -task.EFFORT * np.clip((task.VMAX + qd_now) / vspan, 0.0, 1.0)
                    d.ctrl[:] = np.clip(tau, lim_lo, lim_hi)
                else:
                    d.ctrl[:] = np.clip(tau, -task.EFFORT, task.EFFORT)
                mujoco.mj_step(m, d)
            a_last = a
            R_true = pelvis_rotation()
            v_b = R_true.T @ d.qvel[:3]
            vel_errs.append(float(np.linalg.norm(cmds[step, :2] - v_b[:2])))
            invalid = (not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
                       or not np.isfinite(a).all() or d.time + 1e-8 < (step + 1) * task.DT)
            if (invalid or d.qpos[2] - org[2] < 0.35 or R_true[2, 2] < 0.5) and alive:
                alive = False
                fail_t = step + 1
            if invalid:
                break
        acts = np.asarray(acts)
        rms_da = float(np.sqrt(np.mean(np.diff(acts, axis=0) ** 2)))
        rms_dda = float(np.sqrt(np.mean(np.diff(acts, n=2, axis=0) ** 2)))
        passed += int(alive)
        print(f"  {name:26s}: {'PASS' if alive else f'FAIL@{fail_t / 50:.1f}s':10s} | "
              f"err_v={np.mean(vel_errs):.3f} rms_da={rms_da:.3f} rms_jerk={rms_dda:.3f}")
    print(f"  TOTAL: {passed}/{len(TESTS)} PASS")
    return passed, len(TESTS)


def main():
    ap = argparse.ArgumentParser(description="11-test 500 Hz elliptic-contact rough-terrain MuJoCo sim2real stress suite for XSoma.")
    ap.add_argument("ckpt", help="Path to checkpoint .npz (or run directory; picks latest .npz)")
    ap.add_argument("--terrain_scale", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--speed_limit", type=int, default=0)
    args = ap.parse_args()
    p = Path(args.ckpt)
    if p.is_dir():
        cands = sorted(p.rglob("*.npz"))
        assert cands, f"no .npz checkpoints under {p}"
        p = cands[-1]
    passed, total = eval_ckpt(str(p), args.terrain_scale, args.seconds, args.speed_limit)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()

"""Exact left-right equivariance of the policy by weight ties (`--pi_sym 1`, label ALGO).

The G1, its physics, the task (commands, gait clock, rewards) and the randomization are symmetric under the sagittal mirror
M = diag(1, -1, 1): left and right joints swap, roll and yaw joints change sign. With the flag the policy commutes with the
mirror, pi(P_obs o) = P_act pi(o), so every imagined rollout trains both body sides.

P_obs and P_act are signed permutations and involutions. The hidden layers use the swap of unit i with unit i + n/2, which
commutes with pointwise activations, RMSNorm and LayerNorm. A weight matrix W (in, out) commutes when
W[j, o] = s_in[j] s_out[o] W[p_in[j], p_out[o]]. No forward or backward kernel changes:
(1) the start weights are projected onto the tied set and made orthogonal again (`tie_init`; the polar factor of a tied
    matrix is tied),
(2) every gradient is projected before the optimizer step, G <- 0.5 (G + P G P^T) (`proj`). Adam is elementwise and Muon's
    Newton-Schulz is a polynomial in the matrix, so a tied gradient gives a tied step.

`check` proves the maps on the machine against task.observations, the forward kinematics and the rewards, and proves the
policy's equivariance with tied weights. It prints SYMCHECK lines and raises on a failure.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import nets, task
from .rot import quat_to_mat

M3 = np.asarray([1.0, -1.0, 1.0], np.float32)


def _id(n, sign=None):
    return np.arange(n), (np.ones(n, np.float32) if sign is None else np.asarray(sign, np.float32))


def swap(n):
    assert n % 2 == 0, f"--pi_sym needs even layer widths, got {n}"
    return (np.arange(n) + n // 2) % n, np.ones(n, np.float32)


def cat(*maps):
    perm, sign, off = [], [], 0
    for p, s in maps:
        perm.append(np.asarray(p) + off)
        sign.append(np.asarray(s, np.float32))
        off += len(p)
    return np.concatenate(perm), np.concatenate(sign)


def _partner(name):
    return name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")


def _joints():
    """The mirror of a joint vector: the left / right partner's index, and -1 for roll and yaw joints."""
    names = list(task.DOF)
    sign = [-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in names]
    return np.asarray([names.index(_partner(n)) for n in names]), np.asarray(sign, np.float32)


def build(xs):
    """The signed permutations of the observation and the action, and the per-layer maps of the policy."""
    PJ = _joints()
    V, W = _id(3, M3), _id(3, -M3)  # a vector and a pseudovector (angular velocity) in a mirrored frame
    LR = (np.asarray([1, 0]), np.ones(2, np.float32))  # a (left, right) pair
    term = {"actions": PJ, "base_ang_vel": W, "command_ang_vel": _id(1, [-1.0]), "command_lin_vel": _id(2, [1.0, -1.0]),
            "cos_phase": LR, "dof_pos": PJ, "dof_vel": PJ, "projected_gravity": V, "sin_phase": LR}  # fmt: skip
    obs = cat(*[term[name] for name, _ in task.ACTOR_LAYOUT])
    for p, s in (obs, PJ):
        assert np.array_equal(p[p], np.arange(len(p))) and np.array_equal(s[p], s), "a mirror map is not an involution"
    return {"obs": obs, "act": PJ, "pi": [obs, *(swap(int(x)) for x in xs.cfg.pi_hidden.split(",")), PJ]}


def app(x, m):
    """P x on the last axis."""
    return jnp.take(x, jnp.asarray(m[0]), axis=-1) * jnp.asarray(m[1])


def _take(x, m, axis, xp):
    p = m[0]
    if np.array_equal(p, (np.arange(len(p)) + len(p) // 2) % len(p)):
        return xp.roll(x, len(p) // 2, axis)
    return xp.take(x, xp.asarray(p), axis=axis)


def _mirror(x, mi, mo, xp=jnp):
    """P x P^T of one leaf of a layer: the weight matrix (in, out) or a vector with one value per output unit."""
    if x.ndim == 2:
        y = _take(_take(x, mi, 0, xp), mo, 1, xp)
        if not np.all(mi[1] == 1.0):
            y = y * xp.asarray(mi[1], x.dtype)[:, None]
    else:
        y = _take(x, mo, 0, xp)
    return y if np.all(mo[1] == 1.0) else y * xp.asarray(mo[1], x.dtype)


def proj(layers, maps):
    """The layers' leaves (weights or gradients) projected onto the tied set."""
    return [{k: 0.5 * (x + _mirror(x, maps[i], maps[i + 1])) for k, x in layer.items()} for i, layer in enumerate(layers)]


def tie_init(layers, maps):
    """Start weights on the tied set. A weight matrix keeps its orthogonality and gain (the policy's orthogonal init)."""
    out = []
    for i, layer in enumerate(layers):
        new = {}
        for k, x in layer.items():
            x = np.asarray(x, np.float64)
            tie = lambda y: 0.5 * (y + _mirror(y, maps[i], maps[i + 1], np))  # noqa: E731
            y = tie(x)
            if k == "w":
                u, _, vt = np.linalg.svd(y, full_matrices=False)
                y = tie(u @ vt) * np.linalg.norm(x) / np.sqrt(min(x.shape))
            new[k] = jnp.asarray(y, jnp.float32)
        out.append(new)
    return out


def _mlp32(layers, x, act, eps):
    """nets.mlp_apply in float32 (the proof of the ties must not see bf16 rounding)."""
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if i == len(layers) - 1:
            return x
        if "ln_g" in layer:
            mu = x.mean(-1, keepdims=True)
            x = (x - mu) * jax.lax.rsqrt(((x - mu) ** 2).mean(-1, keepdims=True) + eps) * layer["ln_g"] + layer["ln_b"]
        elif "rms_g" in layer:
            x = x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + eps) * layer["rms_g"]
        x = act(x)


def check(xs, maps):
    """Prove the maps and the equivariance on this machine. Raises AssertionError on a failure."""
    c, J, sim = xs.cfg, task.J, xs.sim
    rng = np.random.default_rng(0)
    N = 256
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    jm = lambda x: app(x, maps["act"])  # noqa: E731
    Mm = f32(M3[:, None] * M3[None, :])
    quat = rng.normal(size=(N, 4))
    S = (f32(rng.normal(size=(N, 3)) * [1.0, 1.0, 0.05] + [0.0, 0.0, 0.8]), quat_to_mat(f32(quat / np.linalg.norm(quat, axis=-1, keepdims=True))),
         f32(rng.normal(size=(N, 3))), f32(rng.normal(size=(N, 3))), f32(task.DEFAULT_Q + 0.3 * rng.normal(size=(N, J))), f32(rng.normal(size=(N, J))))  # fmt: skip
    Sm = (S[0] * M3, S[1] * Mm, S[2] * M3, -(S[3] * M3), jm(S[4]), jm(S[5]))  # the mirrored states
    flat = jnp.zeros_like(jnp.asarray(sim.heights))  # a flat ground: the mixed terrain itself has no mirror image
    v, vm = sim.view_state(S, flat), sim.view_state(Sm, flat)
    a, a0 = f32(rng.normal(size=(N, J))), f32(rng.normal(size=(N, J)))
    cmd, phase = f32(rng.uniform(-1, 1, size=(N, 3))), f32(rng.uniform(-np.pi, np.pi, size=(N, 2)))
    cmdm, phasem = cmd * f32([1.0, -1.0, -1.0]), phase[:, ::-1]
    res = []  # (name, max abs error, scale of the reference, the bound on error / max(1, scale) or None for a reference line)

    def add(name, got, want, tol=1e-3):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        res.append((name, float(np.abs(got - want).max()), float(np.sqrt((want * want).mean()) + 1e-12), tol))

    # 1. the constants of the task are mirror symmetric
    for name, x in (("kp", task.KP), ("kd", task.KD), ("effort", task.EFFORT), ("pose weights", task.POSE_W)):
        add(name, x[maps["act"][0]], x)
    add("default pose", jm(f32(task.DEFAULT_Q)), task.DEFAULT_Q)
    # 2. forward kinematics: the frames and the terrain clearances of a mirrored state
    add("foot points", vm.robot.foot_p, v.robot.foot_p[:, ::-1] * M3)
    add("ankle links", vm.robot.feet_p, v.robot.feet_p[:, ::-1] * M3)
    add("ankle rotations", vm.robot.feet_R, v.robot.feet_R[:, ::-1] * Mm)
    add("body angular velocity", vm.robot.w, -(v.robot.w * M3))
    add("termination clearances (sorted)", jnp.sort(vm.clearance, -1), jnp.sort(v.clearance, -1))
    # 3. the observation and the reward
    add("observation", task.observations(vm.robot, jm(a0), cmdm, phasem)[0], app(task.observations(v.robot, a0, cmd, phase)[0], maps["obs"]))
    r, rm = task.reward_terms(v.robot, v.foot_h, a, a0, cmd, phase), task.reward_terms(vm.robot, vm.foot_h, jm(a), jm(a0), cmdm, phasem)
    add("reward terms", jnp.stack([rm[k] for k in task.TERMS]), jnp.stack([r[k] for k in task.TERMS]))
    # 4. the policy with tied weights (and the untied start weights as the reference that must fail)
    o = f32(rng.normal(size=(N, task.ACTOR_DIM)))
    pi0 = nets.pi_init(jax.random.PRNGKey(1), task.ACTOR_DIM, J, norm=c.pi_norm, hidden=tuple(int(x) for x in c.pi_hidden.split(",")))
    pi1 = tie_init(pi0, maps["pi"])
    for name, p, tol in (("policy untied (must be large)", pi0, None), ("policy tied", pi1, 1e-3)):
        add(name, _mlp32(p, app(o, maps["obs"]), jax.nn.elu, 1e-6), jm(_mlp32(p, o, jax.nn.elu, 1e-6)), tol)
    add("policy tied, bf16 products", nets.pi_apply(pi1, app(o, maps["obs"])), jm(nets.pi_apply(pi1, o)), None)
    bad = [name for name, e, scale, tol in res if tol is not None and not e <= tol * max(1.0, scale)]
    for name, e, scale, _ in res:
        print(f"SYMCHECK {name}: max abs error {e:.3e} (rms of the reference {scale:.3e})", flush=True)
    print(f"SYMCHECK pi_sym {c.pi_sym}, joints {J} (self-mirrored {int((maps['act'][0] == np.arange(J)).sum())}): "
          + ("SYMCHECK_OK" if not bad else "SYMCHECK_FAIL " + ", ".join(bad)), flush=True)  # fmt: skip
    assert not bad, f"mirror maps failed: {bad}"

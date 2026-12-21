"""The fast learner of XSoma (xm campaign, TRACK-XSOMA; `--fast 1`): the policy update's imagined rollout with fewer, larger
GPU kernels on its sequential path. Same algorithm and hyperparameters as train.XSoma.imagine; tools/check_fast.py compares
loss and gradient with it on the GPU. The building blocks are XMimic's (xmimic/fast_nets.py).

What changes against train.XSoma.imagine (exact = the same operations on the same values, fp32 = the same math in another fp32
rounding order, bf16 = the same math with bf16 roundings in other places):
- random draws    exact  the observation noise and the command draws of all steps come from one batched draw before the loop
                         (vmapped threefry draws are bitwise the per-key draws).
- task context    exact  commands, gait frequencies and gait phases of all steps do not depend on the imagined state (a command
                         resamples when the episode counter passes a multiple of 500), so they are computed before the loop.
- view            exact  collider and sole points by static slices (an index list is a gather, whose transpose is a
                         scatter-add), and one terrain lookup for all 40 points instead of four.
- policy grads    bf16   weight and bias gradients of the policy as one GEMM per layer over all horizon x batch rows after the
                         backward recurrence, instead of per-step GEMMs inside it.
- LayerNorm, act  fp32   a hand-written backward pass of LayerNorm with its activation that stores one array per layer
                         (MEASURED 12-09: the reference stores 18 arrays (horizon, batch, 512) per update, each one is
                         initialized by a copy of 201 MB).
"""

from __future__ import annotations

import os
from functools import partial

import jax
import jax.numpy as jnp

from . import nets, task
from .rot import mv3, tr3
from .sim import View, unflatten

BF16 = jnp.bfloat16  # tools/check_fast.py sets this (and nets.BF16) to float32 for its fp32 comparison
F32 = jnp.float32
sg = jax.lax.stop_gradient


# ---------------------------------------------------------------- dense layers (xmimic/fast_nets.py)
def dense(x, layer, out, defer=False, tap=None):
    """One layer before its activation: bf16(x) @ bf16(w) + b, as nets.mlp_apply. defer: weight and bias are stop-gradient'ed
    and `tap` (zeros) is added to the pre-activation; the tap's cotangent is the pre-activation cotangent dy, from which
    `deferred_grads` forms dW and db once over all steps. Returns (y, the bf16 input)."""
    xb = x.astype(BF16)
    w, b = layer["w"], layer["b"]
    if defer:
        w, b = sg(w), sg(b)
    y = jnp.dot(xb, w.astype(BF16), preferred_element_type=out).astype(F32) + b
    if tap is not None:
        y = y + tap.astype(F32)
    return y, xb


def deferred_grads(xs, dys):
    """Weight and bias gradients of layers applied at many steps: sum over all leading axes of x^T dy, and of dy."""
    res = []
    for x, dy in zip(xs, dys):
        xr = x.reshape(-1, x.shape[-1]).astype(BF16)
        dr = dy.reshape(-1, dy.shape[-1])
        dw = jax.lax.dot_general(xr, dr.astype(BF16), (((0,), (0,)), ((), ())), preferred_element_type=F32)
        res.append({"w": dw, "b": dr.astype(F32).sum(0)})
    return res


def _act(z, kind):
    return jax.nn.silu(z) if kind == "silu" else jax.nn.elu(z)


@jax.custom_vjp
def elu_bf16(h):
    """bf16(elu(h)) whose VJP uses elu'(h) = 1 + min(a, 0) from its bf16 output a (zero extra storage, zero exp in bwd)."""
    return jax.nn.elu(h).astype(BF16)


def _elu_bf16_fwd(h):
    a = jax.nn.elu(h).astype(BF16)
    return a, a


def _elu_bf16_bwd(a, da):
    af = a.astype(F32)
    return ((da.astype(F32) * (jnp.minimum(af, 0.0) + 1.0)).astype(BF16).astype(F32),)


elu_bf16.defvjp(_elu_bf16_fwd, _elu_bf16_bwd)


def _dact(z, kind):
    if kind == "silu":
        sg_ = jax.nn.sigmoid(z)
        return sg_ * (1 + z * (1 - sg_))
    return jnp.where(z > 0, 1.0, jnp.exp(z))


def _make_ln_act(kind):
    """LayerNorm followed by the activation, as in nets.mlp_apply (forward exact), with a hand-written backward pass that
    stores one array of the layer's width (the normalized pre-activation) instead of the handful that autodiff keeps for the
    two-pass LayerNorm and the activation; the activation's derivative is recomputed from it. In the 48-step rollout every
    stored array is a (horizon, batch, width) buffer that is initialized, written and read back."""

    def fwd(h, g, b, eps):
        mu = h.mean(-1, keepdims=True)
        var = ((h - mu) ** 2).mean(-1, keepdims=True)
        r = jax.lax.rsqrt(var + eps)
        xh = (h - mu) * r
        return _act(xh * g + b, kind), (xh, r, g, b)

    def bwd(eps, res, dy):
        xh, r, g, b = res
        dz = dy * _dact(xh * g + b, kind)
        dxh = dz * g
        m1 = dxh.mean(-1, keepdims=True)
        m2 = (dxh * xh).mean(-1, keepdims=True)
        red = tuple(range(dy.ndim - 1))
        return r * (dxh - m1 - xh * m2), (dz * xh).sum(red), dz.sum(red)

    f = jax.custom_vjp(lambda h, g, b, eps: fwd(h, g, b, eps)[0], nondiff_argnums=(3,))
    f.defvjp(fwd, bwd)
    return f


LN_ACT = {k: _make_ln_act(k) for k in ("silu", "elu")}


def _make_rms_act(kind):
    """TRACK NN: RMSNorm (gain, no bias) followed by the activation, as in nets.mlp_apply (forward exact), with the same kind
    of hand-written backward pass as the LayerNorm block: one stored array of the layer's width, one row reduction."""

    def fwd(h, g, eps):
        r = jax.lax.rsqrt((h * h).mean(-1, keepdims=True) + eps)
        xh = h * r
        return _act(xh * g, kind), (xh, r, g)

    def bwd(eps, res, dy):
        xh, r, g = res
        dz = dy * _dact(xh * g, kind)
        dxh = dz * g
        m2 = (dxh * xh).mean(-1, keepdims=True)
        return r * (dxh - xh * m2), (dz * xh).sum(tuple(range(dy.ndim - 1)))

    f = jax.custom_vjp(lambda h, g, eps: fwd(h, g, eps)[0], nondiff_argnums=(2,))
    f.defvjp(fwd, bwd)
    return f


RMS_ACT = {k: _make_rms_act(k) for k in ("silu", "elu")}


def mlp_apply(layers, x, kind, ln_eps, out, defer=False, taps=None, lnk=False, frozen=False):
    """nets.mlp_apply with the activation `kind` (silu | elu) and the LayerNorm / RMSNorm block above. Returns (output, [bf16
    input of every layer]). lnk: a normalized layer runs as one own kernel per direction (lnk.py) where its width and types
    fit. frozen (with lnk): the layers' parameters are constants here (stop-gradient), so no parameter gradient is computed."""
    h, ins = x, []
    for i, layer in enumerate(layers):
        norm = "ln" if "ln_g" in layer else ("rms" if "rms_g" in layer else None)
        if lnk and i < len(layers) - 1 and norm is not None:
            from . import lnk as LK

            if LK.ok(kind, ln_eps, layer["b"].shape[0], out, BF16, norm):
                xb = h.astype(BF16)
                w, b = layer["w"], layer["b"]
                g, lb = (layer["ln_g"], layer["ln_b"]) if norm == "ln" else (layer["rms_g"], None)
                if defer or frozen:
                    w, b = sg(w), sg(b)
                if frozen:
                    g, lb = sg(g), (None if lb is None else sg(lb))
                u = jnp.dot(xb, w.astype(BF16), preferred_element_type=out)
                h = LK.ln_act(kind, ln_eps, u, None if taps is None else taps[i], b, g, lb, not frozen, BF16, norm)
                ins.append(xb)
                continue
        h, xb = dense(h, layer, out, defer=defer, tap=None if taps is None else taps[i])
        ins.append(xb)
        if i == len(layers) - 1:
            return h, ins
        if norm == "ln":
            h = LN_ACT[kind](h, layer["ln_g"], layer["ln_b"], ln_eps)
        elif norm == "rms":  # TRACK NN
            h = RMS_ACT[kind](h, layer["rms_g"], ln_eps)
        elif kind == "elu" and os.environ.get("XS_ELU_BF16", "0") == "1":
            h = elu_bf16(h)
        else:
            h = _act(h, kind)


# ---------------------------------------------------------------- the task's view of a state
def view_state(sim, S, heights) -> View:
    """sim.Sim.view_state with static slices and one terrain lookup for the pelvis, the foot points, the termination collider
    points and the sole points."""
    p, R, v, w, q, qd = S
    P, Rs = sim.kin.forward(p, R, q)
    rb = task.Robot(p, R, v, mv3(tr3(R), w), q, qd, P[..., 0:2, :], P[..., 2:4, :], Rs[..., 2:4, :, :])

    def points(local, frame):
        return jnp.stack([P[..., int(f), :] + mv3(Rs[..., int(f), :, :], local[k]) for k, f in enumerate(frame)], -2)

    cp, sp = points(sim.coll_local, sim.coll_frame), points(sim.sole_local, sim.sole_frame)
    allp = jnp.concatenate((p[..., None, :], rb.foot_p, cp, sp), -2)
    hh = sim.height(heights, allp[..., 0], allp[..., 1])
    n = cp.shape[-2]
    return View(rb, rb.foot_p[..., 2] - hh[..., 1:3], cp[..., 2] - sim.coll_radius - hh[..., 3 : 3 + n],
                sp[..., 2] - sim.sole_radius - hh[..., 3 + n :], p[..., 2] - hh[..., 0])  # fmt: skip


# ---------------------------------------------------------------- imagination
def imagine(xs, pi, taps, wm, wm_b, start, keys, scale, heights):
    """train.XSoma.imagine with the changes of the module docstring. `taps` are zeros (horizon, batch, width) per policy layer.
    Returns the loss and (the statistics, the bf16 inputs of every policy layer at every step)."""
    c, B, H, J = xs.cfg, xs.cfg.pi_batch, xs.cfg.horizon, task.J
    assert H <= task.RESAMPLE, "at most one command resample per imagined rollout"
    out = BF16 if c.mm_bf16 in ("imag", "all") else F32
    rcfg = xs.sim.reward_cfg
    S0 = unflatten(start["s_qpos"], start["s_qvel"])
    xi, delay, offset, t0 = start["xi"], start["delay"], start["offset"], start["t"]

    def draws(k):  # the draws of one step, in the reference's key order
        k_o, k_c = jax.random.split(k)
        k1, k2 = jax.random.split(k_o)
        cmd2, freq2 = task.sample_commands(k_c, B)
        return jax.random.uniform(k1, (B, J), minval=-0.01, maxval=0.01), jax.random.uniform(k2, (B, J), minval=-0.1, maxval=0.1), cmd2, freq2

    n_q, n_qd, cmd2s, freq2s = jax.vmap(draws)(keys)
    # the command resamples in the step whose new episode counter t0 + k + 1 is a multiple of RESAMPLE; later steps see it
    kstar = (task.RESAMPLE - 1 - t0) % task.RESAMPLE
    kc, env = jnp.minimum(kstar, H - 1), jnp.arange(B)
    after = jnp.arange(H)[:, None] > kstar[None, :]
    cmds = jnp.where(after[..., None], cmd2s[kc, env][None], start["cmd"][None])
    freqs = jnp.where(after, freq2s[kc, env][None], start["freq"][None])
    # the phase a step sees was set by the step before it, from that step's counter, frequency and command
    ph = jax.vmap(task.gait_phase, in_axes=(0, 0, None, 0))(t0[None, :] + jnp.arange(1, H)[:, None], freqs[:-1], offset, cmds[:-1])
    phases = jnp.concatenate((start["phase"][None], ph), 0)
    in_mean, in_std = wm_b["in_norm"]["mean"], jnp.sqrt(wm_b["in_norm"]["var"] + 1e-2**2)  # nets.rn_apply
    out_mean, out_std = wm_b["out_norm"]["mean"], nets.rn_std(wm_b["out_norm"], 1e-4)

    use_prev2 = (c.delay_max_substeps > task.DECIMATION) or (c.w_action_jerk != 0.0)
    a_prev2_0 = start["a_prev2"] if (use_prev2 and "a_prev2" in start) else start["a_last"]

    def step(carry, x):
        if use_prev2:
            S, v, a_last, a_prev2 = carry
        else:
            S, v, a_last = carry
            a_prev2 = a_last
        nq, nqd, cmd, phase, tp = x
        rb = v.robot
        obs = jnp.concatenate((a_last, 0.25 * rb.w, cmd[:, 2:3], cmd[:, :2], jnp.cos(phase), (rb.q - task.DEFAULT_Q) + nq, 0.05 * (rb.qd + nqd),
                               task.projected_gravity(rb.R), jnp.sin(phase)), -1)  # fmt: skip
        a, ins = mlp_apply(pi, jnp.clip(obs, -task.OBS_CLIP, task.OBS_CLIP), "elu", 1e-6, out, defer=True, taps=tp)
        if c.delay_max_substeps > 0:
            tgt = jnp.clip(task.delay_blend(delay, a, a_last, a_prev2), -task.ACTION_CLIP, task.ACTION_CLIP)
        else:
            tgt = jnp.clip(jnp.where(delay[:, None] == 0, a, a_last), -task.ACTION_CLIP, task.ACTION_CLIP)
        x_in = (nets.wm_inputs(S, v.height, v.soles, task.DEFAULT_Q + task.ACTION_SCALE * tgt, xi) - in_mean) / in_std
        y, _ = mlp_apply(wm["net"], x_in, "silu", 1e-5, out)
        S1 = nets.wm_integrate(S, y * out_std + out_mean, task.DT)
        v1 = view_state(xs.sim, S1, heights)
        r = task.reward(task.reward_terms(v1.robot, v1.foot_h, a, a_last, cmd, phase), rcfg, scale)
        if c.track_dense:
            r = r + task.dense_tracking(jnp.einsum("nji,nj->ni", v1.robot.R, v1.robot.v), v1.robot.w, cmd, c.track_dense,
                                        rcfg.tracking_lin_vel, rcfg.tracking_ang_vel, scale, xs.sim.curriculum_cfg)  # fmt: skip
        if c.w_action_jerk != 0.0:
            r = r + (task.DT * c.w_action_jerk * scale) * jnp.square(a - 2.0 * a_last + a_prev2).sum(-1)
        d = xs.termination(v1.clearance)
        next_c = (S1, v1, a, a_last) if use_prev2 else (S1, v1, a)
        return next_c, (r, d, ins)

    if c.imag_remat == "dots":  # as train.XSoma.imagine: keep only the GEMM outputs of a step, recompute the rest in the backward pass
        step = jax.checkpoint(step, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
    elif c.imag_remat == "full":
        step = jax.checkpoint(step)
    v0 = view_state(xs.sim, S0, heights)
    init = (S0, v0, start["a_last"], a_prev2_0) if use_prev2 else (S0, v0, start["a_last"])
    _, (r, d, ins) = jax.lax.scan(step, init, (n_q, n_qd, cmds, phases, taps), unroll=c.imag_unroll)
    alive = jnp.cumprod(1 - d, 0)
    alive_before = jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1]), 0)
    disc = xs.imag_gam(scale) ** jnp.arange(H, dtype=jnp.float32)[:, None]
    G = task.imag_return(r, d, alive_before, disc, c.pi_term_credit)
    return -G.mean(), ({"G": G.mean(), "r": (alive_before * r).sum(0).mean() / H, "surv": alive[-1].mean()}, ins)


def imagine_grad(xs, pi, wm, wm_b, start, keys, scale, heights, critic=None, critic_b=None):
    """((loss, statistics[, crit_data]), gradient of the policy), as jax.value_and_grad(train.XSoma.imagine, has_aux=True)."""
    c = xs.cfg
    taps = [jnp.zeros((c.horizon, c.pi_batch, layer["b"].shape[0]), BF16) for layer in pi]
    if c.kin:
        from . import lean

        (loss, aux_all), (g, dt) = jax.value_and_grad(partial(lean.imagine, xs), argnums=(0, 1), has_aux=True)(pi, taps, wm, wm_b, start, keys, scale, heights, critic=critic, critic_b=critic_b)
        grads = [{**gl, **d} for gl, d in zip(g, deferred_grads(aux_all[1], dt))]
        if critic is not None and bool(getattr(c, "critic", 0)):
            return (loss, aux_all[0], aux_all[2]), grads
        return (loss, aux_all[0]), grads
    if critic is not None and bool(getattr(c, "critic", 0)):
        raise ValueError("--critic 1 with --fast 1 requires --kin >= 1")
    (loss, (aux, ins)), (g, dt) = jax.value_and_grad(partial(imagine, xs), argnums=(0, 1), has_aux=True)(pi, taps, wm, wm_b, start, keys, scale, heights)
    grads = [{**gl, **d} for gl, d in zip(g, deferred_grads(ins, dt))]
    return (loss, aux), grads

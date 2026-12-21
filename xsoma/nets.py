"""Networks as pure functions on parameter pytrees: the world model and the policy.

A robot state is a tuple S = (p, R, v, w, q, qd): pelvis position and rotation, the pelvis's linear and angular velocity in the
world frame, and the joint positions and velocities.

- World model: XMimic's semi-implicit structured MLP. From a state and the PD target of the step it predicts the state one policy
  step later. Its input does not depend on where the robot stands or which way it faces: the state in the robot's own frames, the
  PD error of the step's joint target, the terrain under the robot (pelvis height and the clearance of every sole collider point
  over the exact terrain surface, as in Terrain-Grounded Imagination) and the dynamics context xi of the env. Its output is a set
  of changes in the robot's own frames: the velocities change by the predicted amount, and the position, rotation and joint angles
  advance by the drift of their velocities (weight 0.625 on the new velocity, for 4 substeps) plus a predicted correction.
- Policy: an MLP 100 -> 512 -> LayerNorm -> ELU -> 256 -> ELU -> 128 -> ELU -> 29, orthogonal init (gain sqrt 2, last layer
  0.01): the action is Holosoma's raw action (joint target q0 + 0.25 a).
Matmuls run in bf16 with fp32 accumulation; with bf16 outputs (`mlp_apply(..., out_bf16=True)`, as torch autocast) the backward
pass runs on bf16 tensor cores too. Normalizers and state integration stay fp32.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .rot import mat_to_6d, mm3, mv3, so3_exp, so3_log, tr3, yaw_mat

BF16 = jnp.bfloat16


def mlp_init(key, sizes, layer_norm=False, norm="ln"):
    """torch.nn.Linear's default init (U(+-1/sqrt(fan_in))); weights stored (in, out); LayerNorm on every hidden layer if set."""
    layers = []
    for k, (i, o) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        kw, kb = jax.random.split(k)
        bound = 1.0 / np.sqrt(i)
        layers.append({"w": jax.random.uniform(kw, (i, o), minval=-bound, maxval=bound), "b": jax.random.uniform(kb, (o,), minval=-bound, maxval=bound)})
    if layer_norm:
        for layer in layers[:-1]:
            if norm == "rms":  # TRACK NN: RMSNorm, a gain and no bias
                layer["rms_g"] = jnp.ones(layer["b"].shape[0])
            else:
                layer["ln_g"], layer["ln_b"] = jnp.ones(layer["b"].shape[0]), jnp.zeros(layer["b"].shape[0])
    return layers


def mlp_apply(layers, x, act, ln_eps: float = 1e-5, out_bf16: bool = False):
    """Apply an MLP: every layer but the last is Linear, then LayerNorm if the layer has `ln_g`, then `act`; the last layer is
    Linear only. Matmuls take bf16 inputs and accumulate in fp32; `out_bf16` makes their outputs bf16 too (see above)."""
    h = x
    out = BF16 if out_bf16 else jnp.float32
    for i, layer in enumerate(layers):
        h = jnp.dot(h.astype(BF16), layer["w"].astype(BF16), preferred_element_type=out).astype(jnp.float32) + layer["b"]
        if i == len(layers) - 1:
            return h
        if "ln_g" in layer:
            mu = h.mean(-1, keepdims=True)
            var = ((h - mu) ** 2).mean(-1, keepdims=True)
            h = (h - mu) * jax.lax.rsqrt(var + ln_eps) * layer["ln_g"] + layer["ln_b"]
        elif "rms_g" in layer:  # TRACK NN: RMSNorm (arXiv 1910.07467): one row reduction, no mean pass
            h = h * jax.lax.rsqrt((h * h).mean(-1, keepdims=True) + ln_eps) * layer["rms_g"]
        h = act(h)


def muon_mask(layers):
    """Which leaves train with Muon: the weight matrices of the layers between the first and the last, not the biases or the
    LayerNorm parameters."""
    return [{k: (k == "w" and 0 < i < len(layers) - 1) for k in layer} for i, layer in enumerate(layers)]


# ---------------------------------------------------------------- running normalizer
# mean, variance and sample count of all data seen so far, merged batch by batch (not trained by gradients)
def rn_init(dim: int):
    return {"mean": jnp.zeros(dim), "var": jnp.ones(dim), "count": jnp.zeros(())}


def rn_update(st, x, max_count: float = 2e8, weights=None):
    """Merge the batch statistics (rows with weight 0 left out) until max_count samples, then freeze."""
    x = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
    wt = jnp.ones(x.shape[0]) if weights is None else weights.reshape(-1).astype(jnp.float32)
    n = jnp.maximum(wt.sum(), 1.0)
    m = (x * wt[:, None]).sum(0) / n
    v = (((x - m) ** 2) * wt[:, None]).sum(0) / n
    cnt = st["count"]
    tot = cnt + n
    delta = m - st["mean"]
    mean = st["mean"] + delta * n / tot
    var = (st["var"] * cnt + v * n + delta**2 * cnt * n / tot) / tot
    live = (cnt < max_count) & jnp.all(jnp.isfinite(mean)) & jnp.all(jnp.isfinite(var))
    return {"mean": jnp.where(live, mean, st["mean"]), "var": jnp.where(live, var, st["var"]), "count": jnp.where(live, tot, cnt)}


def rn_apply(st, x, eps: float = 1e-2):
    """Normalize x with the running mean and standard deviation; eps keeps the division stable for dimensions that hardly vary."""
    return (x - st["mean"]) / jnp.sqrt(st["var"] + eps**2)


def rn_std(st, eps: float = 1e-2):
    """The running standard deviation, with the same eps floor."""
    return jnp.sqrt(st["var"] + eps**2)


# ---------------------------------------------------------------- state features
def invariant_features(S, h, strapdown: bool = False):
    """Heading- and position-invariant state: pelvis height over the terrain, tilt (6-d rotation relative to the heading),
    body-frame velocities, joint positions and velocities. When strapdown=True, uses singularity-free body-frame gravity
    [R20, R21, 0, R22, 0, 0] (same shape and sagittal mirror sign as 6-d tilt)."""
    p, R, v, w, q, qd = S
    Rt = tr3(R)
    if strapdown:
        z0 = jnp.zeros_like(R[..., 2, 0])
        ori6 = jnp.stack((R[..., 2, 0], R[..., 2, 1], z0, R[..., 2, 2], z0, z0), -1)
    else:
        ori6 = mat_to_6d(mm3(tr3(yaw_mat(R)), R))
    return jnp.concatenate((h[..., None], ori6, mv3(Rt, v), mv3(Rt, w), q, qd), -1)


# ---------------------------------------------------------------- world model
DRIFT_W = 0.625  # weight of the new velocity in the drift: (n + 1) / (2 n) for n = 4 semi-implicit physics substeps


def wm_init(key, in_dim: int, out_dim: int, hidden, norm="ln"):
    """World-model parameters and normalizers. The last layer starts at zero, so the untrained network predicts the mean change
    of the data (the output normalizer's mean)."""
    layers = mlp_init(key, [in_dim, *hidden, out_dim], layer_norm=True, norm=norm)
    layers[-1]["w"] = jnp.zeros_like(layers[-1]["w"])
    layers[-1]["b"] = jnp.zeros_like(layers[-1]["b"])
    return {"net": layers}, {"in_norm": rn_init(in_dim), "out_norm": rn_init(out_dim), "inc_norm": rn_init(out_dim)}


def wm_inputs(S, h, soles, tgt, xi, strapdown: bool = False):
    """The network's input: the invariant state, the sole clearances, the PD error of the target (joint target minus q) and xi."""
    return jnp.concatenate((invariant_features(S, h, strapdown=strapdown), soles, tgt - S[4], xi), -1)


def _drift(S, v1, w1, qd1, dt, strapdown: bool = False):
    """The displacement over dt that the velocities alone explain, with weight DRIFT_W on the new velocity: position in the
    heading (or body, if strapdown) frame, rotation vector in the pelvis frame, joint angles."""
    p, R, v, w, q, qd = S
    a, b = dt * (1 - DRIFT_W), dt * DRIFT_W
    Ht = tr3(R) if strapdown else tr3(yaw_mat(R))
    return mv3(Ht, a * v + b * v1), mv3(tr3(R), a * w + b * w1), a * qd + b * qd1


def increments(S, S1, strapdown: bool = False):
    """The change from S to S1 in the robot's own frames: position (heading or body frame), rotation (rotation vector in the
    pelvis frame), velocities (pelvis frame), q and qd."""
    p, R, v, w, q, qd = S
    p1, R1, v1, w1, q1, qd1 = S1
    Rt = tr3(R)
    Ht = Rt if strapdown else tr3(yaw_mat(R))
    return jnp.concatenate((mv3(Ht, p1 - p), so3_log(mm3(Rt, R1)), mv3(Rt, v1 - v), mv3(Rt, w1 - w), q1 - q, qd1 - qd), -1)


def _split(d, J):
    """Split a change vector of size 12 + 2 J into dp, dth, dv, dw, dq, dqd."""
    return jnp.split(d, np.cumsum([3, 3, 3, 3, J])[:5], -1)


def wm_targets(S, S1, dt, strapdown: bool = False):
    """What the network learns to predict: the increments from S to S1, with the drift of the new velocities taken off the
    position, rotation and joint angles."""
    J = S[4].shape[-1]
    dp, dth, dv, dw, dq, dqd = _split(increments(S, S1, strapdown=strapdown), J)
    gp, gth, gq = _drift(S, S1[2], S1[3], S1[5], dt, strapdown=strapdown)
    return jnp.concatenate((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)


def wm_integrate(S, d, dt, strapdown: bool = False):
    """The next state from the network's output d (in real units): the velocities add their predicted changes, then position,
    rotation and joint angles advance by the drift of the new velocities plus their predicted corrections."""
    p, R, v, w, q, qd = S
    dp, dth, dv, dw, dq, dqd = _split(d, q.shape[-1])
    v1, w1, qd1 = v + mv3(R, dv), w + mv3(R, dw), qd + dqd
    gp, gth, gq = _drift(S, v1, w1, qd1, dt, strapdown=strapdown)
    H = R if strapdown else yaw_mat(R)
    return p + mv3(H, dp + gp), mm3(R, so3_exp(dth + gth)), v1, w1, q + dq + gq, qd1


def wm_step(params, bufs, S, h, soles, tgt, xi, dt, out_bf16=False, strapdown: bool = False):
    """The next state after dt, from the state S, the pelvis height h over the terrain, the sole clearances, the PD target tgt
    of the joints and the context xi. States are (p, R, v, w, q, qd) with p, v and w in the world frame. The network works on
    normalized inputs and outputs."""
    y = mlp_apply(params["net"], rn_apply(bufs["in_norm"], wm_inputs(S, h, soles, tgt, xi, strapdown=strapdown)), jax.nn.silu, out_bf16=out_bf16)
    return wm_integrate(S, y * rn_std(bufs["out_norm"], 1e-4) + bufs["out_norm"]["mean"], dt, strapdown=strapdown)


def state_error(S_hat, S, strapdown: bool = False):
    """The error of a predicted state S_hat against the true S in the frames of `increments`: position in the true heading
    (or body, if strapdown) frame, rotation as a rotation vector, velocities in the true pelvis frame, q and qd."""
    p, R, v, w, q, qd = S
    ph, Rh, vh, wh, qh, qdh = S_hat
    Rt = tr3(R)
    Ht = Rt if strapdown else tr3(yaw_mat(R))
    return jnp.concatenate((mv3(Ht, ph - p), so3_log(mm3(Rt, Rh)), mv3(Rt, vh - v), mv3(Rt, wh - w), qh - q, qdh - qd), -1)


# ---------------------------------------------------------------- policy
def pi_init(key, obs_dim: int, act_dim: int, norm="ln", hidden=(512, 256, 128)):
    """Policy parameters: layers of 512, 256 and 128 units, orthogonal weights, zero biases, a LayerNorm after the first layer."""
    orth = jax.nn.initializers.orthogonal
    sizes = [obs_dim, *hidden, act_dim]  # TRACK NN: --pi_hidden
    gains = [np.sqrt(2)] * len(hidden) + [0.01]
    layers = [{"w": orth(g)(k, (i, o)), "b": jnp.zeros(o)} for k, (i, o), g in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:]), gains)]
    if norm == "rms":  # TRACK NN
        layers[0]["rms_g"] = jnp.ones(sizes[1])
    elif norm == "ln":
        layers[0]["ln_g"], layers[0]["ln_b"] = jnp.ones(sizes[1]), jnp.zeros(sizes[1])
    return layers


def pi_apply(layers, o, out_bf16=False):
    """The policy's raw action for the actor observation `o`: Holosoma's action, before its 0.25 scale and the default pose."""
    return mlp_apply(layers, o, jax.nn.elu, ln_eps=1e-6, out_bf16=out_bf16)


# ---------------------------------------------------------------- HL-Gauss critic bootstrap (opt-in, zero inference cost)
HLG_ATOMS = 51
HLG_SIGMA_RATIO = 0.75


def hl_gauss_support(v_min: float, v_max: float, num_atoms: int = HLG_ATOMS):
    edges = jnp.linspace(jnp.float32(v_min), jnp.float32(v_max), int(num_atoms) + 1, dtype=jnp.float32)
    return jnp.float32(0.5) * (edges[:-1] + edges[1:])


def hl_gauss_targets(y, v_min: float, v_max: float, num_atoms: int = HLG_ATOMS, sigma_ratio: float = HLG_SIGMA_RATIO):
    v0, v1, k = jnp.float32(v_min), jnp.float32(v_max), int(num_atoms)
    sigma = jnp.float32(sigma_ratio) * (v1 - v0) / jnp.float32(k)
    edges = jnp.linspace(v0, v1, k + 1, dtype=jnp.float32)
    yc = jnp.clip(jnp.asarray(y, dtype=jnp.float32), v0, v1)
    inv_s_sqrt2 = jnp.float32(1.0) / (jnp.sqrt(jnp.float32(2.0)) * sigma)
    cdf = jax.scipy.special.erf((edges - yc[..., None]) * inv_s_sqrt2)
    z = jnp.maximum(cdf[..., -1] - cdf[..., 0], jnp.float32(1e-12))
    probs = jnp.maximum((cdf[..., 1:] - cdf[..., :-1]) / z[..., None], jnp.float32(0.0))
    return probs / jnp.maximum(probs.sum(-1, keepdims=True), jnp.float32(1e-12))


def critic_init(key, in_dim: int, hidden=(256, 128), norm="rms", num_atoms: int = HLG_ATOMS, v_min: float = -15.0, v_max: float = 50.0):
    """Lightweight HL-Gauss value network, zero-initialized to predict E[V] = 0.0."""
    layers = mlp_init(key, [in_dim, *hidden, int(num_atoms)], layer_norm=True, norm=norm)
    layers[-1]["w"] = jnp.zeros_like(layers[-1]["w"])
    p0 = hl_gauss_targets(jnp.float32(0.0), v_min, v_max, num_atoms)
    layers[-1]["b"] = jnp.log(jnp.maximum(p0, jnp.float32(1e-8)))
    return {"net": layers}, {"norm": rn_init(in_dim)}


def critic_logits(params, bufs, x):
    return mlp_apply(params["net"], rn_apply(bufs["norm"], x), jax.nn.elu, ln_eps=1e-5)


def critic_value(params, bufs, x, v_min: float = -15.0, v_max: float = 50.0, num_atoms: int = HLG_ATOMS):
    probs = jax.nn.softmax(critic_logits(params, bufs, x).astype(jnp.float32), axis=-1)
    return jnp.sum(probs * hl_gauss_support(v_min, v_max, num_atoms), axis=-1)


def critic_hlg_loss(params, bufs, x, targets, v_min: float = -15.0, v_max: float = 50.0, num_atoms: int = HLG_ATOMS, sigma_ratio: float = HLG_SIGMA_RATIO):
    logits = critic_logits(params, bufs, x).astype(jnp.float32)
    probs = jax.lax.stop_gradient(hl_gauss_targets(targets, v_min, v_max, num_atoms, sigma_ratio))
    logp = jax.nn.log_softmax(logits, axis=-1)
    return -(probs * logp).sum(-1).mean()

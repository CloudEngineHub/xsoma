"""MuonAdam and Adam as pure functions (as in XMimic: xmimic/optim.py, which matches blinkmimic/optim.py).

Muon runs on the leaves where ``mask`` is True (the hidden weight matrices): it replaces a matrix's update by an approximately
orthogonal one, found with a few Newton-Schulz iterations. Adam runs on all other leaves. ``ok`` (0-dim bool) gates the whole
step: where it is False, parameters and every optimizer state are returned unchanged, so a skipped update leaves no trace
(BlinkMimic's --no_sync skip of a non-finite policy update).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

NS_COEFFS = (3.4445, -4.775, 2.0315)  # the coefficients of Muon's quintic iteration
POLAR_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _ns_coeffs(steps: int, polar: int):
    if polar:
        assert 1 <= steps <= len(POLAR_COEFFS), f"ns_polar=1 supports 1..{len(POLAR_COEFFS)} steps, got {steps}"
        return POLAR_COEFFS[:steps]
    return (NS_COEFFS,) * steps


def newton_schulz(G, steps: int = 5, eps: float = 1e-7, polar: int = 0):
    """Approximately orthogonalize G with Muon's quintic Newton-Schulz iteration, in bf16 on the wide orientation of G."""
    X = G.astype(jnp.bfloat16)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    denom = jnp.maximum(jnp.linalg.norm(X.astype(jnp.float32)), eps)
    if polar:
        denom = denom * 1.02
    X = X / denom.astype(jnp.bfloat16)
    coeffs = _ns_coeffs(steps, polar)
    for idx_s, (a, b, c) in enumerate(coeffs):
        if polar and idx_s < len(coeffs) - 1:
            a, b, c = a / 1.01, b / (1.01**3), c / (1.01**5)
        A = jnp.dot(X, X.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        B = (b * A.astype(jnp.float32) + c * jnp.dot(A, A, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        X = (a * X.astype(jnp.float32) + jnp.dot(B, X, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
    return X.T if tall else X


def newton_schulz_batched(G, steps: int = 5, eps: float = 1e-7, polar: int = 0):
    """Batched Newton-Schulz over a stack (n, rows, cols) of same-shape matrices (ported from xmimic/fast_nets.py)."""
    X = G.astype(jnp.bfloat16)
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = jnp.swapaxes(X, -1, -2)
    nrm = jnp.sqrt(jnp.sum(jnp.square(X.astype(jnp.float32)), axis=(-2, -1), keepdims=True))
    denom = jnp.maximum(nrm, eps)
    if polar:
        denom = denom * 1.02
    X = X / denom.astype(jnp.bfloat16)
    bmm = partial(jnp.einsum, preferred_element_type=jnp.float32)
    coeffs = _ns_coeffs(steps, polar)
    for idx_s, (a, b, c) in enumerate(coeffs):
        if polar and idx_s < len(coeffs) - 1:
            a, b, c = a / 1.01, b / (1.01**3), c / (1.01**5)
        A = bmm("nij,nkj->nik", X, X).astype(jnp.bfloat16)
        B = (b * A.astype(jnp.float32) + c * bmm("nij,njk->nik", A, A)).astype(jnp.bfloat16)
        X = (a * X.astype(jnp.float32) + bmm("nij,njk->nik", B, X)).astype(jnp.bfloat16)
    return jnp.swapaxes(X, -1, -2) if tall else X


def newton_schulz_sym(G, steps: int = 5, eps: float = 1e-7, polar: int = 0):
    """Exact block-diagonal Newton-Schulz for half-swap mirror-tied matrices [[A, B], [B, A]] (75% fewer FLOPs)."""
    n, M, N = G.shape
    a, b = jnp.split(G[:, : M // 2].astype(jnp.float32), 2, axis=-1)
    uv = jnp.stack((a + b, a - b), axis=1).astype(jnp.bfloat16)
    tall = uv.shape[-2] > uv.shape[-1]
    if tall:
        uv = jnp.swapaxes(uv, -1, -2)
    nrm = jnp.sqrt(jnp.sum(jnp.square(uv.astype(jnp.float32)), axis=(-3, -2, -1), keepdims=True))
    denom = jnp.maximum(nrm, eps) * (1.02 if polar else 1.0)
    X = (uv / denom.astype(jnp.bfloat16)).reshape(n * 2, uv.shape[-2], uv.shape[-1])
    bmm = partial(jnp.einsum, preferred_element_type=jnp.float32)
    coeffs = _ns_coeffs(steps, polar)
    for idx_s, (ca, cb, cc) in enumerate(coeffs):
        if polar and idx_s < len(coeffs) - 1:
            ca, cb, cc = ca / 1.01, cb / (1.01**3), cc / (1.01**5)
        A = bmm("nij,nkj->nik", X, X).astype(jnp.bfloat16)
        B = (cb * A.astype(jnp.float32) + cc * bmm("nij,njk->nik", A, A)).astype(jnp.bfloat16)
        X = (ca * X.astype(jnp.float32) + bmm("nij,njk->nik", B, X)).astype(jnp.bfloat16)
    X = (jnp.swapaxes(X, -1, -2) if tall else X).reshape(n, 2, M // 2, N // 2).astype(jnp.float32)
    u, v = X[:, 0], X[:, 1]
    oa, ob = 0.5 * (u + v), 0.5 * (u - v)
    return jnp.concatenate((jnp.concatenate((oa, ob), -1), jnp.concatenate((ob, oa), -1)), -2)


def init(params, mask):
    """Optimizer state: a momentum buffer for each Muon leaf, Adam's two moments for each other leaf, and a step count."""

    def leaf(p, m):
        return {"buf": jnp.zeros_like(p)} if m else {"m": jnp.zeros_like(p), "v": jnp.zeros_like(p)}

    return {"leaves": jax.tree.map(leaf, params, mask), "t": jnp.zeros((), jnp.int32)}


def clip_by_global_norm(grads, max_norm: float):
    """torch.nn.utils.clip_grad_norm_: returns the clipped grads and the total norm before clipping."""
    norm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(grads)))
    coef = jnp.minimum(max_norm / (norm + 1e-6), 1.0)
    return jax.tree.map(lambda g: g * coef, grads), norm


def _normuon(upd):
    """NorMuon: equalize per-output-neuron RMS while preserving matrix Frobenius norm (exact for mirror-tied blocks)."""
    sq = upd * upd
    rms_col = jnp.sqrt(jnp.mean(sq, axis=-2, keepdims=True) + 1e-12)
    rms_all = jnp.sqrt(jnp.mean(sq, axis=(-2, -1), keepdims=True) + 1e-12)
    return upd * (rms_all / rms_col)


def step(params, grads, state, mask, lr, betas=(0.9, 0.999), eps: float = 1e-8, momentum: float = 0.95, ok=None, ns_steps: int = 5, ns_polar: int = 0, sym_block: bool = False, normuon: bool = False, wd: float = 0.0):
    """One MuonAdam step (Adam only where mask is all False), batching same-shape Muon matrices."""
    b1, b2 = betas
    t = state["t"] + 1
    bc1, bc2 = 1 - b1**t.astype(jnp.float32), 1 - b2**t.astype(jnp.float32)
    flat_p, tdef = jax.tree.flatten(params)
    flat_g = tdef.flatten_up_to(grads)
    flat_s = tdef.flatten_up_to(state["leaves"])
    flat_m = tdef.flatten_up_to(mask)
    new_p, new_s = [None] * len(flat_p), [None] * len(flat_p)
    groups = {}
    for i, (p, g, s, m) in enumerate(zip(flat_p, flat_g, flat_s, flat_m)):
        if m:
            groups.setdefault(p.shape, []).append(i)
            continue
        mm = b1 * s["m"] + (1 - b1) * g
        vv = b2 * s["v"] + (1 - b2) * g * g
        p_dec = p * (1.0 - lr * wd) if (wd and p.ndim == 2) else p
        new_p[i] = p_dec - (lr / bc1) * mm / (jnp.sqrt(vv) / jnp.sqrt(bc2) + eps)
        new_s[i] = {"m": mm, "v": vv}
    for shape, idx in groups.items():
        bufs = [momentum * flat_s[i]["buf"] + (1 - momentum) * flat_g[i] for i in idx]
        ratio = 0.2 * max(shape[0], shape[1]) ** 0.5
        use_sym = sym_block and shape[0] % 2 == 0 and shape[1] % 2 == 0 and max(shape) >= 512
        if len(idx) == 1 and not use_sym:
            i = idx[0]
            upd = newton_schulz(flat_g[i] + momentum * (bufs[0] - flat_g[i]), steps=ns_steps, polar=ns_polar).astype(jnp.float32)
            if normuon:
                upd = _normuon(upd)
            p_dec = flat_p[i] * (1.0 - lr * wd) if wd else flat_p[i]
            new_p[i] = p_dec - lr * ratio * upd
            new_s[i] = {"buf": bufs[0]}
        else:
            nest = jnp.stack([flat_g[i] + momentum * (bf - flat_g[i]) for i, bf in zip(idx, bufs)])
            upd = (newton_schulz_sym if use_sym else newton_schulz_batched)(nest, steps=ns_steps, polar=ns_polar).astype(jnp.float32)
            if normuon:
                upd = _normuon(upd)
            for k, i in enumerate(idx):
                p_dec = flat_p[i] * (1.0 - lr * wd) if wd else flat_p[i]
                new_p[i] = p_dec - lr * ratio * upd[k]
                new_s[i] = {"buf": bufs[k]}
    new_p = tdef.unflatten(new_p)
    new_s = {"leaves": tdef.unflatten(new_s), "t": t}
    if ok is None:
        return new_p, new_s
    keep = lambda new, old: jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, old)  # noqa: E731
    return keep(new_p, params), keep(new_s, state)


def ema(avg, live, decay: float, first):
    """Exponential moving average of the weights, avg + (1 - decay) * (live - avg), as torch's AveragedModel with
    get_ema_multi_avg_fn. On the first update (`first` is True) it copies the live weights instead."""
    return jax.tree.map(lambda a, l: jnp.where(first, l, a + (1 - decay) * (l - a)), avg, live)

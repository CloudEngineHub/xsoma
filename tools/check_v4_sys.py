"""Parity & microbenchmark tests for XSoma v4 sys kernels:
  1. D1: xs_tail_obs_fwd / xs_tail_obs_bwd vs JAX (lean.tail_raw + obs concat/clip/bf16)
  2. D2: xs_wmin_fwd / xs_wmin_bwd / xs_wmin_blend_bwd / xs_wmin_fit_fwd / xs_wmin_fit_bwd vs JAX
  3. D3: lnk across ALL widths NS=(512, 384, 256, 128) with current XS_LNK_CPT / XS_LNK_RB / XS_LNK_VEC
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")
os.environ.setdefault("XS_TAIL_OBS", "1")
os.environ.setdefault("XS_LNK_VEC", "1")
os.environ.setdefault("XS_LNK_FAST", "0")

import jax
import jax.numpy as jnp
import numpy as np

import xsoma.train as T
from xsoma import fast, lean, lnk, nets, tailk, task, wmink
from xsoma.sim import unflatten

F32 = jnp.float32
BF16 = jnp.bfloat16


def check_lnk_all_widths(B=256):
    assert lnk.available(), lnk.why_not()
    print(f"=== D3: lnk parity (B={B}, CPT={lnk.CPT}, RB={lnk.RB}, VEC={os.environ.get('XS_LNK_VEC')}, FAST={os.environ.get('XS_LNK_FAST')}) ===", flush=True)
    ks = jax.random.split(jax.random.PRNGKey(7), 6)
    for n in lnk.NS:
        for kind, eps, norm in lnk.KINDS:
            rms = norm == "rms"
            u = (1.5 * jax.random.normal(ks[0], (B, n), F32)).astype(BF16)
            b = 0.2 * jax.random.normal(ks[1], (n,), F32)
            g = 1.0 + 0.2 * jax.random.normal(ks[2], (n,), F32)
            lb = 0.2 * jax.random.normal(ks[3], (n,), F32)
            da = jax.random.normal(ks[4], (B, n), F32).astype(BF16)

            def ref(u_, b_, g_, lb_):
                if rms:
                    return fast.RMS_ACT[kind](u_.astype(F32) + b_, g_, eps).astype(BF16)
                return fast.LN_ACT[kind](u_.astype(F32) + b_, g_, lb_, eps).astype(BF16)

            def ker(u_, b_, g_, lb_):
                return lnk.ln_act(kind, eps, u_, None, b_, g_, None if rms else lb_, True, BF16, norm)

            a_ref = jax.jit(ref)(u, b, g, lb)
            a_ker = jax.jit(ker)(u, b, g, lb)
            diff = float(jnp.abs(a_ref.astype(F32) - a_ker.astype(F32)).max())
            eq = float((a_ref == a_ker).mean())
            assert not bool(jnp.isnan(a_ker).any()), f"NaN in lnk fwd n={n} {kind} {norm}"
            assert diff < 0.05 and eq > 0.90, f"lnk fwd mismatch n={n} {kind} {norm}: diff={diff} eq={eq}"

            g_ref = jax.jit(lambda u_, b_, g_, lb_, da_: jax.vjp(ref, u_, b_, g_, lb_)[1](da_))(u, b, g, lb, da)
            g_ker = jax.jit(lambda u_, b_, g_, lb_, da_: jax.vjp(ker, u_, b_, g_, lb_)[1](da_))(u, b, g, lb, da)
            du_rel = float(jnp.linalg.norm(g_ker[0].astype(F32) - g_ref[0].astype(F32)) / (jnp.linalg.norm(g_ref[0].astype(F32)) + 1e-30))
            dg_rel = float(jnp.linalg.norm(g_ker[2] - g_ref[2]) / (jnp.linalg.norm(g_ref[2]) + 1e-30))
            assert du_rel < 2e-2 and dg_rel < 1e-2, f"lnk bwd mismatch n={n} {kind} {norm}: du={du_rel} dg={dg_rel}"
            if n == 128 or (kind == "silu" and norm == "rms"):
                print(f"  N={n:3d} {kind:4s} {norm:3s} bf16: fwd_max={diff:.4f} eq={eq:.4f} du_rel={du_rel:.3e} dg_rel={dg_rel:.3e}", flush=True)
    # Time N=512, 384, 256, 128 rms_silu & rms_elu bf16 at B=256 and B=768
    for Bt in (256, 768):
        reps = 256
        parts = []
        for n in lnk.NS:
            kid = lnk.kid_of("silu", 1e-5, "bf16", False, "rms", n)
            u = jax.random.normal(ks[0], (Bt, n), F32).astype(BF16)
            v = jnp.ones((n,), F32)
            da = jax.random.normal(ks[4], (Bt, n), F32).astype(BF16)

            def pair(u_, d_):
                a_, vjp = jax.vjp(lambda z: lnk.ln_act("silu", 1e-5, z, None, v, v, None, False, BF16, "rms"), u_)
                return a_, vjp(d_)[0]

            fn = jax.jit(lambda u_, d_: jax.lax.scan(lambda c, _: (pair(*c), None), (u_, d_), None, length=reps)[0])
            jax.block_until_ready(fn(u, da))
            best = 1e9
            for _ in range(5):
                t0 = time.perf_counter()
                jax.block_until_ready(fn(u, da))
                best = min(best, time.perf_counter() - t0)
            parts.append(f"N{n}={best / reps * 1e6:.2f}us")
        print(f"  time B={Bt} rms_silu (no sums): " + "  ".join(parts), flush=True)


def check_wmin(xs, B=256):
    assert wmink.available(), wmink.why_not()
    ln = lean.get(xs)
    J, ns, nxi = task.J, ln.ns, 72
    print(f"=== D2: wmink parity (B={B}, J={J}, ns={ns}, nxi={nxi}) ===", flush=True)
    ks = jax.random.split(jax.random.PRNGKey(11), 10)
    Fe = jax.random.normal(ks[0], (B, ln.nF), F32)
    S = jax.random.normal(ks[1], (B, 18 + 2 * J), F32)
    a = 40.0 * jax.random.normal(ks[2], (B, J), F32)  # hit clip intentionally on some entries
    al = 40.0 * jax.random.normal(ks[3], (B, J), F32)
    ap2 = 40.0 * jax.random.normal(ks[4], (B, J), F32)
    delay = jax.random.randint(ks[5], (B,), 0, 2)
    delay_b = jax.random.randint(ks[5], (B,), 0, 7)
    d_body = 13 + 3 * J + ns
    im = jax.random.normal(ks[6], (d_body + nxi,), F32)
    ii = jnp.abs(jax.random.normal(ks[7], (d_body + nxi,), F32)) + 0.1
    xi = jax.random.normal(ks[8], (B, nxi), F32)
    gx = jax.random.normal(ks[9], (B, d_body + nxi), F32).astype(BF16)
    def_q = jnp.asarray(task.DEFAULT_Q, F32)
    im_b, ii_b = im[:d_body], ii[:d_body]
    xi_norm = (xi - im[d_body:]) * ii[d_body:]
    xi_bf = xi_norm.astype(BF16)

    # 1) imagine (no blend)
    def ref_nb(Fe_, S_, a_, al_):
        tgt = jnp.clip(jnp.where(delay[:, None] == 0, a_, al_), -task.ACTION_CLIP, task.ACTION_CLIP)
        xb = (jnp.concatenate((Fe_[:, :13], S_[:, 18:], Fe_[:, 13 : 13 + ns], (def_q + task.ACTION_SCALE * tgt) - S_[:, 18 : 18 + J]), -1) - im_b) * ii_b
        return jnp.concatenate((xb, xi_norm), -1).astype(BF16)

    def ker_nb(Fe_, S_, a_, al_):
        return wmink.apply(Fe_, S_, a_, al_, al_, delay.astype(F32), im_b, ii_b, def_q, xi_bf, False, ns)

    xr, xk = jax.jit(ref_nb)(Fe, S, a, al), jax.jit(ker_nb)(Fe, S, a, al)
    max_d = float(jnp.abs(xr.astype(F32) - xk.astype(F32)).max())
    eq = float((xr == xk).mean())
    gr = jax.jit(lambda *z: jax.vjp(ref_nb, *z)[1](gx))(Fe, S, a, al)
    gk = jax.jit(lambda *z: jax.vjp(ker_nb, *z)[1](gx))(Fe, S, a, al)
    rels = [float(jnp.linalg.norm(k_ - r_) / (jnp.linalg.norm(r_) + 1e-30)) for r_, k_ in zip(gr, gk)]
    print(f"  imagine (no blend): fwd_max={max_d:.4e} eq={eq:.5f} bwd_rel={[round(v, 6) for v in rels]}", flush=True)
    assert max_d < 1e-2 and eq > 0.995 and max(rels) < 1e-4

    # 2) imagine (blend)
    def ref_bl(Fe_, S_, a_, al_, ap2_):
        tgt = jnp.clip(task.delay_blend(delay_b, a_, al_, ap2_), -task.ACTION_CLIP, task.ACTION_CLIP)
        xb = (jnp.concatenate((Fe_[:, :13], S_[:, 18:], Fe_[:, 13 : 13 + ns], (def_q + task.ACTION_SCALE * tgt) - S_[:, 18 : 18 + J]), -1) - im_b) * ii_b
        return jnp.concatenate((xb, xi_norm), -1).astype(BF16)

    def ker_bl(Fe_, S_, a_, al_, ap2_):
        return wmink.apply(Fe_, S_, a_, al_, ap2_, delay_b.astype(F32), im_b, ii_b, def_q, xi_bf, True, ns)

    xr, xk = jax.jit(ref_bl)(Fe, S, a, al, ap2), jax.jit(ker_bl)(Fe, S, a, al, ap2)
    max_d = float(jnp.abs(xr.astype(F32) - xk.astype(F32)).max())
    eq = float((xr == xk).mean())
    gr = jax.jit(lambda *z: jax.vjp(ref_bl, *z)[1](gx))(Fe, S, a, al, ap2)
    gk = jax.jit(lambda *z: jax.vjp(ker_bl, *z)[1](gx))(Fe, S, a, al, ap2)
    rels = [float(jnp.linalg.norm(k_ - r_) / (jnp.linalg.norm(r_) + 1e-30)) for r_, k_ in zip(gr, gk)]
    print(f"  imagine (blend):    fwd_max={max_d:.4e} eq={eq:.5f} bwd_rel={[round(v, 6) for v in rels]}", flush=True)
    assert max_d < 1e-2 and eq > 0.995 and max(rels) < 1e-4

    # 3) wm_rollout fit
    qt = def_q + 0.25 * a

    def ref_fit(Fe_, S_):
        x_in = jnp.concatenate((Fe_[:, :13], S_[:, 18:], Fe_[:, 13 : 13 + ns], qt - S_[:, 18 : 18 + J], xi), -1)
        return ((x_in - im) * ii).astype(BF16)

    def ker_fit(Fe_, S_):
        return wmink.apply_fit(Fe_, S_, qt, xi, im, ii, ns)

    xr, xk = jax.jit(ref_fit)(Fe, S), jax.jit(ker_fit)(Fe, S)
    max_d = float(jnp.abs(xr.astype(F32) - xk.astype(F32)).max())
    eq = float((xr == xk).mean())
    gr = jax.jit(lambda *z: jax.vjp(ref_fit, *z)[1](gx))(Fe, S)
    gk = jax.jit(lambda *z: jax.vjp(ker_fit, *z)[1](gx))(Fe, S)
    rels = [float(jnp.linalg.norm(k_ - r_) / (jnp.linalg.norm(r_) + 1e-30)) for r_, k_ in zip(gr, gk)]
    print(f"  wm_rollout fit:     fwd_max={max_d:.4e} eq={eq:.5f} bwd_rel={[round(v, 6) for v in rels]}", flush=True)
    assert max_d < 1e-2 and eq > 0.995 and max(rels) < 1e-4

    # Quick timing vs JAX (no blend, B=256)
    reps = 256
    for name, fn in (("wmink", ker_nb), ("jax", ref_nb)):
        def pair(Fe_, S_):
            x_, vjp = jax.vjp(lambda f, s: fn(f, s, a, al), Fe_, S_)
            gF, gS = vjp(x_)
            return Fe_ + 1e-3 * jnp.tanh(gF), S_ + 1e-3 * jnp.tanh(gS)

        prog = jax.jit(lambda f, s: jax.lax.scan(lambda c, _: (pair(*c), None), (f, s), None, length=reps)[0])
        jax.block_until_ready(prog(Fe, S))
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(prog(Fe, S))
            best = min(best, time.perf_counter() - t0)
        print(f"  time {name:5s} B={B}: {best / reps * 1e6:.2f} us/pair", flush=True)


def check_tail_obs(xs, env, wm_b, B=256):
    assert tailk.available(xs), tailk.why_not()
    ln, J, ns = lean.get(xs), task.J, lean.get(xs).ns
    print(f"=== D1: tail_obs parity (B={B}, J={J}, ns={ns}, facts={tailk._FACTS}) ===", flush=True)
    S = lean.pack_state(unflatten(env.data.qpos, env.data.qvel))[:B]
    ks = jax.random.split(jax.random.PRNGKey(21), 14)
    nrm = lambda k, sh, s=1.0: s * jax.random.normal(k, sh, F32)  # noqa: E731
    y, a, al = nrm(ks[0], (B, 12 + 2 * J), 0.05), nrm(ks[1], (B, J), 25.0), nrm(ks[2], (B, J), 0.5)
    ph, phn = jax.random.uniform(ks[3], (B, 2), maxval=6.28), jax.random.uniform(ks[4], (B, 2), maxval=6.28)
    cx = jnp.concatenate((jax.random.uniform(ks[5], (B, 3), minval=-1.0, maxval=1.0), jnp.cos(ph), jnp.sin(ph), jax.random.uniform(ks[6], (B, 2), maxval=0.1), nrm(ks[7], (B, 2 * J), 0.01)), -1)
    cxn = jnp.concatenate((jax.random.uniform(ks[8], (B, 3), minval=-1.0, maxval=1.0), jnp.cos(phn), jnp.sin(phn), jax.random.uniform(ks[9], (B, 2), maxval=0.1), nrm(ks[10], (B, 2 * J), 0.01)), -1)
    tab, scale = ln.table(env.world.heights), jnp.float32(0.7)
    out_std, out_mean = nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"]
    C = jax.jit(tailk.pack_consts)(tab, scale, out_std, out_mean)
    aux = (tab, C)
    tail_ref = tailk.make(xs)
    tail_obs = tailk.make_obs(xs)

    def ref(S_, y_, a_, al_):
        S1, F1, r, dn = tail_ref(S_, y_, a_, al_, cx, aux)
        obs = jnp.concatenate((a_, 0.25 * F1[:, 10:13], cxn[:, 2:3], cxn[:, 0:2], cxn[:, 3:5],
                               (S1[:, 18 : 18 + J] - task.DEFAULT_Q) + cxn[:, 9 : 9 + J], 0.05 * (S1[:, 18 + J :] + cxn[:, 9 + J :]),
                               F1[:, 13 + ns :], cxn[:, 5:7]), -1)  # fmt: skip
        return S1, F1, r, dn, jnp.clip(obs, -task.OBS_CLIP, task.OBS_CLIP).astype(BF16)

    def ker(S_, y_, a_, al_):
        return tail_obs(S_, y_, a_, al_, cx, cxn, aux)

    o_r, o_k = jax.jit(ref)(S, y, a, al), jax.jit(ker)(S, y, a, al)
    for nm, r_, k_ in zip(("S1", "Fe", "r", "dn", "obs"), o_r, o_k):
        d = float(jnp.abs(r_.astype(F32) - k_.astype(F32)).max())
        eq = float((r_ == k_).mean())
        print(f"  fwd {nm:3s}: max_abs={d:.3e} eq={eq:.5f}", flush=True)
        assert not bool(jnp.isnan(k_.astype(F32)).any())
        assert d < (2e-2 if nm == "obs" else 1e-4), f"tail_obs fwd {nm} diff={d}"

    ct = (nrm(ks[11], o_r[0].shape), nrm(ks[12], o_r[1].shape), nrm(ks[13], o_r[2].shape), nrm(ks[0], o_r[3].shape), nrm(ks[1], o_r[4].shape).astype(BF16))
    gr = jax.jit(lambda *z: jax.vjp(ref, *z)[1](ct))(S, y, a, al)
    gk = jax.jit(lambda *z: jax.vjp(ker, *z)[1](ct))(S, y, a, al)
    for nm, r_, k_ in zip(("S", "y", "a", "a_last"), gr, gk):
        r64, k64 = np.asarray(r_, np.float64), np.asarray(k_, np.float64)
        rel = float(np.linalg.norm(k64 - r64) / max(np.linalg.norm(r64), 1e-30))
        print(f"  bwd {nm:6s}: rel_err={rel:.3e}", flush=True)
        assert rel < 2e-3, f"tail_obs bwd {nm} rel={rel}"


def main():
    check_lnk_all_widths(256)
    cfg = T.Config(wm_eval=0, kin=5, lnk=1, physics="nabla", nabla_cap_points=2, num_envs=256)
    xs = T.XSoma(cfg)
    carry = xs.init(jax.random.PRNGKey(0))
    progs = xs.compile_programs(carry)
    for _ in range(32):
        carry, _ = progs["collect"](carry)
    check_wmin(xs, 256)
    check_tail_obs(xs, carry["env"], carry["wm_b"], 256)
    print("V4_SYS_CHECKS PASS", flush=True)


if __name__ == "__main__":
    main()

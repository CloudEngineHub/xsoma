"""The lean imagined step of XSoma (xm campaign, TRACK-XSOMA generation 3; `--fast 1 --kin 1`): the same policy update as
fast.imagine, with the part of a step between the world model's output and the next observation (state integration, forward
kinematics, terrain heights, reward, termination) written for few GPU kernels and few stored arrays.

What changes against fast.imagine (fp32 = the same math in another fp32 rounding order):
- state layout   exact  the carried state is one packed array S (batch, 18 + 2 J): p, R (row-major), v, w (world), q, qd, and
                        the carried view is one packed feature array F: pelvis height, tilt (6), body-frame velocities, sole
                        clearances, projected gravity. Observation and world-model input are slices of S, F and the step's
                        context (linear glue, nothing stored for the backward pass).
- tail           fp32   integration, kinematics, terrain, reward and termination are one function with a custom backward pass
                        that recomputes it from its inputs. The scan stores the inputs (five arrays) instead of every
                        intermediate product (MEASURED 12-09 on the fast learner: 44 stored arrays per step).
- kinematics     fp32   homogeneous 3 x 4 transforms in two segments (bodies up to three joints below the pelvis, bodies below
                        those). A body's transform in its segment root's frame is a constant matrix times the 27 products of
                        (1, cos, sin) of the chain's three joints, so all of them come from one matrix product, and each
                        segment is one product with its roots (two products instead of three per body). All collider, sole
                        and foot points and the foot frames come from one more constant matrix product.
- terrain        exact  one gather of the four corner heights from a packed table instead of four gathers.
- small algebra  fp32   3-vector and 3 x 3 products as component arithmetic on (batch,) arrays (no einsum, no broadcast).
tools/check_fast.py kin=1 compares features, loss and gradient with train.XSoma.imagine on the GPU.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from . import fast, nets, task

F32 = jnp.float32
J = task.J
sg = jax.lax.stop_gradient
SP, SR, SV, SW, SQ, SQD = 0, 3, 12, 15, 18, 18 + J  # offsets of p, R, v, w, q, qd in the packed state
FH, FT, FV, FW, FS = 0, 1, 7, 10, 13  # offsets in the packed features: height, tilt, v body, w body, soles (then gravity)
CC, CCOS, CSIN, CSW, CNQ, CNQD = 0, 3, 5, 7, 9, 9 + J  # offsets in a step's context: command, cos / sin phase, swing height, noise


def pack_state(S):
    p, R, v, w, q, qd = S
    return jnp.concatenate((p, R.reshape(R.shape[:-2] + (9,)), v, w, q, qd), -1)


def _cols(x, at, n):
    return [x[:, at + i] for i in range(n)]


def _yaw_cs(R):
    """cos and sin of the heading, as rot.yaw_mat."""
    n = jnp.sqrt(R[0][0] * R[0][0] + R[1][0] * R[1][0] + 1e-9)
    return R[0][0] / n, R[1][0] / n


def _rx(M, x):  # M x
    return [M[i][0] * x[0] + M[i][1] * x[1] + M[i][2] * x[2] for i in range(3)]


def _rtx(M, x):  # M^T x
    return [M[0][i] * x[0] + M[1][i] * x[1] + M[2][i] * x[2] for i in range(3)]


def _dot(a, b):
    """Matrix product with a constant matrix in full float32 (the default matmul precision of the training is bf16)."""
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), precision=jax.lax.Precision.HIGHEST)


def _so3_exp(v):
    """rot.so3_exp on components: I + a K + b K K with K K written out."""
    x, y, z = v
    th2 = x * x + y * y + z * z
    th = jnp.sqrt(th2 + 1e-12)
    small = th2 < 1e-8
    a = jnp.where(small, 1 - th2 / 6, jnp.sin(th) / th)
    b = jnp.where(small, 0.5 - th2 / 24, (1 - jnp.cos(th)) / (th2 + 1e-12))
    return [[1 + b * (-(y * y) - z * z), -a * z + b * (x * y), a * y + b * (x * z)],
            [a * z + b * (x * y), 1 + b * (-(x * x) - z * z), -a * x + b * (y * z)],
            [-a * y + b * (x * z), a * x + b * (y * z), 1 + b * (-(x * x) - y * y)]]  # fmt: skip


@jax.custom_vjp
def gclip_ob(carry, k):
    """Fast O(B) per-rollout cotangent norm clip in imagination (no O(B^2) rank matrix, preserves NaN propagation).
    Scale = 1-pass Winsorized RMS around the active-rollout power-0.5 mean norm."""
    return carry


def _gclip_ob_bwd(k, g):
    leaves = jax.tree.leaves(g)
    n = jnp.sqrt(sum(jnp.square(x.astype(jnp.float32)).reshape(x.shape[0], -1).sum(-1) for x in leaves) + 1e-30)
    act = (n > 1e-12).astype(F32)
    cnt = jnp.maximum(act.sum(), 1.0)
    p05 = jnp.square((jnp.sqrt(n) * act).sum() / cnt)
    nw = jnp.minimum(n, 4.0 * p05)
    ref = jnp.sqrt((nw * nw * act).sum() / cnt)
    ref = jnp.where(jnp.isfinite(ref) & (ref > 0.0), ref, 1.0)
    s = jnp.minimum(1.0, k * ref / n)
    s = jnp.where(jnp.all(jnp.isfinite(n)), s, 1.0)
    return jax.tree.map(lambda x: x * s.reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype), g), jnp.zeros_like(k)


gclip_ob.defvjp(lambda carry, k: (carry, k), _gclip_ob_bwd)


def critic_features(S, Fe, a_last, cmd, cos_ph, sin_ph):
    """107-D mirror-equivariant critic input: height, tilt/ori6, v_b, w_b, q-q0, 0.05*qd, a_last, cmd, cos/sin phase."""
    return jnp.concatenate((Fe[:, :FS], S[:, SQ:SQD] - task.DEFAULT_Q, 0.05 * S[:, SQD:], a_last, cmd, cos_ph, sin_ph), -1)


class Lean:
    """Constants of the lean step for one simulator (kinematic levels, the point matrix) and the step's functions."""

    def __init__(self, xs):
        sim, kin = xs.sim, xs.sim.kin
        self.term_tau, self.rcfg = xs.cfg.term_tau, dataclasses.asdict(sim.reward_cfg)
        self.close_feet_st = float(getattr(xs.cfg, "close_feet_st", 0.0))
        self.close_feet_bw = float(getattr(xs.cfg, "close_feet_bw", 0.02))
        self.close_feet_st_start = float(getattr(xs.cfg, "close_feet_st_start", -1.0))
        self.cur_init = float(xs.sim.curriculum_cfg.initial)
        self.cur_max = float(xs.sim.curriculum_cfg.max)
        self.strapdown = bool(getattr(xs.cfg, "wm_strapdown", 0))
        self.plane = sim.terrain is None
        if not self.plane:
            self.x0, self.hs = float(sim.x0), float(sim.hs)
        depth = {1: 0}
        for b in kin.order:
            assert kin.parent[b] in depth, "every needed body hangs from the pelvis"
            depth[b] = depth[kin.parent[b]] + 1
        # two segments: A = the bodies up to SEG joints below the pelvis (root: the pelvis), B = the bodies below those (root:
        # their ancestor at depth SEG). A body's transform in its root's frame is a product of at most three hinge matrices
        # (and constant ones), so it is a constant matrix times the 27 products of (1, cos, sin) of the chain's three joints.
        SEG = 3
        root, path = {}, {}
        for b in kin.order:
            pb = kin.parent[b]
            if depth[b] <= SEG:
                root[b], path[b] = 1, path.get(pb, []) + [b]
            elif depth[pb] == SEG:
                root[b], path[b] = pb, [b]
            else:
                root[b], path[b] = root[pb], path[pb] + [b]
        hinges = {b: tuple(int(kin.col[x]) for x in path[b] if kin.col[x] >= 0) for b in kin.order}
        assert max(len(h) for h in hinges.values()) <= 3, "at most three hinges per segment chain"
        every = sorted(set(hinges.values()))
        chains = [h for h in every if not any(o != h and o[: len(h)] == h for o in every)]
        bodies_a = [b for b in kin.order if depth[b] <= SEG]
        bodies_b = sorted((b for b in kin.order if depth[b] > SEG), key=lambda b: (bodies_a.index(root[b]), b))
        slot = {1: 0, **{b: i + 1 for i, b in enumerate(bodies_a + bodies_b)}}
        n_all, nch = len(slot), len(chains)
        self.n_all, self.nA, self.nch = n_all, len(bodies_a), nch
        self.rootB = [bodies_a.index(root[b]) for b in bodies_b]
        PA, A0, M = np.zeros((2 * J, nch * 9)), np.zeros(nch * 9), np.zeros((nch * 27, (n_all - 1) * 16))
        for ch, h in enumerate(chains):
            for pos in range(3):
                A0[ch * 9 + pos * 3] = 1.0
                if pos < len(h):
                    PA[h[pos], ch * 9 + pos * 3 + 1] = PA[J + h[pos], ch * 9 + pos * 3 + 2] = 1.0
        for b in bodies_a + bodies_b:
            ch = next(i for i, h in enumerate(chains) if h[: len(hinges[b])] == hinges[b])
            mono, hpos = {(0, 0, 0): np.eye(4)}, 0
            for x in path[b]:
                rot, pos = np.asarray(kin.rot[x], np.float64), np.asarray(kin.pos[x], np.float64)
                c_, s_, o_ = np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4))
                o_[:3, 3], o_[3, 3] = pos, 1.0
                if kin.col[x] < 0:
                    o_[:3, :3] = rot
                    mono = {m: mat @ o_ for m, mat in mono.items()}
                else:  # Rodrigues: c I + (1 - c) a a^T + s K = a a^T + c (I - a a^T) + s K
                    ax = np.asarray(kin.axis[x], np.float64)
                    aa = np.outer(ax, ax)
                    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
                    o_[:3, :3], c_[:3, :3], s_[:3, :3] = rot @ aa, rot @ (np.eye(3) - aa), rot @ K
                    mono = {m[:hpos] + (ch_,) + m[hpos + 1 :]: mat @ loc for m, mat in mono.items() for ch_, loc in ((0, o_), (1, c_), (2, s_))}
                    hpos += 1
            for m, mat in mono.items():
                M[ch * 27 + m[0] * 9 + m[1] * 3 + m[2], (slot[b] - 1) * 16 : slot[b] * 16] = mat.reshape(16)
        self.PA, self.A0, self.M = np.asarray(PA, np.float32), np.asarray(A0, np.float32), np.asarray(M, np.float32)
        # outputs of the point matrix: pelvis, the two foot contact points, collider points, sole points (these get a terrain
        # lookup), then the two ankle-roll links and the columns 0 and 1 of their rotations
        out, cols_w = kin.out, []

        def point(body, local=None):
            e = [(slot[body], 3, 1.0)]
            if local is not None:
                e += [(slot[body], j, float(local[j])) for j in range(3)]
            cols_w.append(e)

        point(1), point(out[0]), point(out[1])
        for k, f in enumerate(sim.coll_frame):
            point(out[int(f)], sim.coll_local[k])
        for k, f in enumerate(sim.sole_frame):
            point(out[int(f)], sim.sole_local[k])
        self.nc, self.ns = len(sim.coll_frame), len(sim.sole_frame)
        self.KP = 3 + self.nc + self.ns
        point(out[2]), point(out[3])
        for j in (0, 1):
            for f in (2, 3):
                cols_w.append([(slot[out[f]], j, 1.0)])
        W = np.zeros((n_all * 4, len(cols_w)))
        for k, e in enumerate(cols_w):
            for n, j, wgt in e:
                W[n * 4 + j, k] += wgt
        self.W = np.asarray(W, np.float32)
        self.coll_radius, self.sole_radius = np.asarray(sim.coll_radius, np.float32), np.asarray(sim.sole_radius, np.float32)
        self.nF = FS + self.ns + 3

        def tail_fwd(S, y, a, a_last, cx, aux):
            return self.tail_raw(S, y, a, a_last, cx, *aux), (S, y, a, a_last, cx, aux)

        def tail_bwd(res, ct):
            S, y, a, a_last, cx, aux = res
            _, vjp = jax.vjp(lambda *z: self.tail_raw(*z, cx, *aux), S, y, a, a_last)
            return (*vjp(ct), jnp.zeros_like(cx), jax.tree.map(jnp.zeros_like, aux))

        self.tail = jax.custom_vjp(lambda S, y, a, a_last, cx, aux: self.tail_raw(S, y, a, a_last, cx, *aux))
        self.tail.defvjp(tail_fwd, tail_bwd)

    # ------------------------------------------------------------------ pieces
    def table(self, heights):
        """The four corner heights of every terrain cell, (nx - 1, ny - 1, 4): h00, h10, h01, h11 of terrain.height."""
        if self.plane:
            return None
        h = heights
        return jnp.stack((h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]), -1)

    def height(self, tab, x, y):
        """terrain.height with one gather."""
        if tab is None:
            return jnp.zeros_like(x)
        nx, ny = tab.shape[0] + 1, tab.shape[1] + 1
        fx, fy = (x - self.x0) / self.hs, (y - self.x0) / self.hs
        i = jnp.clip(jnp.floor(fx), 0, nx - 2).astype(jnp.int32)
        j = jnp.clip(jnp.floor(fy), 0, ny - 2).astype(jnp.int32)
        u, v = jnp.clip(fx - i, 0.0, 1.0), jnp.clip(fy - j, 0.0, 1.0)
        g = tab[i, j]
        h00, h10, h01, h11 = g[..., 0], g[..., 1], g[..., 2], g[..., 3]
        return jnp.where(u >= v, h00 + u * (h10 - h00) + v * (h11 - h10), h00 + v * (h01 - h00) + u * (h11 - h01))

    def chain(self, p, R, q):
        """Forward kinematics and the point matrix: (batch, 3, K) world coordinates (axis 1) of the outputs listed above."""
        trig = jnp.concatenate((jnp.cos(q), jnp.sin(q)), -1)
        A = (_dot(trig, self.PA) + self.A0).reshape(-1, self.nch, 3, 3)  # (1, cos, sin) of every chain's three joints
        phi = (A[:, :, 0, :, None, None] * A[:, :, 1, None, :, None] * A[:, :, 2, None, None, :]).reshape(-1, self.nch * 27)
        Bm = _dot(phi, self.M).reshape(-1, self.n_all - 1, 4, 4)  # every body's transform in the frame of its segment root
        T0 = jnp.stack([x for i in range(3) for x in (R[i][0], R[i][1], R[i][2], p[i])], -1).reshape(-1, 3, 1, 4)
        TA = (T0[:, :, :, :, None] * Bm[:, None, : self.nA, :, :]).sum(-2)  # (batch, 3, n, 4): T_root B
        Tp = jnp.concatenate([TA[:, :, i : i + 1, :] for i in self.rootB], 2)
        TB = (Tp[:, :, :, :, None] * Bm[:, None, self.nA :, :, :]).sum(-2)
        Tall = jnp.concatenate((T0, TA, TB), 2).reshape(-1, self.n_all * 4)
        O = _dot(Tall, self.W)
        return O.reshape(-1, 3, self.W.shape[1])

    def view(self, p, R, v, w, q, tab):
        """The packed features F of a state (components as lists of (batch,) arrays, q (batch, J)) and what the reward and the
        termination read on top of it."""
        vb, wb = _rtx(R, v), _rtx(R, w)
        if self.strapdown:
            z0 = jnp.zeros_like(R[2][0])
            tilt = [R[2][0], R[2][1], z0, R[2][2], z0, z0]
        else:
            c, s = _yaw_cs(R)
            tilt = [c * R[0][0] + s * R[1][0], c * R[0][1] + s * R[1][1], -s * R[0][0] + c * R[1][0], -s * R[0][1] + c * R[1][1], R[2][0], R[2][1]]
        O = self.chain(p, R, q)
        KP, nc = self.KP, self.nc
        hh = self.height(tab, O[:, 0, :KP], O[:, 1, :KP])
        z = O[:, 2, :KP]
        height = z[:, 0] - hh[:, 0]
        foot_h = [z[:, 1] - hh[:, 1], z[:, 2] - hh[:, 2]]
        clearance = z[:, 3 : 3 + nc] - self.coll_radius - hh[:, 3 : 3 + nc]
        soles = z[:, 3 + nc :] - self.sole_radius - hh[:, 3 + nc :]
        Fe = jnp.concatenate((jnp.stack([height] + tilt + vb + wb, -1), soles, jnp.stack([-R[2][0], -R[2][1], -R[2][2]], -1)), -1)
        return Fe, (vb, wb, foot_h, clearance, O)

    def features(self, S, heights):
        """F and the clearances of unpacked states S = (p, R, v, w, q, qd), for the start of a rollout and for the check tool."""
        Sp = pack_state(S)
        R = [_cols(Sp, SR + 3 * i, 3) for i in range(3)]
        Fe, (_, _, foot_h, clearance, _) = self.view(_cols(Sp, SP, 3), R, _cols(Sp, SV, 3), _cols(Sp, SW, 3), Sp[:, SQ:SQD], self.table(heights))
        return Fe, jnp.stack(foot_h, -1), clearance

    def integrate(self, S, y, out_std, out_mean):
        """nets.wm_integrate on the packed state S and the world model's normalized output y: the parts of the next state
        (p, R, v, w as lists of (batch,) arrays, q and qd as arrays)."""
        d = y * out_std + out_mean
        p, v, w = _cols(S, SP, 3), _cols(S, SV, 3), _cols(S, SW, 3)
        R = [_cols(S, SR + 3 * i, 3) for i in range(3)]
        q, qd = S[:, SQ:SQD], S[:, SQD:]
        dp, dth, dv, dw = _cols(d, 0, 3), _cols(d, 3, 3), _cols(d, 6, 3), _cols(d, 9, 3)
        dq, dqd = d[:, 12 : 12 + J], d[:, 12 + J :]
        Rdv, Rdw = _rx(R, dv), _rx(R, dw)
        v1, w1, qd1 = [v[i] + Rdv[i] for i in range(3)], [w[i] + Rdw[i] for i in range(3)], qd + dqd
        al, be = task.DT * (1 - nets.DRIFT_W), task.DT * nets.DRIFT_W
        u = [al * v[i] + be * v1[i] for i in range(3)]
        if self.strapdown:
            ru = _rtx(R, u)
            t = [dp[i] + ru[i] for i in range(3)]
            rt = _rx(R, t)
            p1 = [p[i] + rt[i] for i in range(3)]
        else:
            cy, sy = _yaw_cs(R)
            t = [dp[0] + (cy * u[0] + sy * u[1]), dp[1] + (-sy * u[0] + cy * u[1]), dp[2] + u[2]]
            p1 = [p[0] + (cy * t[0] - sy * t[1]), p[1] + (sy * t[0] + cy * t[1]), p[2] + t[2]]
        gth = _rtx(R, [al * w[i] + be * w1[i] for i in range(3)])
        E = _so3_exp([dth[i] + gth[i] for i in range(3)])
        R1 = [[R[i][0] * E[0][j] + R[i][1] * E[1][j] + R[i][2] * E[2][j] for j in range(3)] for i in range(3)]
        return p1, R1, v1, w1, q + dq + (al * qd + be * qd1), qd1

    def integ_view(self, S, y, tab, out_std, out_mean):
        """The next packed state and its features (one world-model step without the task's reward), for the world-model fits."""
        p1, R1, v1, w1, q1, qd1 = self.integrate(S, y, out_std, out_mean)
        Fe, _ = self.view(p1, R1, v1, w1, q1, tab)
        return jnp.concatenate((jnp.stack(p1 + [R1[i][j] for i in range(3) for j in range(3)] + v1 + w1, -1), q1, qd1), -1), Fe

    def tail_raw(self, S, y, a, a_last, cx, tab, scale, out_std, out_mean):
        """From the state S, the world model's normalized output y, the actions and the step's context: the next state
        (nets.wm_integrate), its features, the reward (task.reward of task.reward_terms) and the termination (XSoma.termination)."""
        p1, R1, v1, w1, q1, qd1 = self.integrate(S, y, out_std, out_mean)
        # the view of the new state
        Fe, (vb, wb, foot_h, clearance, O) = self.view(p1, R1, v1, w1, q1, tab)
        # task.reward_terms and task.reward
        KP = self.KP
        cmd, sw = _cols(cx, CC, 3), _cols(cx, CSW, 2)
        yaw = jnp.arctan2(R1[1][0], R1[0][0])
        dx, dy = O[:, 0, KP] - O[:, 0, KP + 1], O[:, 1, KP] - O[:, 1, KP + 1]
        hc, hs = jnp.cos(yaw), jnp.sin(yaw)
        if self.close_feet_st != 0.0:
            c_y, s_y = _yaw_cs(R1)
            valid = R1[0][0] ** 2 + R1[1][0] ** 2 + 1e-9 >= 0.01
            hc = sg(hc) + jnp.where(valid, c_y - sg(c_y), 0.0)
            hs = sg(hs) + jnp.where(valid, s_y - sg(s_y), 0.0)
        signed_lat = hc * dy - hs * dx
        lateral = jnp.abs(signed_lat)
        close_term = (lateral < 0.15).astype(F32)
        if self.close_feet_st != 0.0:
            if self.close_feet_st_start >= 0.0:
                st_eff = self.close_feet_st_start + (self.close_feet_st - self.close_feet_st_start) * (scale - self.cur_init) / (self.cur_max - self.cur_init)
            else:
                st_eff = self.close_feet_st
            soft_c = jax.nn.sigmoid((0.15 - signed_lat) / self.close_feet_bw)
            close_term = close_term + st_eff * (soft_c - sg(soft_c))
        terms = {
            "tracking_lin_vel": jnp.exp(-(jnp.square(cmd[0] - vb[0]) + jnp.square(cmd[1] - vb[1])) / 0.25),
            "tracking_ang_vel": jnp.exp(-jnp.square(cmd[2] - wb[2]) / 0.25),
            "ang_vel_xy": jnp.square(wb[0]) + jnp.square(wb[1]),
            "orientation": jnp.square(R1[2][0]) + jnp.square(R1[2][1]),
            "feet_phase": jnp.exp(-(jnp.square(foot_h[0] - sw[0]) + jnp.square(foot_h[1] - sw[1])) / 0.008),
            "close_feet_xy": close_term,
            "feet_ori": jnp.sqrt(jnp.square(O[:, 2, KP + 2]) + jnp.square(O[:, 2, KP + 4])) + jnp.sqrt(jnp.square(O[:, 2, KP + 3]) + jnp.square(O[:, 2, KP + 5])),
        }
        wt = self.rcfg
        r = sum(task.DT * wt[k] * (scale if k in task.PENALTIES else 1.0) * terms[k] for k in terms) + task.DT * wt["alive"]
        r = r + ((task.DT * wt["action_rate"] * scale) * jnp.square(a_last - a) + (task.DT * wt["pose"] * scale) * (task.POSE_W * jnp.square(q1 - task.DEFAULT_Q))).sum(-1)
        # XSoma.termination
        cmin = clearance.min(-1)
        soft = jax.nn.sigmoid(-cmin / self.term_tau)
        dn = (cmin < 0).astype(F32) + soft - sg(soft)
        S1 = jnp.concatenate((jnp.stack(p1 + [R1[i][j] for i in range(3) for j in range(3)] + v1 + w1, -1), q1, qd1), -1)
        return S1, Fe, r, dn


def get(xs) -> Lean:
    if getattr(xs, "_lean", None) is None:
        xs._lean = Lean(xs)
    return xs._lean


def imagine(xs, pi, taps, wm, wm_b, start, keys, scale, heights, critic=None, critic_b=None):
    """fast.imagine with the lean step. Returns the loss and (the statistics, the bf16 inputs of every policy layer at every
    step[, critic rollout tuple]). `--imag_remat` has no meaning here: the tail already recomputes itself in the backward pass."""
    c, B, H, ln = xs.cfg, xs.cfg.pi_batch, xs.cfg.horizon, get(xs)
    assert H <= task.RESAMPLE, "at most one command resample per imagined rollout"
    use_critic = (critic is not None) and bool(getattr(c, "critic", 0))
    use_gclip = float(getattr(c, "pi_gclip", 0.0)) > 0.0
    gclip_k = jnp.float32(getattr(c, "pi_gclip", 0.0))
    out = fast.BF16 if c.mm_bf16 in ("imag", "all") else F32
    S0 = fast.unflatten(start["s_qpos"], start["s_qvel"])
    xi, delay, offset, t0 = start["xi"], start["delay"], start["offset"], start["t"]

    def draws(k):  # the draws of one step, in the reference's key order
        k_o, k_c = jax.random.split(k)
        k1, k2 = jax.random.split(k_o)
        cmd2, freq2 = task.sample_commands(k_c, B)
        return jax.random.uniform(k1, (B, J), minval=-0.01, maxval=0.01), jax.random.uniform(k2, (B, J), minval=-0.1, maxval=0.1), cmd2, freq2

    n_q, n_qd, cmd2s, freq2s = jax.vmap(draws)(keys)
    if c.sim2real:
        # Episode-constant IMU tilt bias (+-3.5 deg) & gyro bias (+-0.05 rad/s) + per-step gyro (+-0.2) & gravity (+-0.05) noise
        k_b1, k_b2, k_s1, k_s2 = jax.random.split(jax.random.fold_in(keys[0], 91), 4)
        b_g = jnp.concatenate((jax.random.uniform(k_b1, (B, 2), minval=-0.06, maxval=0.06), jnp.zeros((B, 1), F32)), -1)
        b_w = jax.random.uniform(k_b2, (B, 3), minval=-0.05, maxval=0.05)
        n_w = jax.random.uniform(k_s1, (H, B, 3), minval=-0.20, maxval=0.20) + b_w[None]
        n_g = jax.random.uniform(k_s2, (H, B, 3), minval=-0.05, maxval=0.05) + b_g[None]
    else:
        n_w = n_g = None
    kstar = (task.RESAMPLE - 1 - t0) % task.RESAMPLE
    kc, env = jnp.minimum(kstar, H - 1), jnp.arange(B)
    after = jnp.arange(H)[:, None] > kstar[None, :]
    cmds = jnp.where(after[..., None], cmd2s[kc, env][None], start["cmd"][None])
    freqs = jnp.where(after, freq2s[kc, env][None], start["freq"][None])
    ph = jax.vmap(task.gait_phase, in_axes=(0, 0, None, 0))(t0[None, :] + jnp.arange(1, H)[:, None], freqs[:-1], offset, cmds[:-1])
    phases = jnp.concatenate((start["phase"][None], ph), 0)
    if use_critic:
        after_H = H > kstar
        cmd_H = jnp.where(after_H[:, None], cmd2s[kc, env], start["cmd"])
        phase_H = task.gait_phase(t0 + H, freqs[-1], offset, cmds[-1])
        cph_H, sph_H = jnp.cos(phase_H), jnp.sin(phase_H)
    ctx = jnp.concatenate((cmds, jnp.cos(phases), jnp.sin(phases), task.swing_height(phases), n_q, n_qd), -1)  # (H, B, 9 + 2 J)
    in_mean, in_std = wm_b["in_norm"]["mean"], jnp.sqrt(wm_b["in_norm"]["var"] + 1e-2**2)  # nets.rn_apply
    in_inv = 1.0 / in_std
    nxi = xi.shape[-1]
    im_body, ii_body = in_mean[:-nxi], in_inv[:-nxi]
    xi_norm = (xi - in_mean[-nxi:]) * in_inv[-nxi:]
    import os

    aux = (ln.table(heights), scale, nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"])
    ns = ln.ns
    lk = bool(getattr(c, "lnk", 0))  # the normalized layers as one own kernel per direction (lnk.py)
    use_tail_k = c.kin in (4, 5) and not getattr(xs, "tail_stub", False)
    use_tail_obs = use_tail_k and (os.environ.get("XS_TAIL_OBS", "0") == "1") and (not c.sim2real) and (fast.BF16 == jnp.bfloat16)
    use_wmin = (os.environ.get("XS_FUSED_WM_IN", "0") == "1") and (fast.BF16 == jnp.bfloat16) and (not getattr(xs, "tail_stub", False))

    tail = ln.tail
    tail_fused_td = False
    if use_tail_k:  # the tail as one own CUDA kernel per direction (tailk.py, tailgen.py)
        from . import tailk

        tail = tailk.make_obs(xs) if use_tail_obs else tailk.make(xs)
        aux = (aux[0], tailk.pack_consts(*aux))
        tail_fused_td = True
    if use_wmin:
        from . import wmink

        delay_f = delay.astype(F32)
        def_q_j = jnp.asarray(task.DEFAULT_Q, F32)
        xi_norm_bf = xi_norm.astype(fast.BF16)

    use_prev2 = (c.delay_max_substeps > task.DECIMATION) or (c.w_action_jerk != 0.0)
    a_prev2_0 = start["a_prev2"] if (use_prev2 and "a_prev2" in start) else start["a_last"]
    pi_bf = [{**l, "w": sg(l["w"]).astype(fast.BF16)} for l in pi]
    wm_bf = [{**l, "w": sg(l["w"]).astype(fast.BF16)} for l in wm["net"]]

    def step(carry, x):
        if use_gclip:
            carry = gclip_ob(carry, gclip_k)
        if use_tail_obs:
            if use_prev2:
                S, Fe, a_last, a_prev2, obs_in = carry
            else:
                S, Fe, a_last, obs_in = carry
                a_prev2 = a_last
            cx, cxn, tp = x
        else:
            if use_prev2:
                S, Fe, a_last, a_prev2 = carry
            else:
                S, Fe, a_last = carry
                a_prev2 = a_last
            if c.sim2real:
                cx, tp, nw, ng = x
                w_obs = Fe[:, FW : FW + 3] + nw
                g_obs = Fe[:, FS + ns :] + ng
            else:
                cx, tp = x
                w_obs = Fe[:, FW : FW + 3]
                g_obs = Fe[:, FS + ns :]
            obs_raw = jnp.concatenate((a_last, 0.25 * w_obs, cx[:, CC + 2 : CC + 3], cx[:, CC : CC + 2], cx[:, CCOS : CCOS + 2],
                                       (S[:, SQ:SQD] - task.DEFAULT_Q) + cx[:, CNQ : CNQ + J], 0.05 * (S[:, SQD:] + cx[:, CNQD:]),
                                       g_obs, cx[:, CSIN : CSIN + 2]), -1)  # fmt: skip
            obs_in = jnp.clip(obs_raw, -task.OBS_CLIP, task.OBS_CLIP)
        a, ins = fast.mlp_apply(pi_bf, obs_in, "elu", 1e-6, out, defer=True, taps=tp, lnk=lk)
        if use_wmin:
            x_in = wmink.apply(Fe, S, a, a_last, a_prev2, delay_f, im_body, ii_body, def_q_j, xi_norm_bf, c.delay_max_substeps > 0, ns)
        else:
            if c.delay_max_substeps > 0:
                tgt = jnp.clip(task.delay_blend(delay, a, a_last, a_prev2), -task.ACTION_CLIP, task.ACTION_CLIP)
            else:
                tgt = jnp.clip(jnp.where(delay[:, None] == 0, a, a_last), -task.ACTION_CLIP, task.ACTION_CLIP)
            x_body = (jnp.concatenate((Fe[:, :FS], S[:, SQ:], Fe[:, FS : FS + ns], (task.DEFAULT_Q + task.ACTION_SCALE * tgt) - S[:, SQ:SQD]), -1) - im_body) * ii_body
            x_in = jnp.concatenate((x_body, xi_norm), -1)
        y, _ = fast.mlp_apply(wm_bf, x_in, "silu", 1e-5, out, lnk=lk, frozen=lk)
        if use_tail_obs:
            S1, F1, r, d, obs_next = tail(S, y, a, a_last, cx, cxn, aux)
        else:
            S1, F1, r, d = tail(S, y, a, a_last, cx, aux)
        if c.track_dense and not tail_fused_td:
            r = r + task.dense_tracking(F1[:, FV : FV + 3], F1[:, FW : FW + 3], cx[:, CC : CC + 3], c.track_dense,
                                        ln.rcfg["tracking_lin_vel"], ln.rcfg["tracking_ang_vel"], scale, xs.sim.curriculum_cfg)  # fmt: skip
        if c.w_action_jerk != 0.0:
            r = r + (task.DT * c.w_action_jerk * scale) * jnp.square(a - 2.0 * a_last + a_prev2).sum(-1)
        if use_tail_obs:
            next_c = (S1, F1, a, a_last, obs_next) if use_prev2 else (S1, F1, a, obs_next)
        else:
            next_c = (S1, F1, a, a_last) if use_prev2 else (S1, F1, a)
        if use_critic:
            xc = sg(critic_features(S, Fe, a_last, cx[:, CC : CC + 3], cx[:, CCOS : CCOS + 2], cx[:, CSIN : CSIN + 2]))
            return next_c, (r, d, ins, xc)
        return next_c, (r, d, ins)

    f0 = ln.features(S0, heights)[0]
    pS0 = pack_state(S0)
    if use_tail_obs:
        cx0 = ctx[0]
        obs0 = jnp.concatenate((start["a_last"], 0.25 * f0[:, FW : FW + 3], cx0[:, CC + 2 : CC + 3], cx0[:, CC : CC + 2], cx0[:, CCOS : CCOS + 2],
                                (pS0[:, SQ:SQD] - task.DEFAULT_Q) + cx0[:, CNQ : CNQ + J], 0.05 * (pS0[:, SQD:] + cx0[:, CNQD:]),
                                f0[:, FS + ns :], cx0[:, CSIN : CSIN + 2]), -1)  # fmt: skip
        obs0 = jnp.clip(obs0, -task.OBS_CLIP, task.OBS_CLIP).astype(fast.BF16)
        ctx_next = jnp.concatenate((ctx[1:], ctx[-1:]), 0)
        init = (pS0, f0, start["a_last"], a_prev2_0, obs0) if use_prev2 else (pS0, f0, start["a_last"], obs0)
        scan_in = (ctx, ctx_next, taps)
    else:
        init = (pS0, f0, start["a_last"], a_prev2_0) if use_prev2 else (pS0, f0, start["a_last"])
        scan_in = (ctx, taps, n_w, n_g) if c.sim2real else (ctx, taps)
    final_c, scan_out = jax.lax.scan(step, init, scan_in, unroll=c.imag_unroll)
    if use_critic:
        r, d, ins, X_seq = scan_out
    else:
        r, d, ins = scan_out
    alive = jnp.cumprod(1 - d, 0)
    alive_before = jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1]), 0)
    disc = xs.imag_gam(scale) ** jnp.arange(H, dtype=jnp.float32)[:, None]
    G = task.imag_return(r, d, alive_before, disc, c.pi_term_credit)
    if use_critic:
        S_H, F_H, a_H = final_c[0], final_c[1], final_c[2]
        X_H = critic_features(S_H, F_H, a_H, cmd_H, cph_H, sph_H)
        v_boot = nets.critic_value(sg(critic), sg(critic_b), X_H, c.critic_v_min, c.critic_v_max)
        alive_boot = sg(alive[-1]) if c.pi_term_credit == 0 else alive[-1]
        G = G + jnp.float32(c.critic_w) * (jnp.float32(c.gamma) ** H) * alive_boot * v_boot
        crit_data = (sg(jnp.concatenate((X_seq, X_H[None]), 0)), sg(r), sg(d))
        return -G.mean(), ({"G": G.mean(), "r": (alive_before * r).sum(0).mean() / H, "surv": alive[-1].mean()}, ins, crit_data)
    return -G.mean(), ({"G": G.mean(), "r": (alive_before * r).sum(0).mean() / H, "surv": alive[-1].mean()}, ins)


def wm_rollout(xs, wm, wm_b, S, targets, xis, heights, unroll=True, taps=None):
    """train.XSoma.wm_rollout with the lean state layout, kinematics and terrain lookup (the network call is the reference's).
    Returns the k predicted states as (B, k, ...) per state part."""
    ln, c, bf = get(xs), xs.cfg, xs.cfg.mm_bf16 == "all"
    tab, ns = ln.table(heights), ln.ns
    in_mean, in_std = wm_b["in_norm"]["mean"], jnp.sqrt(wm_b["in_norm"]["var"] + 1e-2**2)  # nets.rn_apply
    in_inv = 1.0 / in_std
    out_std, out_mean = nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"]
    import os
    kern = c.kin == 5  # the kernel tail (integration and view in one kernel per direction, its reward part unused) and the
    #                    fast layer forms (fast.mlp_apply, with the LayerNorm kernels under --lnk 1)
    use_wm_tail = kern and (os.environ.get("XS_TAIL_WM", "1") != "0")
    use_wmin_fit = kern and (os.environ.get("XS_FUSED_WM_IN", "0") == "1") and (fast.BF16 == jnp.bfloat16) and (not getattr(xs, "tail_stub", False))
    if use_wmin_fit:
        from . import wmink
    if kern:
        from . import tailk

        aux = (tab, tailk.pack_consts(tab, 1.0, out_std, out_mean))
        if use_wm_tail:
            tail_wm = tailk.make_wm(xs)
        else:
            tail = tailk.make(xs)
            za, zc = jnp.zeros((targets.shape[0], J), F32), jnp.zeros((targets.shape[0], tailk._K.NCX), F32)
        out, lk = (fast.BF16 if bf else F32), bool(getattr(c, "lnk", 0))
    wm_net = [{**l, "w": sg(l["w"]).astype(fast.BF16)} for l in wm["net"]] if (kern and taps is not None) else wm["net"]
    q_tgt_all = task.DEFAULT_Q + task.ACTION_SCALE * targets

    def step(carry, x):
        Sp, Fe = carry
        q_tgt, xi = x[0], x[1]
        ins = ()
        if kern:
            if use_wmin_fit:
                x_norm = wmink.apply_fit(Fe, Sp, q_tgt, xi, in_mean, in_inv, ns)
            else:
                x_in = jnp.concatenate((Fe[:, :FS], Sp[:, SQ:], Fe[:, FS : FS + ns], q_tgt - Sp[:, SQ:SQD], xi), -1)
                x_norm = (x_in - in_mean) * in_inv
            if taps is None:
                y, _ = fast.mlp_apply(wm_net, x_norm, "silu", 1e-5, out, lnk=lk)
            else:  # --wm_defer 1 (TRACK-XSOMA generation 11): constant weights and biases, taps on the pre-activations
                y, ins = fast.mlp_apply(wm_net, x_norm, "silu", 1e-5, out, defer=True, taps=x[2], lnk=lk)
            if use_wm_tail:
                S1, F1 = tail_wm(Sp, y, aux)
            else:
                S1, F1, _, _ = tail(Sp, y, za, za, zc, aux)
        else:
            x_in = jnp.concatenate((Fe[:, :FS], Sp[:, SQ:], Fe[:, FS : FS + ns], q_tgt - Sp[:, SQ:SQD], xi), -1)
            y = nets.mlp_apply(wm_net, (x_in - in_mean) * in_inv, jax.nn.silu, out_bf16=bf)
            S1, F1 = ln.integ_view(Sp, y, tab, out_std, out_mean)
        return (S1, F1), (S1, ins)

    if taps is not None and not kern:
        raise ValueError("--wm_defer 1 needs --kin 5")
    seq = (jnp.swapaxes(q_tgt_all, 0, 1), jnp.swapaxes(xis, 0, 1)) + (() if taps is None else (taps,))
    _, (Ss, ins) = jax.lax.scan(step, (pack_state(S), ln.features(S, heights)[0]), seq, unroll=unroll)
    Ss = jnp.swapaxes(Ss, 0, 1)
    parts = (Ss[..., SP:SR], Ss[..., SR:SV].reshape(Ss.shape[:-1] + (3, 3)), Ss[..., SV:SW], Ss[..., SW:SQ], Ss[..., SQ:SQD], Ss[..., SQD:])
    return parts if taps is None else (parts, ins)

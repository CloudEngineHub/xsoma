"""Generator of the ONE-KERNEL TAIL of the lean imagined step (xm campaign, TRACK-XSOMA generation 6, `--kin 4`).

lean.Lean.tail_raw (state integration, forward kinematics, terrain heights, reward partials, termination) as ONE CUDA kernel
for the forward pass and ONE for the backward pass, in place of about 55 XLA kernels per imagined step and direction pair.
Pure Python, no JAX and no numpy: the per-row math is written once on scalars, recorded on a tape of scalar operations, and
the CUDA C text of the forward lanes and of the reverse sweeps is derived from the tape (the method and the tape classes
follow TRACK-LEARNER's tools/gen_step_kernel.py of xmimic).

LANES: a GPU thread runs 45 to 90 scalar statements per microsecond, so a kernel is as slow as its longest thread program.
Every row gets one thread per lane, a lane is a warp of its thread block (32 rows per block). Lane 0 = the root (integration
of the pelvis state, root features, root reward terms), lane 1 = the joints (joint integration, pose and action-rate terms),
lanes 2.. = one per branch of the kinematic tree (its bodies, collider and sole points, terrain lookups). Shared work is
repeated in every lane that needs it.

    forward   in : S (B, 18 + 2 J), Y (B, 12 + 2 J) the world model's normalized output, A, AL (B, J) the action and the last
                   action, CX (B, 9 + 2 J) the step's context, TAB (nx - 1, ny - 1, 4) the terrain corner table,
                   C (2 NY + 3) = out_std, out_mean, penalty scale, nx - 1, ny - 1
              out: S1 (B, 18 + 2 J), FE (B, nF), R (B), DN (B), EX (B, nE) = the lanes' partial results that the reward and
                   the termination combine (kept for the backward pass)
    backward  in : S, Y, S1, EX, A, AL, CX, TAB, C and the cotangents GS1, GFE, GR, GDN        out: GS, GY, GA, GAL
The backward kernel has two phases. A: every lane sweeps back from ITS outputs to the new state S1 (the lanes' partial
cotangents meet in shared memory). B: the integration is swept back from the summed cotangent of S1 (lanes 0 and 1).

    python3 -I xsoma/tailgen.py --selftest     the generated statements as Python (float64) on a made-up robot, against the
                                               plain math and against finite differences (no GPU, a few seconds)
"""

from __future__ import annotations

import math
import os
import random
import sys
from collections import defaultdict

BIN = dict(add="+", sub="-", mul="*", div="/")
BLOCK = ("const", "lt", "floor", "sg", "cell", "tab", "atan2")  # operations that pass no gradient


class Tape:
    def __init__(self, diff):
        self.ops, self.inputs, self.diff = [], {}, diff

    def node(self, *op):
        self.ops.append(op)
        return V(self, len(self.ops) - 1)

    def inp(self, arr, k):
        if (arr, k) not in self.inputs:
            self.inputs[(arr, k)] = self.node("in", arr, k)
        return self.inputs[(arr, k)]

    def arr(self, name, n):
        return [self.inp(name, k) for k in range(n)]


class V:
    __slots__ = ("t", "i")

    def __init__(self, t, i):
        self.t, self.i = t, i

    def _c(self, o):
        return o if isinstance(o, V) else self.t.node("const", float(o))

    def __add__(self, o):
        return self if isinstance(o, float) and o == 0.0 else self.t.node("add", self.i, self._c(o).i)

    __radd__ = __add__

    def __sub__(self, o):
        return self if isinstance(o, float) and o == 0.0 else self.t.node("sub", self.i, self._c(o).i)

    def __rsub__(self, o):
        return -self if o == 0.0 else self.t.node("sub", self._c(o).i, self.i)

    def __mul__(self, o):
        if isinstance(o, float):
            if o == 0.0:
                return 0.0
            if o == 1.0:
                return self
        return self.t.node("mul", self.i, self._c(o).i)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self.t.node("div", self.i, self._c(o).i)

    def __rtruediv__(self, o):
        return self.t.node("div", self._c(o).i, self.i)

    def __neg__(self):
        return self.t.node("neg", self.i)


def _f1(name):
    return lambda self, x: self.t.node(name, self._i(x))


_F1 = [_f1(n) for n in ("sqrt", "sin", "cos", "exp", "floor", "sg", "sigm")]


class TapeOps:
    def __init__(self, t):
        self.t = t

    def _i(self, x):
        return x.i if isinstance(x, V) else self.t.node("const", float(x)).i

    sqrt, sin, cos, exp, floor, sg, sigm = _F1

    def atan2(self, y, x):
        return self.t.node("atan2", self._i(y), self._i(x))

    def lt(self, a, b):
        return self.t.node("lt", self._i(a), self._i(b))

    def sel(self, c, x, y):
        return self.t.node("sel", c.i, self._i(x), self._i(y))

    def cell(self, i, j, nym):
        return self.t.node("cell", self._i(i), self._i(j), self._i(nym))

    def tab(self, cell, c):
        return self.t.node("tab", cell.i, c)


class FloatOps:
    def __init__(self, tab):
        self.TAB = tab

    sqrt, sin, cos, exp, atan2 = (staticmethod(f) for f in (math.sqrt, math.sin, math.cos, math.exp, math.atan2))
    floor = staticmethod(lambda x: float(math.floor(x)))
    sg = staticmethod(lambda x: x)
    sigm = staticmethod(lambda x: 1.0 / (1.0 + math.exp(-x)))
    lt = staticmethod(lambda a, b: a < b)
    sel = staticmethod(lambda c, x, y: x if c else y)
    cell = staticmethod(lambda i, j, nym: (int(i) * int(nym) + int(j)) * 4)

    def tab(self, cell, c):
        return self.TAB[cell + c]


# ---------------------------------------------------------------- the math on scalars (lean.py: integrate, view, tail_raw)
def s3(a, b, c):
    return (a + b) + c


def mv(M, x):
    return [s3(M[i][0] * x[0], M[i][1] * x[1], M[i][2] * x[2]) for i in range(3)]


def mtv(M, x):
    return [s3(M[0][i] * x[0], M[1][i] * x[1], M[2][i] * x[2]) for i in range(3)]


def mm(A, B):
    return [[s3(A[i][0] * B[0][k], A[i][1] * B[1][k], A[i][2] * B[2][k]) for k in range(3)] for i in range(3)]


def sq(x):
    return x * x


def clip(o, x, lo, hi):
    m = o.sel(o.lt(x, lo), lo, x)
    return o.sel(o.lt(hi, m), hi, m)


def vmin(o, a, b):
    return o.sel(o.lt(b, a), b, a)


class Consts:
    """The robot and task constants of the tail as plain Python numbers (tailk.consts_of fills it from a simulator)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)
        J = self.J
        self.NS, self.NY, self.NCX, self.ns, self.nc = 18 + 2 * J, 12 + 2 * J, 9 + 2 * J, len(self.sole_frame), len(self.coll_frame)
        self.nF, self.NC = 13 + self.ns + 3, 2 * self.NY + 3
        # lanes: 0 = root, 1 = joints, then one per branch of the tree (at most two branchings deep)
        kids = defaultdict(list)
        for b in self.order:
            kids[self.parent[b]].append(b)
        key = {1: ()}
        for b in self.order:
            pk = key[self.parent[b]]
            key[b] = pk + (b,) if len(kids[self.parent[b]]) > 1 and len(pk) < self.maxsplit else pk
        used = sorted({key[self.out[f]] for f in list(self.coll_frame) + list(self.sole_frame) + [0, 1, 2, 3]} - {()})
        lane = {(): 0, **{k: 2 + i for i, k in enumerate(used)}}
        self.L = 2 + len(used)
        self.frame_lane = [lane[key[b]] for b in self.out]
        self.cm_lanes = sorted({self.frame_lane[f] for f in self.coll_frame})  # lanes that hold collider points
        assert self.cm_lanes, "the termination needs collider points"
        self.nE = 12 + len(self.cm_lanes)
        fl = self.frame_lane
        self.lane_out = {("S1", k): (0 if k < 18 else 1) for k in range(self.NS)}
        self.lane_out.update({("FE", k): 0 for k in list(range(13)) + [13 + self.ns + i for i in range(3)]})
        by_lane = defaultdict(list)
        for i, f in enumerate(self.sole_frame):
            by_lane[fl[f]].append(i)
        ss = max(1, getattr(self, "solesplit", 1))
        sb = max(0, getattr(self, "sole_bias", 0))
        for ln, idx in sorted(by_lane.items()):  # solesplit > 1: spread a branch's sole points; sole_bias shifts points off the collider-bearing leg lane
            n_idx = len(idx)
            if ss <= 1 or n_idx <= 1:
                self.lane_out.update({("FE", 13 + i): ln for i in idx})
                continue
            first_n = max(0, -(-n_idx // ss) - sb)
            rem = idx[first_n:]
            self.lane_out.update({("FE", 13 + i): ln for i in idx[:first_n]})
            if rem:
                n_extra = ss - 1 if first_n > 0 else ss
                per = -(-len(rem) // max(1, n_extra))
                for c in range(0, len(rem), per):
                    new_ln, self.L = self.L, self.L + 1
                    self.lane_out.update({("FE", 13 + i): new_ln for i in rem[c : c + per]})
        ex = [0, 1, 0, 0, fl[0], fl[1], fl[2], fl[2], fl[3], fl[3], fl[2], fl[3]] + self.cm_lanes
        self.lane_out.update({("EX", e): ln for e, ln in enumerate(ex)})
        # Compact lane map for world-model fit (S1 + FE only: zero colliders, zero arms, zero reward/termination)
        self.wm_lane_out = {("S1", k): (0 if k < 18 else 1) for k in range(self.NS)}
        self.wm_lane_out.update({("FE", k): 0 for k in list(range(13)) + [13 + self.ns + i for i in range(3)]})
        wm_L = 2
        wm_ss = max(2, ss)
        for _, idx in sorted(by_lane.items()):
            per = -(-len(idx) // wm_ss)
            for c in range(0, len(idx), per):
                self.wm_lane_out.update({("FE", 13 + i): wm_L for i in idx[c : c + per]})
                wm_L += 1
        self.L_wm = wm_L


def integrate(o, K, S, Y, C):
    """nets.wm_integrate on the packed state (lean.Lean.integrate): the packed next state."""
    J, NY = K.J, K.NY
    d = [Y[k] * C[k] + C[NY + k] for k in range(NY)]
    p, R, v, w, q, qd = S[0:3], [S[3 + 3 * i : 6 + 3 * i] for i in range(3)], S[12:15], S[15:18], S[18 : 18 + J], S[18 + J :]
    dp, dth, dv, dw, dq, dqd = d[0:3], d[3:6], d[6:9], d[9:12], d[12 : 12 + J], d[12 + J :]
    Rdv, Rdw = mv(R, dv), mv(R, dw)
    v1, w1 = [v[i] + Rdv[i] for i in range(3)], [w[i] + Rdw[i] for i in range(3)]
    qd1 = [qd[j] + dqd[j] for j in range(J)]
    al, be = K.DT * (1 - K.DRIFT_W), K.DT * K.DRIFT_W
    u = [al * v[i] + be * v1[i] for i in range(3)]
    if getattr(K, "strapdown", 0):
        ru = mtv(R, u)
        t = [dp[i] + ru[i] for i in range(3)]
        rt = mv(R, t)
        p1 = [p[i] + rt[i] for i in range(3)]
    else:
        n = o.sqrt(R[0][0] * R[0][0] + R[1][0] * R[1][0] + 1e-9)
        cy, sy = R[0][0] / n, R[1][0] / n
        t = [dp[0] + (cy * u[0] + sy * u[1]), dp[1] + ((-sy) * u[0] + cy * u[1]), dp[2] + u[2]]
        p1 = [p[0] + (cy * t[0] - sy * t[1]), p[1] + (sy * t[0] + cy * t[1]), p[2] + t[2]]
    gth = mtv(R, [al * w[i] + be * w1[i] for i in range(3)])
    x, y, z = (dth[i] + gth[i] for i in range(3))  # rot.so3_exp on components
    th2 = x * x + y * y + z * z
    th = o.sqrt(th2 + 1e-12)
    small = o.lt(th2, 1e-8)
    a = o.sel(small, 1.0 - th2 / 6.0, o.sin(th) / th)
    b = o.sel(small, 0.5 - th2 / 24.0, (1.0 - o.cos(th)) / (th2 + 1e-12))
    E = [[1.0 + b * (-(y * y) - z * z), (-a) * z + b * (x * y), a * y + b * (x * z)],
         [a * z + b * (x * y), 1.0 + b * (-(x * x) - z * z), (-a) * x + b * (y * z)],
         [(-a) * y + b * (x * z), a * x + b * (y * z), 1.0 + b * (-(x * x) - y * y)]]  # fmt: skip
    R1 = [[s3(R[i][0] * E[0][j], R[i][1] * E[1][j], R[i][2] * E[2][j]) for j in range(3)] for i in range(3)]
    q1 = [(q[j] + dq[j]) + (al * qd[j] + be * qd1[j]) for j in range(J)]
    return p1 + R1[0] + R1[1] + R1[2] + v1 + w1 + q1 + qd1


def stage2(o, K, S1, A, AL, CX, C):
    """The features of the new state and the lanes' partial results (lean.Lean.view and the terms of lean.Lean.tail_raw)."""
    J, NY, out = K.J, K.NY, K.out
    p, R, v, w, q = S1[0:3], [S1[3 + 3 * i : 6 + 3 * i] for i in range(3)], S1[12:15], S1[15:18], S1[18 : 18 + J]
    scale, nxm1, nym1 = C[2 * NY], C[2 * NY + 1], C[2 * NY + 2]
    vb, wb = mtv(R, v), mtv(R, w)
    n = o.sqrt(R[0][0] * R[0][0] + R[1][0] * R[1][0] + 1e-9)
    c, s = R[0][0] / n, R[1][0] / n
    if getattr(K, "strapdown", 0):
        z0 = o.sg(0.0)
        tilt = [R[2][0], R[2][1], z0, R[2][2], z0, z0]
    else:
        tilt = [c * R[0][0] + s * R[1][0], c * R[0][1] + s * R[1][1], (-s) * R[0][0] + c * R[1][0], (-s) * R[0][1] + c * R[1][1], R[2][0], R[2][1]]
    P, Rs = {1: p}, {1: R}
    for b in K.order:  # kin.Kinematics.forward, the hinge as a a^T + cos (I - a a^T) + sin K
        par = K.parent[b]
        off = mv(Rs[par], K.pos[b])
        P[b] = [P[par][i] + off[i] for i in range(3)]
        Rb = mm(Rs[par], K.rot[b])
        if K.col[b] >= 0:
            ax = K.axis[b]
            cq, sn = o.cos(q[K.col[b]]), o.sin(q[K.col[b]])
            Kx = [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]]
            H = [[(ax[i] * ax[k] + cq * ((1.0 if i == k else 0.0) - ax[i] * ax[k])) + sn * Kx[i][k] for k in range(3)] for i in range(3)]
            Rb = mm(Rb, H)
        Rs[b] = Rb

    def terrain(x, y):  # lean.Lean.height
        fx, fy = (x - K.x0) / K.hs, (y - K.x0) / K.hs
        i, j = clip(o, o.floor(fx), 0.0, nxm1 - 1.0), clip(o, o.floor(fy), 0.0, nym1 - 1.0)
        u, vv = clip(o, fx - i, 0.0, 1.0), clip(o, fy - j, 0.0, 1.0)
        ce = o.cell(i, j, nym1)
        h00, h10, h01, h11 = (o.tab(ce, k) for k in range(4))
        return o.sel(o.lt(u, vv), h00 + vv * (h01 - h00) + u * (h11 - h01), h00 + u * (h10 - h00) + vv * (h11 - h10))

    def over(f, local, rad):  # the height of a body point over the terrain, minus its radius
        b = out[f]
        off = mv(Rs[b], local)
        pt = [P[b][i] + off[i] for i in range(3)]
        return (pt[2] - rad) - terrain(pt[0], pt[1])

    height = p[2] - terrain(p[0], p[1])
    foot_h = [P[out[f]][2] - terrain(P[out[f]][0], P[out[f]][1]) for f in (0, 1)]
    clearance = [over(f, K.coll_local[k], K.coll_radius[k]) for k, f in enumerate(K.coll_frame)]
    soles = [over(f, K.sole_local[k], K.sole_radius[k]) for k, f in enumerate(K.sole_frame)]
    FE = [height] + tilt + vb + wb + soles + [-R[2][0], -R[2][1], -R[2][2]]
    cmd, DT, wt = CX[0:3], K.DT, K.rcfg
    e_lin = sq(cmd[0] - vb[0]) + sq(cmd[1] - vb[1])
    e_ang = sq(cmd[2] - wb[2])
    lin = o.exp(-e_lin / 0.25)
    ang = o.exp(-e_ang / 0.25)
    r_root = (((DT * wt["tracking_lin_vel"]) * lin + (DT * wt["tracking_ang_vel"]) * ang) + (DT * wt["ang_vel_xy"]) * scale * (sq(wb[0]) + sq(wb[1]))
              + (DT * wt["orientation"]) * scale * (sq(R[2][0]) + sq(R[2][1]))) + DT * wt["alive"]  # fmt: skip
    td_gain = float(getattr(K, "track_dense", 0.0))
    if td_gain != 0.0:
        cur_init = float(getattr(K, "cur_init", 0.5))
        cur_max = float(getattr(K, "cur_max", 1.0))
        g_td = td_gain * (cur_max - scale) / (cur_max - cur_init)
        r_root = r_root - (g_td * DT) * (wt["tracking_lin_vel"] * (o.sqrt(1.0 + e_lin / 0.25) - 1.0) + wt["tracking_ang_vel"] * (o.sqrt(1.0 + e_ang / 0.25) - 1.0))
    acc = 0.0
    for j in range(J):
        acc = acc + ((DT * wt["action_rate"]) * sq(AL[j] - A[j]) + (DT * wt["pose"] * K.pose_w[j]) * sq(q[j] - K.default_q[j]))
    yaw = o.atan2(R[1][0], R[0][0])
    fo = [o.sqrt(sq(Rs[out[f]][2][0]) + sq(Rs[out[f]][2][1])) for f in (2, 3)]
    hc, hs = o.cos(yaw), o.sin(yaw)
    if getattr(K, "close_feet_st", 0.0):
        hc = hc + o.sel(o.lt(n, 0.1), 0.0, c - o.sg(c))
        hs = hs + o.sel(o.lt(n, 0.1), 0.0, s - o.sg(s))
    EX = [r_root, acc * scale, hc, hs, foot_h[0], foot_h[1], P[out[2]][0], P[out[2]][1], P[out[3]][0], P[out[3]][1], fo[0], fo[1]]
    for ln in K.cm_lanes:
        cm = None
        for k, f in enumerate(K.coll_frame):
            if K.frame_lane[f] == ln:
                cm = clearance[k] if cm is None else vmin(o, cm, clearance[k])
        EX.append(cm)
    return FE, EX


def combine(o, K, EX, CX, C):
    """The reward and the termination from the lanes' partial results. Returns r, dn and the soft termination."""
    scale, sw, DT, wt = C[2 * K.NY], CX[7:9], K.DT, K.rcfg
    phase = o.exp(-(sq(EX[4] - sw[0]) + sq(EX[5] - sw[1])) / 0.008)
    lat = EX[2] * (EX[7] - EX[9]) - EX[3] * (EX[6] - EX[8])
    close = o.sel(o.lt(o.sel(o.lt(lat, 0.0), -lat, lat), 0.15), 1.0, 0.0)
    st_w = float(getattr(K, "close_feet_st", 0.0))
    if st_w != 0.0:
        st0 = float(getattr(K, "close_feet_st_start", -1.0))
        if st0 >= 0.0:
            cur_init = float(getattr(K, "cur_init", 0.5))
            cur_max = float(getattr(K, "cur_max", 1.0))
            st_eff = st0 + ((st_w - st0) / (cur_max - cur_init)) * (scale - cur_init)
        else:
            st_eff = st_w
        bw = float(getattr(K, "close_feet_bw", 0.02))
        soft_c = o.sigm((0.15 - lat) / bw)
        close = close + st_eff * (soft_c - o.sg(soft_c))
    r = (((EX[0] + EX[1]) + (DT * wt["feet_phase"]) * phase) + (DT * wt["close_feet_xy"]) * scale * close) + (DT * wt["feet_ori"]) * scale * (EX[10] + EX[11])
    cmin = EX[12]
    for e in EX[13:]:
        cmin = vmin(o, cmin, e)
    soft = o.sigm((-cmin) / K.term_tau)
    return r, o.sel(o.lt(cmin, 0.0), 1.0, 0.0) + (soft - o.sg(soft)), soft


# ---------------------------------------------------------------- tape -> statements
def lit(v, lang):
    if lang == "py":
        return "(" + repr(float(v)) + ")"
    s = "%.9g" % v
    if "." not in s and "e" not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s + "f"


# Generation 9 options of the CUDA text (c_text reads them from the environment, the Python form never uses them):
#   rcp  XS_TAIL_RCP=1 (default)  a division by a constant becomes a product with its reciprocal (forward and reverse). fp32 class:
#                       one rounding instead of the correctly rounded quotient. The terrain lookup has two per body point.
#   sc   XS_TAIL_SC=1 | 2 (default 2)  the reverse sweep of sin / cos reads the twin's primal value (cos / sin of the same angle is on the
#                       tape for every hinge) instead of a second call. XS_TAIL_SC=2: also one sincosf call in the forward part.
OPT = {"rcp": False, "sc": 0}


class Emit:
    def __init__(self, t, lang, pre, load):
        self.t, self.L, self.pre, self.load, self.used = t, lang, pre, load, set()
        self.twin = {(op[0], op[1]): i for i, op in enumerate(t.ops) if op[0] in ("sin", "cos")}

    def _twin(self, i):
        """The node with the other one of sin / cos of the same operand (None: there is none, or the option is off)."""
        op = self.t.ops[i]
        return self.twin.get(("cos" if op[0] == "sin" else "sin", op[1])) if (OPT["sc"] and self.L != "py") else None

    def n(self, i):
        return f"{self.pre}t{i}"

    def ref(self, i):  # a primal value that the reverse sweep reads
        self.used.add(i)
        return self.n(i)

    def primal(self, i):
        op, py, r = self.t.ops[i], self.L == "py", self.n
        k = op[0]
        if k == "in":
            return self.load(op[1], op[2])
        if k == "const":
            return lit(op[1], self.L)
        if k in BIN:
            if k == "div" and OPT["rcp"] and not py and self.t.ops[op[2]][0] == "const":
                return f"({r(op[1])} * {lit(1.0 / self.t.ops[op[2]][1], self.L)})"
            return f"({r(op[1])} {BIN[k]} {r(op[2])})"
        if k == "neg":
            return f"(-{r(op[1])})"
        if k in ("sqrt", "sin", "cos", "exp", "floor"):
            return (f"math.{k}" if py else f"{k}f") + f"({r(op[1])})"
        if k == "atan2":
            return ("math.atan2" if py else "atan2f") + f"({r(op[1])}, {r(op[2])})"
        if k == "sigm":
            return f"(1.0 / (1.0 + math.exp(-{r(op[1])})))" if py else f"(1.0f / (1.0f + expf(-{r(op[1])})))"
        if k == "sg":
            return r(op[1])
        if k == "lt":
            return f"({r(op[1])} < {r(op[2])})"
        if k == "sel":
            return f"({r(op[2])} if {r(op[1])} else {r(op[3])})" if py else f"({r(op[1])} ? {r(op[2])} : {r(op[3])})"
        if k == "cell":
            return f"((int({r(op[1])}) * int({r(op[3])}) + int({r(op[2])})) * 4)" if py else f"(((int){r(op[1])} * (int){r(op[3])} + (int){r(op[2])}) * 4)"
        if k == "tab":
            return self.load("TAB", f"{r(op[1])} + {op[2]}")
        raise ValueError(k)

    def deps(self, i):
        op = self.t.ops[i]
        return [] if op[0] in ("in", "const") else [op[1]] if op[0] == "tab" else list(op[1:])

    def stmt(self, name, expr, kind="float"):
        return f"{name} = {expr}" if self.L == "py" else f"const {kind} {name} = {expr};"

    def forward(self, need):
        """Statements of the primal values in ``need`` and of what they depend on."""
        n = len(self.t.ops)
        keep = [False] * n
        for i in need:
            keep[i] = True
        for i in range(n - 1, -1, -1):
            if keep[i]:
                for j in self.deps(i):
                    keep[j] = True
        kinds = dict(lt="bool", cell="int")
        st = []
        for i in range(n):
            if not keep[i]:
                continue
            op = self.t.ops[i]
            j = self._twin(i) if (OPT["sc"] >= 2 and op[0] in ("sin", "cos")) else None
            if j is not None and keep[j]:  # sin and cos of one angle: one sincosf call at the first of the two
                if i < j:
                    sn, cs = (i, j) if op[0] == "sin" else (j, i)
                    st.append(f"float {self.n(sn)}, {self.n(cs)}; sincosf({self.n(op[1])}, &{self.n(sn)}, &{self.n(cs)});")
                continue
            st.append(self.stmt(self.n(i), self.primal(i), kinds.get(op[0], "float")))
        return st

    def reverse(self, seeded):
        """Reverse sweep from [(node index, cotangent expression)]. Returns (statements, {(input array, index): name})."""
        t, py = self.t, self.L == "py"
        n = len(t.ops)
        active = [False] * n
        for i, op in enumerate(t.ops):
            k = op[0]
            active[i] = (op[1] in t.diff) if k == "in" else False if k in BLOCK else any(active[j] for j in (op[2:] if k == "sel" else op[1:]))
        contrib = defaultdict(list)
        for i, e in seeded:
            if active[i]:
                contrib[i].append(e)
        st, grads = [], {}
        zero, half, one = ("0.0", "0.5", "1.0") if py else ("0.0f", "0.5f", "1.0f")
        for i in range(n - 1, -1, -1):
            if not active[i] or not contrib[i]:
                continue
            b = f"{self.pre}b{i}"
            st.append(self.stmt(b, "(" + " + ".join(contrib[i]) + ")"))
            op = t.ops[i]
            k = op[0]

            def push(j, e):  # e: a function, so a primal value is only marked as read when the operand has a gradient
                if active[j]:
                    contrib[j].append(e())

            if k == "in":
                grads[(op[1], op[2])] = b
            elif k == "add":
                push(op[1], lambda: b), push(op[2], lambda: b)
            elif k == "sub":
                push(op[1], lambda: b), push(op[2], lambda: f"(-{b})")
            elif k == "mul":
                push(op[1], lambda: f"{b} * {self.ref(op[2])}"), push(op[2], lambda: f"{b} * {self.ref(op[1])}")
            elif k == "div" and OPT["rcp"] and not py and t.ops[op[2]][0] == "const":
                push(op[1], lambda: f"{b} * {lit(1.0 / t.ops[op[2]][1], self.L)}")
            elif k == "div":
                st.append(self.stmt(f"{self.pre}e{i}", f"({b} / {self.ref(op[2])})"))
                push(op[1], lambda: f"{self.pre}e{i}"), push(op[2], lambda: f"(-{self.pre}e{i} * {self.ref(i)})")
            elif k == "neg":
                push(op[1], lambda: f"(-{b})")
            elif k == "sqrt":
                push(op[1], lambda: f"({half} * {b} / {self.ref(i)})")
            elif k == "sin":
                tw = self._twin(i)
                push(op[1], lambda: f"{b} * " + (self.ref(tw) if tw is not None else ("math.cos" if py else "cosf") + f"({self.ref(op[1])})"))
            elif k == "cos":
                tw = self._twin(i)
                push(op[1], lambda: f"(-{b}) * " + (self.ref(tw) if tw is not None else ("math.sin" if py else "sinf") + f"({self.ref(op[1])})"))
            elif k == "exp":
                push(op[1], lambda: f"{b} * {self.ref(i)}")
            elif k == "sigm":
                push(op[1], lambda: f"{b} * {self.ref(i)} * ({one} - {self.ref(i)})")
            elif k == "sel":
                c = self.ref(op[1])
                push(op[2], lambda: f"({b} if {c} else {zero})" if py else f"({c} ? {b} : {zero})")
                push(op[3], lambda: f"({zero} if {c} else {b})" if py else f"({c} ? {zero} : {b})")
            else:
                raise ValueError(k)
        return st, grads


def programs(K, lang):
    """The statement lists of both kernels: forward lanes, the forward combine, backward phase A lanes, backward phase B
    lanes (0 and 1), and the number of shared slots of the backward kernel."""
    py = lang == "py"
    load = (lambda a, k: f"{a}[{k}]") if py else (lambda a, k: f"p{a}[{k}]")
    store = (lambda a, k, v: f"o_{a}[{k}] = {v}") if py else (lambda a, k, v: f"q{a}[{k}] = {v};")
    shr = (lambda i: f"sh[{i}]") if py else (lambda i: f"sh[{i} * 32 + slot]")
    shw = (lambda i, v: f"sh[{i}] = {v}") if py else (lambda i, v: f"sh[{i} * 32 + slot] = {v};")
    zero = "0.0" if py else "0.0f"
    J, NS, NY, L = K.J, K.NS, K.NY, K.L
    # forward: one tape from the old state to every output
    tf = Tape(())
    S1n = integrate(TapeOps(tf), K, tf.arr("S", NS), tf.arr("Y", NY), tf.arr("C", K.NC))
    FEn, EXn = stage2(TapeOps(tf), K, S1n, tf.arr("A", J), tf.arr("AL", J), tf.arr("CX", K.NCX), tf.arr("C", K.NC))
    outs = {"S1": S1n, "FE": FEn, "EX": EXn}
    assert len(FEn) == K.nF and len(EXn) == K.nE and all(isinstance(v, V) for vs in outs.values() for v in vs)
    fwd = []
    for ln in range(L):
        mine = sorted(key for key, lane in K.lane_out.items() if lane == ln)
        e = Emit(tf, lang, "", load)
        st = e.forward({outs[a][k].i for a, k in mine})
        for a, k in mine:
            v = e.n(outs[a][k].i)
            st += [shw(k, v), store("EX", k, v)] if a == "EX" else [store(a, k, v)]
        fwd.append(st)
    tc = Tape(("EX",))
    rn, dnn, _ = combine(TapeOps(tc), K, tc.arr("EX", K.nE), tc.arr("CX", K.NCX), tc.arr("C", K.NC))
    e = Emit(tc, lang, "c", lambda a, k: shr(k) if a == "EX" else load(a, k))
    comb = e.forward({rn.i, dnn.i}) + [store("R", 0, e.n(rn.i)), store("DN", 0, e.n(dnn.i))]
    # backward phase A: the combine and every lane's part of stage 2, swept back to S1 (and to A, AL)
    t2 = Tape(("S1", "A", "AL"))
    FE2, EX2 = stage2(TapeOps(t2), K, t2.arr("S1", NS), t2.arr("A", J), t2.arr("AL", J), t2.arr("CX", K.NCX), t2.arr("C", K.NC))
    o2 = {"FE": FE2, "EX": EX2}
    slots, bwd_a, direct = {}, [], set()
    for ln in range(L):
        ec = Emit(tc, lang, "c", load)
        revc, gc = ec.reverse([(rn.i, load("GR", 0)), (dnn.i, load("GDN", 0))])
        e2 = Emit(t2, lang, "", load)
        seeded = []
        for (a, k), lane in sorted(K.lane_out.items()):
            if lane == ln and a == "FE":
                seeded.append((o2[a][k].i, load("GFE", k)))
            elif lane == ln and a == "EX" and ("EX", k) in gc:
                seeded.append((o2[a][k].i, gc[("EX", k)]))
        rev2, g2 = e2.reverse(seeded)
        st = ec.forward(ec.used) + revc + e2.forward(e2.used) + rev2
        for (a, k), b in sorted(g2.items()):
            if a == "S1":
                slots[(ln, k)] = len(slots)
                st.append(shw(slots[(ln, k)], b))
            else:
                assert (a, k) not in direct, "an action gradient from two lanes"
                direct.add((a, k))
                st.append(store("G" + a, k, b))
        if ln == 1:  # outputs that no lane reaches must still be written
            st += [store("G" + a, k, zero) for a in ("A", "AL") for k in range(J) if (a, k) not in direct]
        bwd_a.append(st)
    # backward phase B: the integration, swept back from the summed cotangent of S1
    t1 = Tape(("S", "Y"))
    S1b = integrate(TapeOps(t1), K, t1.arr("S", NS), t1.arr("Y", NY), t1.arr("C", K.NC))
    bwd_b, done = [], set()
    for ks in (range(18), range(18, NS)):
        e1 = Emit(t1, lang, "", load)
        rev, g = e1.reverse([(S1b[k].i, "(" + " + ".join([load("GS1", k)] + [shr(slots[(ln, k)]) for ln in range(L) if (ln, k) in slots]) + ")") for k in ks])
        assert not (set(g) & done), "an input gradient from two lanes"
        done |= set(g)
        bwd_b.append(e1.forward(e1.used) + rev + [store("G" + a, k, b) for (a, k), b in sorted(g.items())])
    bwd_b[1] += [store("G" + a, k, zero) for a, n in (("S", NS), ("Y", NY)) for k in range(n) if (a, k) not in done]
    return dict(fwd=fwd, comb=comb, bwd_a=bwd_a, bwd_b=bwd_b, nslot=len(slots))


def programs_wm(K, lang):
    """Lightweight tail programs for world-model fit (S1 + FE only: zero colliders, zero arms, zero reward/termination)."""
    py = lang == "py"
    load = (lambda a, k: f"{a}[{k}]") if py else (lambda a, k: f"p{a}[{k}]")
    store = (lambda a, k, v: f"o_{a}[{k}] = {v}") if py else (lambda a, k, v: f"q{a}[{k}] = {v};")
    shr = (lambda i: f"sh[{i}]") if py else (lambda i: f"sh[{i} * 32 + slot]")
    shw = (lambda i, v: f"sh[{i}] = {v}") if py else (lambda i, v: f"sh[{i} * 32 + slot] = {v};")
    zero = "0.0" if py else "0.0f"
    J, NS, NY, L = K.J, K.NS, K.NY, K.L_wm
    tf = Tape(())
    S1n = integrate(TapeOps(tf), K, tf.arr("S", NS), tf.arr("Y", NY), tf.arr("C", K.NC))
    FEn, _ = stage2(TapeOps(tf), K, S1n, [0.0] * J, [0.0] * J, [0.0] * K.NCX, tf.arr("C", K.NC))
    outs = {"S1": S1n, "FE": FEn}
    fwd = []
    for ln in range(L):
        mine = sorted(key for key, lane in K.wm_lane_out.items() if lane == ln)
        e = Emit(tf, lang, "", load)
        st = e.forward({outs[a][k].i for a, k in mine})
        for a, k in mine:
            st.append(store(a, k, e.n(outs[a][k].i)))
        fwd.append(st)
    t2 = Tape(("S1",))
    FE2, _ = stage2(TapeOps(t2), K, t2.arr("S1", NS), [0.0] * J, [0.0] * J, [0.0] * K.NCX, t2.arr("C", K.NC))
    slots, bwd_a = {}, []
    for ln in range(L):
        e2 = Emit(t2, lang, "", load)
        seeded = [(FE2[k].i, load("GFE", k)) for (a, k), lane in sorted(K.wm_lane_out.items()) if lane == ln and a == "FE"]
        rev2, g2 = e2.reverse(seeded)
        st = e2.forward(e2.used) + rev2
        for (a, k), b in sorted(g2.items()):
            assert a == "S1"
            slots[(ln, k)] = len(slots)
            st.append(shw(slots[(ln, k)], b))
        bwd_a.append(st)
    t1 = Tape(("S", "Y"))
    S1b = integrate(TapeOps(t1), K, t1.arr("S", NS), t1.arr("Y", NY), t1.arr("C", K.NC))
    bwd_b, done = [], set()
    for ks in (range(18), range(18, NS)):
        e1 = Emit(t1, lang, "", load)
        rev, g = e1.reverse([(S1b[k].i, "(" + " + ".join([load("GS1", k)] + [shr(slots[(ln, k)]) for ln in range(L) if (ln, k) in slots]) + ")") for k in ks])
        assert not (set(g) & done), "an input gradient from two lanes"
        done |= set(g)
        bwd_b.append(e1.forward(e1.used) + rev + [store("G" + a, k, b) for (a, k), b in sorted(g.items())])
    bwd_b[1] += [store("G" + a, k, zero) for a, n in (("S", NS), ("Y", NY)) for k in range(n) if (a, k) not in done]
    return dict(fwd=fwd, bwd_a=bwd_a, bwd_b=bwd_b, nslot=len(slots))


FWD_IN, FWD_OUT = ("S", "Y", "A", "AL", "CX", "TAB", "C"), ("S1", "FE", "R", "DN", "EX")
BWD_IN, BWD_OUT = ("S", "Y", "S1", "EX", "A", "AL", "CX", "TAB", "C", "GS1", "GFE", "GR", "GDN"), ("GS", "GY", "GA", "GAL")
WM_FWD_IN, WM_FWD_OUT = ("S", "Y", "TAB", "C"), ("S1", "FE")
WM_BWD_IN, WM_BWD_OUT = ("S", "Y", "S1", "TAB", "C", "GS1", "GFE"), ("GS", "GY")


def c_text(K):
    """(CUDA C text of xs_tail_fwd, xs_tail_bwd, xs_tail_wm_fwd, xs_tail_wm_bwd, optional xs_tail_obs_fwd/bwd, facts for the caller)."""
    OPT["rcp"], OPT["sc"] = os.environ.get("XS_TAIL_RCP", "1") == "1", int(os.environ.get("XS_TAIL_SC", "2") or 2)  # generation 9: both on (XS_TAIL_RCP=0 XS_TAIL_SC=0 give the old text)
    emit_obs = os.environ.get("XS_TAIL_OBS", "0") == "1"
    P = programs(K, "c")
    PW = programs_wm(K, "c")
    obs_w = 13 + 3 * K.J
    width = dict(S=K.NS, Y=K.NY, A=K.J, AL=K.J, CX=K.NCX, CXN=K.NCX, S1=K.NS, FE=K.nF, R=1, DN=1, EX=K.nE, GS1=K.NS, GFE=K.nF, GR=1, GDN=1, GS=K.NS, GY=K.NY, GA=K.J, GAL=K.J, OBS=obs_w, GOBS=obs_w)
    assert max(P["nslot"], PW["nslot"], K.nE) * 128 <= 46000, "the shared memory of a thread block"

    def head(name, ins, outs, nsh, nlanes=K.L, bf16_args=()):
        sig = ", ".join(
            [f"const {'unsigned short' if a in bf16_args else 'float'}* __restrict__ {a}" for a in ins]
            + [f"{'unsigned short' if a in bf16_args else 'float'}* __restrict__ {a}" for a in outs]
            + ["int B"]
        )
        L = [f'extern "C" __global__ void {name}({sig}) {{']
        if nsh > 0:
            L.append(f"  __shared__ float sh[{nsh} * 32];")
        L += ["  const int lane = threadIdx.x >> 5, slot = threadIdx.x & 31;", "  const int row = blockIdx.x * 32 + slot;", "  const bool ok = row < B;"]
        if os.environ.get("XS_TAIL_ONE", "0") == "1" and name in ("xs_tail_fwd", "xs_tail_bwd", "xs_tail_obs_fwd", "xs_tail_obs_bwd"):
            L[2:4] = [f"  const int lane = blockIdx.x % {nlanes}, slot = threadIdx.x & 31;", f"  const int row = (blockIdx.x / {nlanes}) * 32 + slot;"]
        L += [
            f"  const {'unsigned short' if a in bf16_args else 'float'}* p{a} = {a};"
            if a in ("TAB", "C")
            else f"  const {'unsigned short' if a in bf16_args else 'float'}* p{a} = {a} + (size_t)row * {width[a]};"
            for a in ins
        ]
        return L + [f"  {'unsigned short' if a in bf16_args else 'float'}* q{a} = {a} + (size_t)row * {width[a]};" for a in outs]

    def lanes(progs):
        L = ["  if (ok) switch (lane) {"]
        for i, st in enumerate(progs):
            L += [f"  case {i}: {{"] + ["    " + s for s in st] + ["  } break;"]
        return L + ["  }"]

    T = [f"// GENERATED by xsoma/tailgen.py (do not edit): the tail of the lean imagined step, {K.L} lanes (wm: {K.L_wm} lanes), J = {K.J}."]
    T += head("xs_tail_fwd", FWD_IN, FWD_OUT, K.nE) + lanes(P["fwd"]) + ["  __syncthreads();", "  if (ok && lane == 0) {"] + ["    " + s for s in P["comb"]] + ["  }", "}"]
    T += head("xs_tail_bwd", BWD_IN, BWD_OUT, P["nslot"]) + lanes(P["bwd_a"]) + ["  __syncthreads();"] + lanes(P["bwd_b"]) + ["}"]
    T += head("xs_tail_wm_fwd", WM_FWD_IN, WM_FWD_OUT, 0, K.L_wm) + lanes(PW["fwd"]) + ["}"]
    T += head("xs_tail_wm_bwd", WM_BWD_IN, WM_BWD_OUT, max(1, PW["nslot"]), K.L_wm) + lanes(PW["bwd_a"]) + ["  __syncthreads();"] + lanes(PW["bwd_b"]) + ["}"]
    if emit_obs:
        import re as _re

        obs_clip = float(getattr(K, "obs_clip", 100.0))
        cl_lit = lit(obs_clip, "c")
        defq_vals = ", ".join(lit(v, "c") for v in K.default_q)
        T += [
            f"__device__ __constant__ float XTK_DEFQ[{K.J}] = {{{defq_vals}}};",
            "__device__ __forceinline__ float xtk_ld_bf16(const unsigned short* p, int i) { return __uint_as_float(((unsigned int)p[i]) << 16); }",
            f"__device__ __forceinline__ void xtk_st_bf16(unsigned short* p, int i, float f) {{ const float c = fminf(fmaxf(f, -{cl_lit}), {cl_lit});",
            "#if __CUDA_ARCH__ >= 800",
            '  unsigned short r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(c)); p[i] = r;',
            "#else",
            "  unsigned int x = __float_as_uint(c); if ((x & 0x7fffffffu) > 0x7f800000u) { p[i] = (unsigned short)((x >> 31) ? 0xffc0u : 0x7fc0u); return; }",
            "  x += 0x7fffu + ((x >> 16) & 1u); p[i] = (unsigned short)(x >> 16);",
            "#endif",
            "}",
        ]
        # Fused forward: append obs[0..obs_w-1] writes inside lanes 0 and 1 right after their S1/FE stores (no extra barrier/sync).
        fwd_obs = [list(s) for s in P["fwd"]]
        J, ns = K.J, K.ns
        fwd_obs[0] += [
            f"xtk_st_bf16(qOBS, {J + 0}, 0.25f * qFE[10]);",
            f"xtk_st_bf16(qOBS, {J + 1}, 0.25f * qFE[11]);",
            f"xtk_st_bf16(qOBS, {J + 2}, 0.25f * qFE[12]);",
            f"xtk_st_bf16(qOBS, {J + 3}, pCXN[2]);",
            f"xtk_st_bf16(qOBS, {J + 4}, pCXN[0]);",
            f"xtk_st_bf16(qOBS, {J + 5}, pCXN[1]);",
            f"xtk_st_bf16(qOBS, {J + 6}, pCXN[3]);",
            f"xtk_st_bf16(qOBS, {J + 7}, pCXN[4]);",
            f"xtk_st_bf16(qOBS, {J + 8 + 2 * J + 0}, qFE[{13 + ns}]);",
            f"xtk_st_bf16(qOBS, {J + 8 + 2 * J + 1}, qFE[{13 + ns + 1}]);",
            f"xtk_st_bf16(qOBS, {J + 8 + 2 * J + 2}, qFE[{13 + ns + 2}]);",
            f"xtk_st_bf16(qOBS, {J + 8 + 2 * J + 3}, pCXN[5]);",
            f"xtk_st_bf16(qOBS, {J + 8 + 2 * J + 4}, pCXN[6]);",
        ]
        fwd_obs[1] += [
            f"for (int j_ = 0; j_ < {J}; ++j_) {{",
            "  xtk_st_bf16(qOBS, j_, pA[j_]);",
            f"  xtk_st_bf16(qOBS, {J + 8} + j_, (qS1[18 + j_] - XTK_DEFQ[j_]) + pCXN[9 + j_]);",
            f"  xtk_st_bf16(qOBS, {J + 8 + J} + j_, 0.05f * (qS1[{18 + J} + j_] + pCXN[{9 + J} + j_]));",
            "}",
        ]
        T += head("xs_tail_obs_fwd", ("S", "Y", "A", "AL", "CX", "CXN", "TAB", "C"), ("S1", "FE", "R", "DN", "EX", "OBS"), K.nE, bf16_args=("OBS",))
        T += lanes(fwd_obs) + ["  __syncthreads();", "  if (ok && lane == 0) {"] + ["    " + s for s in P["comb"]] + ["  }", "}"]
        # Fused backward: fold GOBS into GFE (lane 0 phase A), GA (lane 1 phase A), and GS1[18:] (lane 1 phase B) with ZERO live register bloat.
        T += [
            f"__device__ __forceinline__ float xtk_ogs1_q(const float* pGS1, const float* pS1, const float* pCXN, const unsigned short* pGOBS, int j) {{",
            f"  const float v = (pS1[{18} + j] - XTK_DEFQ[j]) + pCXN[{9} + j];",
            f"  return pGS1[{18} + j] + ((v > -{cl_lit} && v < {cl_lit}) ? xtk_ld_bf16(pGOBS, {J + 8} + j) : 0.0f);",
            "}",
            f"__device__ __forceinline__ float xtk_ogs1_qd(const float* pGS1, const float* pS1, const float* pCXN, const unsigned short* pGOBS, int j) {{",
            f"  const float v = 0.05f * (pS1[{18 + J} + j] + pCXN[{9 + J} + j]);",
            f"  return pGS1[{18 + J} + j] + ((v > -{cl_lit} && v < {cl_lit}) ? 0.05f * xtk_ld_bf16(pGOBS, {J + 8 + J} + j) : 0.0f);",
            "}",
        ]
        bwd_a_obs = [list(s) for s in P["bwd_a"]]
        pre0 = [
            "const float owb0 = (pS1[3] * pS1[15] + pS1[6] * pS1[16]) + pS1[9] * pS1[17];",
            "const float owb1 = (pS1[4] * pS1[15] + pS1[7] * pS1[16]) + pS1[10] * pS1[17];",
            "const float owb2 = (pS1[5] * pS1[15] + pS1[8] * pS1[16]) + pS1[11] * pS1[17];",
            f"const float ogfe_10 = pGFE[10] + ((0.25f * owb0 > -{cl_lit} && 0.25f * owb0 < {cl_lit}) ? 0.25f * xtk_ld_bf16(pGOBS, {J}) : 0.0f);",
            f"const float ogfe_11 = pGFE[11] + ((0.25f * owb1 > -{cl_lit} && 0.25f * owb1 < {cl_lit}) ? 0.25f * xtk_ld_bf16(pGOBS, {J + 1}) : 0.0f);",
            f"const float ogfe_12 = pGFE[12] + ((0.25f * owb2 > -{cl_lit} && 0.25f * owb2 < {cl_lit}) ? 0.25f * xtk_ld_bf16(pGOBS, {J + 2}) : 0.0f);",
            f"const float ogfe_{13 + ns} = pGFE[{13 + ns}] + ((-pS1[9] > -{cl_lit} && -pS1[9] < {cl_lit}) ? xtk_ld_bf16(pGOBS, {J + 8 + 2 * J}) : 0.0f);",
            f"const float ogfe_{13 + ns + 1} = pGFE[{13 + ns + 1}] + ((-pS1[10] > -{cl_lit} && -pS1[10] < {cl_lit}) ? xtk_ld_bf16(pGOBS, {J + 8 + 2 * J + 1}) : 0.0f);",
            f"const float ogfe_{13 + ns + 2} = pGFE[{13 + ns + 2}] + ((-pS1[11] > -{cl_lit} && -pS1[11] < {cl_lit}) ? xtk_ld_bf16(pGOBS, {J + 8 + 2 * J + 2}) : 0.0f);",
        ]
        rep_gfe = {f"pGFE[{k}]": f"ogfe_{k}" for k in (10, 11, 12, 13 + ns, 13 + ns + 1, 13 + ns + 2)}
        pat_gfe = _re.compile(r"pGFE\[(?:" + "|".join(str(k) for k in (10, 11, 12, 13 + ns, 13 + ns + 1, 13 + ns + 2)) + r")\]")
        bwd_a_obs[0] = pre0 + [pat_gfe.sub(lambda m: rep_gfe[m.group(0)], s) for s in bwd_a_obs[0]]
        pat_ga = _re.compile(r"^qGA\[(\d+)\] = (.+);$")
        bwd_a_obs[1] = [
            pat_ga.sub(
                lambda m: f"qGA[{m.group(1)}] = ({m.group(2)}) + ((pA[{m.group(1)}] > -{cl_lit} && pA[{m.group(1)}] < {cl_lit}) ? xtk_ld_bf16(pGOBS, {m.group(1)}) : 0.0f);",
                s,
            )
            for s in bwd_a_obs[1]
        ]
        bwd_b_obs = [list(s) for s in P["bwd_b"]]
        pat_gs1 = _re.compile(r"pGS1\[(\d+)\]")

        def _rep_gs1(m):
            k = int(m.group(1))
            if 18 <= k < 18 + J:
                return f"xtk_ogs1_q(pGS1, pS1, pCXN, pGOBS, {k - 18})"
            if 18 + J <= k < K.NS:
                return f"xtk_ogs1_qd(pGS1, pS1, pCXN, pGOBS, {k - 18 - J})"
            return m.group(0)

        bwd_b_obs[1] = [pat_gs1.sub(_rep_gs1, s) for s in bwd_b_obs[1]]
        T += head(
            "xs_tail_obs_bwd",
            ("S", "Y", "S1", "EX", "A", "AL", "CX", "CXN", "TAB", "C", "GS1", "GFE", "GR", "GDN", "GOBS"),
            ("GS", "GY", "GA", "GAL"),
            P["nslot"],
            bf16_args=("GOBS",),
        )
        T += lanes(bwd_a_obs) + ["  __syncthreads();"] + lanes(bwd_b_obs) + ["}"]
    facts = dict(lanes=K.L, nE=K.nE, nF=K.nF, NC=K.NC, nslot=P["nslot"], fwd=[len(s) for s in P["fwd"]], comb=len(P["comb"]),
                 bwd_a=[len(s) for s in P["bwd_a"]], bwd_b=[len(s) for s in P["bwd_b"]],
                 wm_lanes=K.L_wm, wm_fwd=[len(s) for s in PW["fwd"]], wm_bwd_a=[len(s) for s in PW["bwd_a"]], wm_bwd_b=[len(s) for s in PW["bwd_b"]], obs=emit_obs)  # fmt: skip
    return "\n".join(T) + "\n", facts


# ---------------------------------------------------------------- the check without a GPU
def py_run(K, P, arrs):
    """Run the generated Python statements as the kernels would (all lanes of a row, then the part after the barrier)."""
    o = {a: [None] * n for a, n in (("S1", K.NS), ("FE", K.nF), ("R", 1), ("DN", 1), ("EX", K.nE), ("GS", K.NS), ("GY", K.NY), ("GA", K.J), ("GAL", K.J))}
    ns = {"math": math, **arrs, **{"o_" + a: v for a, v in o.items()}}

    def run(progs, sh):
        for st in progs:
            exec("\n".join(st), {**ns, "sh": sh})  # noqa: S102  (our own generated statements)

    sh = [None] * K.nE
    run(P["fwd"], sh), run([P["comb"]], sh)
    if "GS1" in arrs:
        ns.update(S1=o["S1"], EX=o["EX"])
        sh = [None] * P["nslot"]
        run(P["bwd_a"], sh), run(P["bwd_b"], sh)
    return o


def plain(K, S, Y, A, AL, CX, TAB, C):
    f = FloatOps(TAB)
    S1 = integrate(f, K, S, Y, C)
    FE, EX = stage2(f, K, S1, A, AL, CX, C)
    r, dn, soft = combine(f, K, EX, CX, C)
    return S1, FE, r, dn, soft


def made_up(seed=1):
    """A robot for the self-test: two legs of six hinges with a contact body, a waist of two hinges, two arms of two."""
    rnd = random.Random(seed)
    g = lambda n, s=1.0: [rnd.gauss(0, s) for _ in range(n)]  # noqa: E731
    parent, pos, rot, axis, col, order, nj = {}, {}, {}, {}, {}, [], 0
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def qrot():
        w, x, y, z = (c / math.sqrt(sum(v * v for v in qq)) for qq in [g(4)] for c in qq)
        return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]  # fmt: skip

    def body(b, par, hinge):
        nonlocal nj
        parent[b], pos[b], rot[b] = par, g(3, 0.15), (eye if rnd.random() < 0.6 else qrot())
        ax = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], qrot()[0]][rnd.randrange(4)]
        axis[b], col[b] = (ax, nj) if hinge else (None, -1)
        nj += 1 if hinge else 0
        order.append(b)

    for b in range(2, 8):
        body(b, 1 if b == 2 else b - 1, True)
    body(8, 7, False)
    for b in range(9, 15):
        body(b, 1 if b == 9 else b - 1, True)
    body(15, 14, False)
    body(16, 1, True), body(17, 16, True), body(18, 17, True), body(19, 18, True), body(20, 17, True), body(21, 20, True)
    out = [8, 15, 7, 14, 1, 3, 10, 17, 19, 21]
    coll_frame, sole_frame = [4, 5, 5, 6, 7, 7, 8, 9], [2, 2, 2, 2, 3, 3, 3, 3]
    rc = dict(tracking_lin_vel=2.0, tracking_ang_vel=1.5, ang_vel_xy=-1.0, orientation=-10.0, action_rate=-2.0, feet_phase=5.0, pose=-0.5, close_feet_xy=-10.0, feet_ori=-5.0, alive=1.0)
    return Consts(J=nj, DT=0.02, DRIFT_W=0.625, x0=-4.0, hs=0.25, order=order, parent=parent, pos=pos, rot=rot, axis=axis, col=col, out=out, maxsplit=2, solesplit=2,
                  coll_frame=coll_frame, coll_local=[g(3, 0.05) for _ in coll_frame], coll_radius=[abs(x) * 0.05 for x in g(len(coll_frame))],
                  sole_frame=sole_frame, sole_local=[g(3, 0.05) for _ in sole_frame], sole_radius=[0.0] * len(sole_frame), rcfg=rc, term_tau=0.02,
                  default_q=g(nj, 0.3), pose_w=[abs(x) * 5 for x in g(nj)])  # fmt: skip


def selftest():
    K = made_up()
    text, facts = c_text(K)
    print("facts", facts, "C text bytes", len(text))
    P = programs(K, "py")
    rnd = random.Random(2)
    g = lambda n, s=1.0: [rnd.gauss(0, s) for _ in range(n)]  # noqa: E731
    nx = ny = 40
    TAB = [x for _ in range((nx - 1) * (ny - 1)) for x in g(4, 0.05)]
    worst_f = worst_g = 0.0
    for case in range(4):
        R = [x for row in made_up(10 + case).rot[2] for x in row] if case else [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        S = g(2, 1.5) + [0.4] + R + g(3) + g(3, 2.0) + g(K.J, 0.5) + g(K.J, 3.0)
        Y = g(K.NY, 0.0 if case == 3 else 1.0)
        if case == 3:  # the small-angle branch
            S[15:18] = [0.0, 0.0, 0.0]
        A, AL, CX = g(K.J), g(K.J), g(K.NCX, 0.3)
        C = [abs(x) * 0.05 + 0.01 for x in g(K.NY)] + ([0.0] * K.NY if case == 3 else g(K.NY, 0.01)) + [0.7, float(nx - 1), float(ny - 1)]
        G = dict(GS1=g(K.NS), GFE=g(K.nF), GR=[rnd.gauss(0, 1)], GDN=[rnd.gauss(0, 1)])
        o = py_run(K, P, dict(S=S, Y=Y, A=A, AL=AL, CX=CX, TAB=TAB, C=C, **G))
        S1, FE, r, dn, _ = plain(K, S, Y, A, AL, CX, TAB, C)
        for a_, b_ in ((o["S1"], S1), (o["FE"], FE), (o["R"], [r]), (o["DN"], [dn])):
            worst_f = max(worst_f, max(abs(x - y) for x, y in zip(a_, b_)))

        def loss(S_, Y_, A_, AL_):
            s1, fe, r_, _, soft = plain(K, S_, Y_, A_, AL_, CX, TAB, C)
            return sum(c * v for c, v in zip(G["GS1"], s1)) + sum(c * v for c, v in zip(G["GFE"], fe)) + G["GR"][0] * r_ + G["GDN"][0] * soft

        for which, base, grad in ((0, S, o["GS"]), (1, Y, o["GY"]), (2, A, o["GA"]), (3, AL, o["GAL"])):
            for k in range(len(base)):
                h = 1e-6
                args = [list(S), list(Y), list(A), list(AL)]
                args[which][k] += h
                lp = loss(*args)
                args[which][k] -= 2 * h
                fd = (lp - loss(*args)) / (2 * h)
                worst_g = max(worst_g, abs(fd - grad[k]) / (1.0 + abs(fd)))
        print(f"case {case}: forward max abs diff {worst_f:.3e}, gradient max rel diff against finite differences {worst_g:.3e}")
    ok = worst_f < 1e-11 and worst_g < 2e-5
    # Also test lightweight WM-only tail (S1 + FE, zero colliders/arms/reward)
    PW = programs_wm(K, "py")
    worst_wf = worst_wg = 0.0
    for case in range(2):
        R = [x for row in made_up(20 + case).rot[2] for x in row] if case else [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        S = g(2, 1.5) + [0.4] + R + g(3) + g(3, 2.0) + g(K.J, 0.5) + g(K.J, 3.0)
        Y = g(K.NY, 1.0)
        C = [abs(x) * 0.05 + 0.01 for x in g(K.NY)] + g(K.NY, 0.01) + [1.0, float(nx - 1), float(ny - 1)]
        GS1, GFE = g(K.NS), g(K.nF)
        ow = {a: [None] * n for a, n in (("S1", K.NS), ("FE", K.nF), ("GS", K.NS), ("GY", K.NY))}
        nsw = {"math": math, "S": S, "Y": Y, "TAB": TAB, "C": C, "GS1": GS1, "GFE": GFE, **{"o_" + a: v for a, v in ow.items()}}
        for st in PW["fwd"]:
            exec("\n".join(st), nsw)
        nsw["S1"] = ow["S1"]
        shw = [None] * max(1, PW["nslot"])
        for st in PW["bwd_a"]:
            exec("\n".join(st), {**nsw, "sh": shw})
        for st in PW["bwd_b"]:
            exec("\n".join(st), {**nsw, "sh": shw})
        S1, FE, _, _, _ = plain(K, S, Y, [0.0] * K.J, [0.0] * K.J, [0.0] * K.NCX, TAB, C)
        worst_wf = max(worst_wf, max(abs(x - y) for x, y in zip(ow["S1"], S1)), max(abs(x - y) for x, y in zip(ow["FE"], FE)))

        def wloss(S_, Y_):
            s1, fe, _, _, _ = plain(K, S_, Y_, [0.0] * K.J, [0.0] * K.J, [0.0] * K.NCX, TAB, C)
            return sum(c * v for c, v in zip(GS1, s1)) + sum(c * v for c, v in zip(GFE, fe))

        for which, base, grad in ((0, S, ow["GS"]), (1, Y, ow["GY"])):
            for k in range(len(base)):
                h = 1e-6
                args = [list(S), list(Y)]
                args[which][k] += h
                lp = wloss(*args)
                args[which][k] -= 2 * h
                fd = (lp - wloss(*args)) / (2 * h)
                worst_wg = max(worst_wg, abs(fd - grad[k]) / (1.0 + abs(fd)))
    print(f"wm_tail: forward max abs diff {worst_wf:.3e}, gradient max rel diff {worst_wg:.3e}")
    ok = ok and worst_wf < 1e-11 and worst_wg < 2e-5
    print("TAILGEN_CHECK", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)

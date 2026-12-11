"""Thin physics call: MuJoCo Warp called directly, ONE Warp call per policy step (``--phys_call thin``).

The reference path (``Sim.physics``) leaves the XLA program four times per policy step, once per ``mjx.step``, computes the
PD torques in XLA between the substeps and hands the whole MJX data tree to Warp each time. After the last substep XLA
decodes the contact forces of the termination bodies from the whole contact pool (``Sim.collider_forces``).
Here the Warp model and data live in Warp memory for the whole run. One ``wp.jax_callable`` per policy step takes the state
(qpos, qvel, qacc_warmstart), the PD target and the PD gain scales, runs the 4 substeps inside ONE captured CUDA graph (the
PD law as a small kernel in front of each substep) and returns the new state, the net contact force on each termination
collider and the number of contacts. The physics kernels, their order and the solver settings are the ones of the MJX
bridge: the same ``mujoco_warp.step`` of the copy inside MJX on a model built from the same MuJoCo model.

The graph is captured once against Warp's own staging buffers (graph mode WARP_STAGED), so it does not depend on the buffer
addresses XLA hands over. The per-world model fields (masses, inertias, CoM offsets, friction) are read at the FIRST call
only. They are constant after ``Sim.world``. A Sim with the thin call therefore serves ONE world (the training run).

An option that keeps the result within the reference's own repeat spread (the stock solve is not bitwise repeatable):
  ``--phys_fuse 1``  the three backward tree passes (composite inertia, subtree CoM, RNE forces) as one kernel each that
                     walks a world's bodies in level order, instead of one launch per tree level.
  ``--phys_fuse 2``  also 9 instead of 12 kernel launches per trip of the constraint solver loop (Newton, pyramidal cone,
                     sparse Jacobian): the counter reset rides in the convergence kernel, the per-world part of the gradient
                     update rides in the thread of row 0 of the constraint force kernel, and the gradient kernel clears the
                     constraint force it has read, so the next rebuild needs no clearing launch. Every kernel stays wide. A trip with every world done costs 49 us in stock (12 launches), and the loop runs
                     until the slowest world is done (11 to 13 trips for a mean need of 3.7).
"""

from __future__ import annotations

import numpy as np
import warp as wp
from mujoco.mjx.third_party import mujoco_warp as mjw
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import solver
from mujoco.mjx.third_party.mujoco_warp._src import types as mjt

from . import task

WORLD_FIELDS = ("body_mass", "body_inertia", "body_ipos", "geom_friction")
STAGE_IN = ("qpos", "qvel", "warm", "target", "kp", "kd")


# ---------------------------------------------------------------------------------------------- fused backward tree passes
@wp.kernel(enable_backward=False)
def _crb_acc_fused(body_parentid: wp.array(dtype=int), order: wp.array(dtype=int), nord: int, crb: wp.array2d(dtype=mjt.vec10)):
    worldid = wp.tid()
    for i in range(nord):
        bodyid = order[i]
        pid = body_parentid[bodyid]
        if pid != 0:
            crb[worldid, pid] = crb[worldid, pid] + crb[worldid, bodyid]


@wp.kernel(enable_backward=False)
def _cfrc_acc_fused(body_parentid: wp.array(dtype=int), order: wp.array(dtype=int), nord: int, cfrc: wp.array2d(dtype=wp.spatial_vector)):
    worldid = wp.tid()
    for i in range(nord):
        bodyid = order[i]
        if bodyid != 0:
            pid = body_parentid[bodyid]
            cfrc[worldid, pid] = cfrc[worldid, pid] + cfrc[worldid, bodyid]


@wp.kernel(enable_backward=False)
def _com_acc_fused(body_parentid: wp.array(dtype=int), order: wp.array(dtype=int), nord: int, subtree_com: wp.array2d(dtype=wp.vec3)):
    worldid = wp.tid()
    for i in range(nord):
        bodyid = order[i]
        if bodyid != 0:
            pid = body_parentid[bodyid]
            subtree_com[worldid, pid] = subtree_com[worldid, pid] + subtree_com[worldid, bodyid]


_ORDER: dict = {}  # id(model) -> (bodies in level order from the leaves, count, block size)
_STOCK: dict = {}


def _crb(m, d):
    o = _ORDER.get(id(m))
    if o is None:
        return _STOCK["crb"](m, d)
    wp.copy(d.crb, d.cinert)
    wp.launch(_crb_acc_fused, dim=d.nworld, inputs=[m.body_parentid, o[0], o[1]], outputs=[d.crb], block_dim=o[2])
    d.M.zero_()
    wp.launch(smooth._M, dim=(d.nworld, m.nv), inputs=[m.dof_bodyid, m.dof_parentid, m.dof_armature, m.M_rownnz, m.M_rowadr, d.cdof, d.crb], outputs=[d.M])  # fmt: skip


def _com_pos(m, d):
    o = _ORDER.get(id(m))
    if o is None:
        return _STOCK["com_pos"](m, d)
    wp.launch(smooth._subtree_com_init, dim=(d.nworld, m.nbody), inputs=[m.body_mass, d.xipos], outputs=[d.subtree_com])
    wp.launch(_com_acc_fused, dim=d.nworld, inputs=[m.body_parentid, o[0], o[1]], outputs=[d.subtree_com], block_dim=o[2])
    wp.launch(smooth._subtree_div, dim=(d.nworld, m.nbody), inputs=[m.body_subtreemass, d.subtree_com], outputs=[d.subtree_com])
    wp.launch(smooth._cinert, dim=(d.nworld, m.nbody), inputs=[m.body_rootid, m.body_mass, m.body_inertia, d.xipos, d.ximat, d.subtree_com], outputs=[d.cinert])  # fmt: skip
    wp.launch(smooth._cdof, dim=(d.nworld, m.njnt), inputs=[m.body_rootid, m.jnt_type, m.jnt_dofadr, m.jnt_bodyid, d.xmat, d.xanchor, d.xaxis, d.subtree_com], outputs=[d.cdof])  # fmt: skip


def _cfrc_backward(m, d):
    o = _ORDER.get(id(m))
    if o is None:
        return _STOCK["bwd"](m, d)
    wp.launch(_cfrc_acc_fused, dim=d.nworld, inputs=[m.body_parentid, o[0], o[1]], outputs=[d.cfrc_int], block_dim=o[2])


def install_fused(m, block_dim: int = 8):
    """Register a Warp model for the fused tree passes. Models that are not registered keep the stock passes."""
    order = np.concatenate([lvl.numpy() for lvl in m.body_tree][::-1]).astype(np.int32)
    _ORDER[id(m)] = (wp.array(order, dtype=int, device=m.body_parentid.device), int(order.size), int(block_dim))
    if not _STOCK:
        _STOCK.update(crb=smooth.crb, com_pos=smooth.com_pos, bwd=smooth._rne_cfrc_backward)
        smooth.crb, smooth.com_pos, smooth._rne_cfrc_backward = _crb, _com_pos, _cfrc_backward


# ------------------------------------------------------------------------------------------- fused solver trips (fuse 2)
@wp.kernel(module="unique", enable_backward=False, grid_stride=True)
def _qfrc_fused(nefc: wp.array(dtype=int), J_rownnz: wp.array2d(dtype=int), J_rowadr: wp.array2d(dtype=int), J_colind: wp.array3d(dtype=int),
                J: wp.array3d(dtype=float), efc_force: wp.array2d(dtype=float), changed: wp.array(dtype=int), alpha: wp.array(dtype=float),
                done: wp.array(dtype=bool), qfrc_constraint: wp.array2d(dtype=float), grad_dot: wp.array(dtype=float),
                newton_decrement: wp.array(dtype=float), grad_scale: wp.array(dtype=float), search_unchanged: wp.array(dtype=bool)):  # fmt: skip
    # solver._update_constraint_init_qfrc_constraint_sparse(False): qfrc_constraint += J^T force, one thread per row. The thread
    # of row 0 also does the per-world work of solver._update_gradient_zero_grad_dot(True) (stock: an own launch).
    worldid, efcid = wp.tid()
    dn = done[worldid]
    ch = changed[worldid]
    if efcid == 0:
        search_unchanged[worldid] = dn or ch == 0
        if not dn:
            if ch == 0:
                sigma = grad_scale[worldid]
                new_sigma = sigma - alpha[worldid]
                ratio = float(0.0)
                if sigma != 0.0:
                    ratio = new_sigma / sigma
                ratio_sq = ratio * ratio
                grad_dot[worldid] *= ratio_sq
                newton_decrement[worldid] *= ratio_sq
                grad_scale[worldid] = new_sigma
            else:
                grad_dot[worldid] = 0.0
                newton_decrement[worldid] = 0.0
                grad_scale[worldid] = 1.0
    if dn:
        return
    if ch == 0:
        return
    if efcid >= nefc[worldid]:
        return
    force = efc_force[worldid, efcid]
    if force == 0.0:
        return
    rownnz = J_rownnz[worldid, efcid]
    rowadr = J_rowadr[worldid, efcid]
    for i in range(rownnz):
        sparseid = rowadr + i
        colind = J_colind[worldid, 0, sparseid]
        wp.atomic_add(qfrc_constraint[worldid], colind, J[worldid, 0, sparseid] * force)


@wp.kernel(module="unique", enable_backward=False)
def _grad_fused(qfrc_smooth: wp.array2d(dtype=float), efc_Ma: wp.array2d(dtype=float), changed: wp.array(dtype=int), done: wp.array(dtype=bool),
                qfrc_constraint: wp.array2d(dtype=float), grad_o: wp.array2d(dtype=float), grad_dot: wp.array(dtype=float)):  # fmt: skip
    # solver._update_gradient_grad(True), one thread per dof. The constraint force is cleared after its use: the next rebuild
    # starts from zero (stock: an own clearing launch per trip).
    worldid, dofid = wp.tid()
    if done[worldid]:
        return
    if changed[worldid] == 0:
        return
    grad = efc_Ma[worldid, dofid] - qfrc_smooth[worldid, dofid] - qfrc_constraint[worldid, dofid]
    grad_o[worldid, dofid] = grad
    qfrc_constraint[worldid, dofid] = 0.0
    wp.atomic_add(grad_dot, worldid, grad * grad)


_DONE_K: dict = {}


def _done_fused(warn_overflow: int):
    """solver._solve_done plus the reset of the two change counters for the next trip (stock: an own launch per trip)."""
    if warn_overflow in _DONE_K:
        return _DONE_K[warn_overflow]
    ITER = int(mjt.OverflowType.ITERATIONS)
    WARN = bool(warn_overflow & ITER)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(opt_tolerance: wp.array(dtype=float), opt_iterations: int, inertia_scale: wp.array(dtype=float),
               grad_dot: wp.array(dtype=float), newton_decrement: wp.array(dtype=float), improvement_in: wp.array(dtype=float),
               alpha_in: wp.array(dtype=float), done_in: wp.array(dtype=bool), solver_niter_out: wp.array(dtype=int),
               overflow_out: wp.array(dtype=int), nsolving_out: wp.array(dtype=int), done_out: wp.array(dtype=bool),
               quad_changed_count_out: wp.array(dtype=int), state_changed_count_out: wp.array(dtype=int)):  # fmt: skip
        worldid = wp.tid()
        quad_changed_count_out[worldid] = 0
        state_changed_count_out[worldid] = 0
        if done_in[worldid]:
            return
        solver_niter_out[worldid] += 1
        tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
        scale = inertia_scale[worldid]
        alpha = alpha_in[worldid]
        improvement = scale * improvement_in[worldid]
        gradient = scale * wp.sqrt(grad_dot[worldid])
        model_improvement = scale * 0.5 * newton_decrement[worldid]
        done = (alpha == 0.0) or (improvement > 0.0 and improvement < tolerance) or (gradient < tolerance) or (model_improvement < tolerance)
        if done or solver_niter_out[worldid] == opt_iterations:
            if not done and solver_niter_out[worldid] == opt_iterations:
                if wp.static(WARN):
                    wp.printf("solver iterations limit reached - please increase iterations beyond %u\n", opt_iterations)
                overflow_out[worldid] = overflow_out[worldid] | wp.static(ITER)
            done_out[worldid] = True
            wp.atomic_add(nsolving_out, 0, -1)

    _DONE_K[warn_overflow] = kernel
    return kernel


_SOLVER: set = set()  # id(model) of the models with the fused trips
_STOCK_S: dict = {}


def _fusable(m, ctx) -> bool:
    return (id(m) in _SOLVER and solver._use_incremental(m) and m.is_sparse and not solver._sparse_compact(ctx)
            and m.opt.integrator != mjt.IntegratorType.DISCRETE and not (m.opt.enableflags & mjt.EnableBit.SLEEP))  # fmt: skip


def _start_fused(m, d, ctx):
    """The start of solver._solve, then the two things the fused trips rely on: zero change counters and a zero constraint force."""
    warmstart = not (m.opt.disableflags & mjt.DisableBit.WARMSTART)
    wp.launch(solver._solve_init_dof(warmstart, m.is_sparse), dim=(d.nworld, m.nv), inputs=[d.nefc, d.qacc_warmstart, d.qacc_smooth], outputs=[d.qacc, d.qfrc_constraint])  # fmt: skip
    solver.init_context(m, d, ctx, grad=False, compact=False)
    solver._update_gradient(m, d, ctx, compact=False)
    ctx.search_unchanged.zero_()
    d.qfrc_constraint.zero_()
    wp.launch(solver._zero_change_counters, dim=d.nworld, outputs=[ctx.quad_changed_count, ctx.state_changed_count])


def _trip_fused(m, d, ctx, nsolving, compact: bool = False):
    """solver._solver_iteration for Newton + pyramidal + sparse with 9 launches. The kernels and their inputs are the stock ones
    except _qfrc_fused, _grad_fused and _done_fused."""
    solver._linesearch(m, d, ctx)
    wp.launch(solver._update_constraint_efc(True), dim=(d.nworld, d.njmax),
              inputs=[m.opt.impratio_invsqrt, d.ne, d.nf, d.nefc, d.contact.friction, d.contact.dim, d.contact.efc_address, d.efc.type, d.efc.id,
                      d.efc.D, d.efc.frictionloss, d.nacon, ctx.Jaref, ctx.ls_exhausted, ctx.done],
              outputs=[d.efc.force, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, ctx.state_changed_count])  # fmt: skip
    wp.launch(_qfrc_fused, dim=(d.nworld, d.njmax),
              inputs=[d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.force, ctx.state_changed_count, ctx.alpha, ctx.done],
              outputs=[d.qfrc_constraint, ctx.grad_dot, ctx.newton_decrement, ctx.grad_scale, ctx.search_unchanged])  # fmt: skip
    wp.launch(_grad_fused, dim=(d.nworld, m.nv), inputs=[d.qfrc_smooth, d.efc.Ma, ctx.state_changed_count, ctx.done],
              outputs=[d.qfrc_constraint, ctx.grad, ctx.grad_dot])  # fmt: skip
    inc = solver._update_gradient_h_incremental_sparse(False)
    slots = solver._jtdaj_groups_per_world(d.nworld, ctx.quad_changed_ids.shape[1], inc)
    wp.launch(inc, dim=(d.nworld, slots, solver._JTDAJ_THREADS_PER_GROUP),
              inputs=[d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.D, d.efc.state, d.dof_cdof, ctx.quad_changed_ids,
                      ctx.quad_changed_count, slots], outputs=[ctx.h])  # fmt: skip
    solver._cholesky_factorize_solve(m, d, ctx, skip_unchanged=True, skip_noflip=True)
    wp.launch(_done_fused(int(m.opt.warn_overflow)), dim=d.nworld,
              inputs=[m.opt.tolerance, m.opt.iterations, ctx.inertia_scale, ctx.grad_dot, ctx.newton_decrement, ctx.improvement, ctx.alpha, ctx.done],
              outputs=[d.solver_niter, d.overflow, nsolving, ctx.done, ctx.quad_changed_count, ctx.state_changed_count])  # fmt: skip


def _solve_fused(m, d, ctx, compact: bool = False):
    if compact or not _fusable(m, ctx):
        return _STOCK_S["solve"](m, d, ctx, compact)
    _start_fused(m, d, ctx)
    nsolving = wp.full(shape=(1,), value=d.nworld, dtype=int)
    if m.opt.iterations != 0 and m.opt.graph_conditional:
        wp.capture_while(nsolving, while_body=_trip_fused, m=m, d=d, ctx=ctx, nsolving=nsolving)
    else:
        for _ in range(m.opt.iterations):
            _trip_fused(m, d, ctx, nsolving)
    wp.launch(solver._qfrc_constraint_from_grad, dim=(d.nworld, m.nv), inputs=[d.qfrc_smooth, d.efc.Ma, ctx.grad, ctx.grad_scale], outputs=[d.qfrc_constraint])  # fmt: skip


def install_solver_fused(m):
    """Register a Warp model for the fused solver trips. Other models (the evaluator's MJX model) keep the stock solver."""
    _SOLVER.add(id(m))
    if not _STOCK_S:
        _STOCK_S["solve"] = solver._solve
        solver._solve = _solve_fused


# ------------------------------------------------------------------------------------------------- PD law and termination
@wp.kernel(enable_backward=False)
def _pd_torques(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), target: wp.array2d(dtype=float),
                kp_scale: wp.array2d(dtype=float), kd_scale: wp.array2d(dtype=float), KP: wp.array(dtype=float), KD: wp.array(dtype=float),
                Q0: wp.array(dtype=float), EFFORT: wp.array(dtype=float), action_scale: float, ctrl: wp.array2d(dtype=float)):  # fmt: skip
    # task.torques: kp_scale * KP * (ACTION_SCALE * a + DEFAULT_Q - q) - kd_scale * KD * qd, clipped to the effort limits
    worldid, j = wp.tid()
    tau = kp_scale[worldid, j] * KP[j] * (action_scale * target[worldid, j] + Q0[j] - qpos[worldid, 7 + j]) - kd_scale[worldid, j] * KD[j] * qvel[worldid, 6 + j]
    ctrl[worldid, j] = wp.clamp(tau, -EFFORT[j], EFFORT[j])


@wp.kernel(enable_backward=False)
def _collider_forces(nacon: wp.array(dtype=int), contact_worldid: wp.array(dtype=int), contact_efc_address: wp.array2d(dtype=int),
                     contact_friction: wp.array(dtype=mjt.vec5), contact_frame: wp.array(dtype=wp.mat33), contact_geom: wp.array(dtype=wp.vec2i),
                     efc_force: wp.array2d(dtype=float), slot_of: wp.array(dtype=int), ndim: int, force: wp.array3d(dtype=float)):  # fmt: skip
    # Sim.collider_forces: a contact's pyramid rows -> force in the contact frame -> world frame, summed per (world, collider)
    conid = wp.tid()
    if conid >= nacon[0]:
        return
    g = contact_geom[conid]
    slot = wp.max(slot_of[g[0]], slot_of[g[1]])
    if slot < 0:
        return
    worldid = contact_worldid[conid]
    p0 = float(0.0)
    p1 = float(0.0)
    p2 = float(0.0)
    p3 = float(0.0)
    total = float(0.0)
    for k in range(ndim):
        row = contact_efc_address[conid, k]
        if row >= 0:
            pk = efc_force[worldid, row]
            total += pk
            if k == 0:
                p0 = pk
            elif k == 1:
                p1 = pk
            elif k == 2:
                p2 = pk
            elif k == 3:
                p3 = pk
    mu = contact_friction[conid]
    f1 = (p0 - p1) * mu[0]
    f2 = (p2 - p3) * mu[1]
    fr = contact_frame[conid]
    wp.atomic_add(force, worldid, slot, 0, fr[0, 0] * total + fr[1, 0] * f1 + fr[2, 0] * f2)
    wp.atomic_add(force, worldid, slot, 1, fr[0, 1] * total + fr[1, 1] * f1 + fr[2, 1] * f2)
    wp.atomic_add(force, worldid, slot, 2, fr[0, 2] * total + fr[1, 2] * f1 + fr[2, 2] * f2)


# ---------------------------------------------------------------------------------------------------------- the thin call
class ThinPhysics:
    """``call(qpos, qvel, qacc_warmstart, target, kp, kd, body_mass, body_inertia, body_ipos, geom_friction) ->
    (qpos, qvel, qacc_warmstart, force (N, n, 3), nacon (1,))`` after ``task.DECIMATION`` physics substeps of all worlds, as
    one Warp call inside an XLA program."""

    def __init__(self, mj_model, num_envs: int, nconmax: int, njmax: int, naccdmax: int, term_slot, device, fuse: int = 0,
                 block_dim: int = 8):  # fmt: skip
        N, mjm = num_envs, mj_model
        self.N, self.naconmax = N, N * nconmax
        self.n_slots = n_slots = int(np.max(term_slot)) + 1
        self.device = wp.get_device(f"cuda:{device.id}")
        with wp.ScopedDevice(self.device):
            m = mjw.put_model(mjm, batch_sizes={f: N for f in WORLD_FIELDS})
            d = mjw.make_data(mjm, nworld=N, naconmax=N * nconmax, njmax=njmax, naccdmax=N * (naccdmax or nconmax))
            if fuse:
                install_fused(m, block_dim)
            if fuse >= 2:
                install_solver_fused(m)
            const = [wp.array(np.asarray(x, np.float32), dtype=float) for x in (task.KP, task.KD, task.DEFAULT_Q, task.EFFORT)]
            slot_of = wp.array(np.asarray(term_slot, np.int32), dtype=int)
            mjw.step(m, d)  # loads every kernel module before the first graph capture (the state is overwritten per call)
            wp.synchronize_device(self.device)
        self.m, self.d = m, d
        J, ndim, substeps, scale = task.J, int(d.contact.efc_address.shape[1]), task.DECIMATION, float(task.ACTION_SCALE)
        assert mjm.nu == J and mjm.nq == 7 + J and mjm.nv == 6 + J, "one motor per joint behind a free root"

        def policy_step(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), warm: wp.array2d(dtype=float),
                        target: wp.array2d(dtype=float), kp: wp.array2d(dtype=float), kd: wp.array2d(dtype=float),
                        mass: wp.array2d(dtype=float), inertia: wp.array2d(dtype=wp.vec3), ipos: wp.array2d(dtype=wp.vec3),
                        fric: wp.array2d(dtype=wp.vec3), qpos_o: wp.array2d(dtype=float), qvel_o: wp.array2d(dtype=float),
                        warm_o: wp.array2d(dtype=float), force_o: wp.array3d(dtype=float), nacon_o: wp.array(dtype=int)):  # fmt: skip
            wp.copy(d.qpos, qpos)
            wp.copy(d.qvel, qvel)
            wp.copy(d.qacc_warmstart, warm)
            # the staging buffers of the model fields keep their address and their first values: the model reads them in place
            m.body_mass, m.body_inertia, m.body_ipos, m.geom_friction = mass, inertia, ipos, fric
            for _ in range(substeps):
                wp.launch(_pd_torques, dim=(N, J), inputs=[d.qpos, d.qvel, target, kp, kd, const[0], const[1], const[2], const[3], scale], outputs=[d.ctrl])  # fmt: skip
                mjw.step(m, d)
            wp.copy(qpos_o, d.qpos)
            wp.copy(qvel_o, d.qvel)
            wp.copy(warm_o, d.qacc_warmstart)
            force_o.zero_()
            wp.launch(_collider_forces, dim=d.naconmax, inputs=[d.nacon, d.contact.worldid, d.contact.efc_address, d.contact.friction, d.contact.frame,
                                                                d.contact.geom, d.efc.force, slot_of, ndim], outputs=[force_o])  # fmt: skip
            wp.copy(nacon_o, d.nacon)

        self.call = wp.jax_callable(policy_step, num_outputs=5, graph_mode=wp.JaxCallableGraphMode.WARP_STAGED, vmap_method=None,
                                    output_dims={"qpos_o": (N, mjm.nq), "qvel_o": (N, mjm.nv), "warm_o": (N, mjm.nv), "force_o": (N, n_slots, 3),
                                                 "nacon_o": (1,)}, stage_in_argnames=STAGE_IN)  # fmt: skip

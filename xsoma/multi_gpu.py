"""XSoma on several GPUs, layout AL (`--layout AL`): GPU 0 is the actor, every other visible GPU (or `learners` of them) a policy
learner.

An iteration:
  actor (GPU 0)          collects `env_steps` steps of all envs with the newest policy it has and fits the world model `wm_batches`
                         times (train.XSoma's collection and world-model programs, unchanged), then draws the imagination starts
                         of the learners' next round from the replay buffer, as train.XSoma.sample_starts draws them, and sends
                         them to the learners together with the world model;
  learners (GPU 1 to L)  update the policy on the starts and the world model of the actor's previous iteration, in rounds: every
                         learner takes one gradient of `pi_batch` imagined rollouts from the same policy, and all learners apply
                         all L gradients one after another, as L steps of the one-GPU update (clip, gradient gate, Adam step,
                         average), so their copies of the policy stay identical. An iteration has ceil(pi_updates / L) rounds.
With one learner (2 GPUs) the updates are those of one GPU, two per iteration. With three learners (4 GPUs) an iteration has one
round of three steps: the second and the third step use a gradient taken one and two steps earlier. Splitting one update's
rollouts over the learners instead would gain little, because an update is bound by kernel latency rather than by its batch
(on an H100 ~40 ms with 2048 rollouts and ~29 ms with 683). On any number of GPUs, the updates see the world model and the starts
of the previous iteration (one GPU: of the current one), and the actor collects with the policy of the learners' previous round.

The host: one thread starts the actor's programs, the main thread the learners'. With one thread for both the GPUs would take
turns, because a dispatch returns only once its program is launched: the learners' program launches thousands of short kernels,
and the collection runs MuJoCo Warp through Python callbacks. The actor's thread is the only one that touches GPU 0, where MuJoCo
Warp captures CUDA graphs: a copy into that GPU from another thread during a capture breaks it. The learners' rounds are one
program over all learner GPUs (shard_map). The main thread also writes train.main's log lines, log.jsonl, checkpoints and the
final evaluation, in the same formats, so evaluate.py and tools/make_figures.py read multi-GPU runs as they read one-GPU runs.
"""

from __future__ import annotations

import gc
import json
import math
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, SingleDeviceSharding
from jax.sharding import PartitionSpec as P

from . import buffer as rb
from . import nets, optim, task
from .train import XSoma, _EnvView, _WorldView, lower_lite, no_world, ring_rows, save_ckpt

START_KEYS = ("s_qpos", "s_qvel", "xi", "a_last", "cmd", "phase", "t", "freq", "offset", "delay")  # what imagination reads of a start
LEARNER_KEYS = ("pi", "opt_pi", "avg", "gn_ema", "nonfinite")  # the learners' part of the training state
PI_STATS = ("G", "r", "surv", "gn", "gn_gated")  # the statistics of the policy updates
STOP = object()  # tells the actor's thread to end


# ---------------------------------------------------------------- packing
def _start_keys(start):
    """Include the second previous action only when the simulator tracks it."""
    return START_KEYS + (("a_prev2",) if "a_prev2" in start else ())


def pack(tree):
    """All leaves of a pytree as one float32 vector: one copy between GPUs instead of one per leaf, and always a fresh buffer,
    never one that a donated training state owns."""
    return jnp.concatenate([x.astype(jnp.float32).ravel() for x in jax.tree.leaves(tree)])


def make_unpack(template):
    """The inverse of pack for pytrees shaped like `template`. The leaves lie along the last axis; leading axes are kept."""
    leaves, tdef = jax.tree.flatten(template)
    spec = [(x.shape, x.dtype, int(np.prod(x.shape))) for x in leaves]

    def unpack(v):
        out, i = [], 0
        for shape, dtype, n in spec:
            out.append(v[..., i : i + n].reshape(v.shape[:-1] + shape).astype(dtype))
            i += n
        return jax.tree.unflatten(tdef, out)

    return unpack


def warm_learners(cfg, learn, cL, starts_L, rep_L, heights, shard_s, rep_s, *more):
    """`--warm_learn 1`: one call of the learners' program before the training clock. It runs on a copy of the learners' state and
    an all-zero message, whose `active` flag is 0, and its outputs are dropped. Returns the seconds it took."""
    if not cfg.warm_learn:
        return 0.0
    t = time.perf_counter()
    cw = jax.device_put(jax.tree.map(np.asarray, cL), rep_s)
    out = learn(cw, jax.device_put(np.zeros(starts_L.shape, np.float32), shard_s), jax.device_put(np.zeros(rep_L.shape, np.float32), rep_s), heights, *more)
    jax.block_until_ready(out)
    del out, cw
    return time.perf_counter() - t


# ---------------------------------------------------------------- programs
def actor_message(xs: XSoma, L: int, rounds: int, K: int = 1):
    """The program that ends an actor iteration. It draws the imagination starts of the learners' next `rounds` rounds, `pi_batch`
    per learner and round, and packs each learner's share into one array (rounds, pi_batch, d); it packs the world model, its
    normalizers, the penalty scale and the two update flags into one vector; and it advances the iteration counter (pi_iter's job on
    one GPU)."""
    c = xs.cfg
    G = max(c.pi_grads, 1)  # `--pi_grads G`: G start batches per learner and round

    def message(carry):
        key, k_s = jax.random.split(carry["key"])
        st = jax.vmap(xs.sample_starts, in_axes=(None, 0))(carry["buf"], jax.random.split(k_s, rounds * L * G))
        leaves = jax.tree.leaves({k: st[k] for k in _start_keys(st)})  # in the order make_unpack reads them
        rows = jnp.concatenate([x.reshape(x.shape[:2] + (-1,)).astype(jnp.float32) for x in leaves], -1).reshape(rounds, L, G * c.pi_batch, -1)
        it = carry["it"]
        active = it >= c.wm_only_iters
        rep = pack({"wm": carry["wm"], "wm_b": carry["wm_b"], "scale": carry["env"].scale, "active": active & carry["wm_ok"],
                    "first": (it >= c.wm_only_iters) & (it < c.wm_only_iters + K)})  # fmt: skip  (K > 1, layout AWL: the first message)
        stats = {"wm_gated": (active & ~carry["wm_ok"]).astype(jnp.float32)}
        out, stats = xs.ring_out("pi", {**carry, "key": key, "it": it + 1}, stats, it)  # `--ring 1`: into the actor's ring
        return out, tuple(rows[:, l] for l in range(L)), rep, stats

    return message


def learner_program(xs: XSoma, mesh: Mesh, rounds: int, unpack_starts, unpack_rep, full: bool = False):
    """The learners' program: `rounds` rounds of policy updates, as one shard_map program over the learner GPUs. It returns the
    learners' new state, the policy packed for the actor, and the statistics averaged over the round's gradients. A round whose
    world model failed the gate (the message's `active` flag) leaves the learners' state as it was; before `wm_only_iters` the host
    does not start the program at all."""
    c = xs.cfg
    L = mesh.devices.size
    G = max(c.pi_grads, 1)  # `--pi_grads G`: every learner takes G gradients per round in one imagination program (see Config)
    if c.pi_mean and G != 1:  # layout AL had no such check: the mean was silently skipped
        raise ValueError("--pi_mean 1 takes one gradient per learner (--pi_grads 1)")

    def apply(sub, g, first):
        """train.XSoma.policy_update after its gradient: the clip, the gradient gate, the Adam step and the policy average."""
        grads, gn = optim.clip_by_global_norm(g, c.pi_clip)
        finite = jnp.isfinite(gn)
        f0 = sub["gn_ema"] <= 0
        ok = finite & (f0 | (c.pi_gn_gate <= 0) | (gn < c.pi_gn_gate * sub["gn_ema"]))
        gn_ema = jnp.where(ok, jnp.where(f0, gn, 0.98 * sub["gn_ema"] + 0.02 * gn), 1.01 * sub["gn_ema"])
        grads = jax.tree.map(lambda x: jnp.where(ok, x, 0.0), grads)
        pi, opt_pi = optim.step(sub["pi"], grads, sub["opt_pi"], xs.pi_mask, xs.pi_lr_step(sub["opt_pi"]["t"]), betas=(c.pi_b1, c.pi_b2), momentum=c.pi_mom, ok=ok, ns_steps=c.ns_steps, ns_polar=c.ns_polar, sym_block=bool(c.pi_sym), normuon=bool(c.pi_normuon), wd=c.pi_wd)
        avg = optim.ema(sub["avg"], pi, xs.ema_decay(opt_pi["t"]), first)
        out = {**sub, "pi": pi, "opt_pi": opt_pi, "avg": avg, "gn_ema": gn_ema, "nonfinite": sub["nonfinite"] + (~finite).astype(jnp.int32)}
        return out, {"gn": gn, "gn_gated": (finite & ~ok).astype(jnp.float32)}

    def ahead_step(sub):
        """`--pi_ahead`: the step optim.step is predicted to take next, per leaf (the learning rate included). Adam leaves: the
        step when the next gradient equals the bias-corrected first moment. Muon leaves: the step when the next gradient equals
        the momentum buffer, which is the orthogonalized buffer. Before the first update both are zero."""
        t = jnp.maximum(sub["opt_pi"]["t"], 1).astype(jnp.float32)
        lr = xs.pi_lr_step(sub["opt_pi"]["t"])  # the rate of the next step (constant without --pi_lr_end)
        bc1, bc2 = 1 - c.pi_b1**t, 1 - c.pi_b2**t  # the betas of the policy's optimizer (apply)
        flat_p, tdef = jax.tree.flatten(sub["pi"])
        flat_s, flat_m = tdef.flatten_up_to(sub["opt_pi"]["leaves"]), tdef.flatten_up_to(xs.pi_mask)

        def leaf(p, st, m):
            if m:  # optim.step's Muon leaf with g = buf: buf stays, the update is newton_schulz(buf)
                u = optim.newton_schulz(st["buf"], steps=c.ns_steps, polar=c.ns_polar).astype(jnp.float32)
                if c.pi_normuon:
                    u = optim._normuon(u)
                return lr * 0.2 * max(p.shape[0], p.shape[1]) ** 0.5 * u
            return (lr / bc1) * st["m"] / (jnp.sqrt(st["v"]) / jnp.sqrt(bc2) + 1e-8)

        return tdef.unflatten([leaf(p, st, m) for p, st, m in zip(flat_p, flat_s, flat_m)])

    def ahead(sub, j, step=None):
        """`--pi_ahead A`: the policy moved A * j predicted steps ahead (ahead_step)."""
        if c.pi_ahead <= 0:
            return sub["pi"]
        w = c.pi_ahead * jnp.asarray(j, jnp.float32)
        return jax.tree.map(lambda p, d: (p - w * d).astype(p.dtype), sub["pi"], ahead_step(sub) if step is None else step)

    def local(cL, starts, rep, heights):
        """One learner's view: the learners' state and the message are copies, `starts` is this learner's share."""
        m = unpack_rep(rep)
        key, k_p = jax.random.split(cL["key"])
        k_p = jax.random.fold_in(k_p, jax.lax.axis_index("l"))  # each learner its own observation noise and commands
        lkeys = LEARNER_KEYS + (("critic", "critic_b", "opt_v") if c.critic else ())
        sub0 = {k: cL[k] for k in lkeys}

        def round_(sub, x):
            st, k = x
            crit_arg = (sub["critic"], sub["critic_b"]) if c.critic else (None, None)
            if G == 1:
                pi_at = sub["pi"] if c.pi_mean else ahead(sub, jax.lax.axis_index("l"))  # `--pi_ahead`: learner l looks l steps ahead
                out_ig, g = xs.imagine_grad(pi_at, m["wm"], m["wm_b"], unpack_starts(st), jax.random.split(k, c.horizon), m["scale"], heights, critic=crit_arg[0], critic_b=crit_arg[1])
                aux = out_ig[1]
                crit_data = out_ig[2] if c.critic else None
                if c.pi_mean:  # `--pi_mean 1`: ONE update per round from the mean gradient of all learners' rollouts (L x pi_batch)
                    sub, s2 = apply(sub, jax.lax.pmean(g, "l"), m["first"])
                    if c.critic:
                        ok_c = jnp.isfinite(s2["gn"]) & (s2["gn_gated"] < 0.5)
                        cr, cb, ov = xs.critic_update(sub["critic"], sub["critic_b"], sub["opt_v"], crit_data, ok_c, pmean_fn=lambda z: jax.lax.pmean(z, "l"), n_devices=L)
                        sub = {**sub, "critic": cr, "critic_b": cb, "opt_v": ov}
                    return sub, {**jax.lax.pmean(aux, "l"), **s2}
                # every learner applies every learner's gradient, in the learners' order
                gs = jax.lax.all_gather(g, "l")
            else:  # G gradients of pi_batch rollouts each, from the same policy, as one batched imagination (G x pi_batch rollouts)
                assert not c.critic, "--critic 1 supports --pi_grads 1"
                stg = jax.tree.map(lambda x: x.reshape((G, c.pi_batch) + x.shape[1:]), unpack_starts(st))
                kg = jax.random.split(k, G * c.horizon).reshape(G, c.horizon, -1)
                if getattr(c, "pi_gloop", 0):  # `--pi_gloop 1`: the G gradients as G separate chains of the one program (no vmap, so
                    #                              the kernel tail works). The chains share no buffer that one of them writes, so
                    #                              XLA's CUDA graph may run them side by side on the card.
                    step = ahead_step(sub) if c.pi_ahead > 0 else None
                    outs = []
                    for gi in range(G):
                        pi_at = ahead(sub, jax.lax.axis_index("l") * G + gi, step) if c.pi_ahead > 0 else sub["pi"]
                        outs.append(xs.imagine_grad(pi_at, m["wm"], m["wm_b"], jax.tree.map(lambda x: x[gi], stg), kg[gi], m["scale"], heights))
                    (_, aux), g = jax.tree.map(lambda *xs_: jnp.stack(xs_), *outs)
                elif c.pi_ahead > 0:  # gradient j = l * G + g of the round at its own predicted policy (the policy is batched over g)
                    js, step = jax.lax.axis_index("l") * G + jnp.arange(G), ahead_step(sub)
                    (_, aux), g = jax.vmap(lambda s_, k_, j_: xs.imagine_grad(ahead(sub, j_, step), m["wm"], m["wm_b"], s_, k_, m["scale"], heights))(stg, kg, js)
                else:
                    (_, aux), g = jax.vmap(lambda s_, k_: xs.imagine_grad(sub["pi"], m["wm"], m["wm_b"], s_, k_, m["scale"], heights))(stg, kg)
                aux = jax.tree.map(lambda x: x.mean(0), aux)
                gs = jax.tree.map(lambda x: x.reshape((L * G,) + x.shape[2:]), jax.lax.all_gather(g, "l"))  # learner by learner
            if c.flat:  # `--flat 1`: the L steps one after the other, no loop around them
                s2s = []
                for l in range(L * G):
                    sub, s2 = apply(sub, jax.tree.map(lambda x: x[l], gs), m["first"])
                    s2s.append(s2)
                s2 = {k: jnp.stack([s[k] for s in s2s]) for k in s2s[0]}
            else:
                sub, s2 = jax.lax.scan(lambda s, gl: apply(s, gl, m["first"]), sub, gs)
            if c.critic and G == 1:
                ok_c = jnp.all(jnp.isfinite(s2["gn"]))
                cr, cb, ov = xs.critic_update(sub["critic"], sub["critic_b"], sub["opt_v"], crit_data, ok_c, pmean_fn=lambda z: jax.lax.pmean(z, "l"), n_devices=L)
                sub = {**sub, "critic": cr, "critic_b": cb, "opt_v": ov}
            return sub, {**jax.lax.pmean(aux, "l"), **jax.tree.map(jnp.mean, s2)}

        if c.flat:  # the rounds one after the other, no loop around them
            ks, sub, sts = jax.random.split(k_p, rounds), sub0, []
            for r in range(rounds):
                sub, st = round_(sub, (starts[r], ks[r]))
                sts.append(st)
            st = {k: jnp.stack([s[k] for s in sts]) for k in sts[0]}
        else:
            sub, st = jax.lax.scan(round_, sub0, (starts, jax.random.split(k_p, rounds)))
        ok = m["active"]
        sub = jax.tree.map(lambda new, old: jnp.where(ok, new, old), sub, sub0)
        st = {k: jnp.where(ok, v.mean(), 0.0) for k, v in st.items()}
        out = {**sub, "key": key}
        row = jnp.stack([st[k] for k in PI_STATS]).astype(jnp.float32)
        if c.ring:  # the round's statistics into the learners' ring (row = the number of the learner program's call)
            out["ring"] = cL["ring"].at[cL["n"] % c.log_every].set(row)
            out["n"] = cL["n"] + 1
            st = {}
        # full (`--awl_persist 1`): the averaged policy, the round's statistics and the non-finite count ride behind the live
        # policy, so the host's one copy of a finished round serves the actor, the log line and the checkpoint
        return out, pack((sub["pi"], sub["avg"], row, sub["nonfinite"]) if full else sub["pi"]), st

    rep = P()
    return jax.shard_map(local, mesh=mesh, in_specs=(rep, P(None, "l"), rep, rep), out_specs=(rep, rep, rep), check_vma=False)


# ---------------------------------------------------------------- host timers and the role profile (xm campaign, TRACK-XSLAYOUT)
def host_line(name, cols, rows, skip):
    """One line of host times per iteration: median / mean ms of each column, without the first `skip` rows when enough follow."""
    a = np.asarray(rows[skip:] if len(rows) > skip + 50 else rows, np.float64).reshape(-1, len(cols)) * 1e3
    if not len(a):
        return f"[xsoma-host] {name}: no rows"
    return f"[xsoma-host] {name} ms per iteration (median/mean), n={len(a)}: " + " | ".join(f"{c} {np.median(a[:, j]):.2f}/{a[:, j].mean():.2f}" for j, c in enumerate(cols))


def role_profile(cfg, progs, cA, cL, heights, starts_shape, shard_s, rep_s, devA, devL, K):
    """XS_ROLE_PROF=K: time every program and hand-over of layout AL alone (the host waits after each), K iterations, then the
    actor's three programs as one chain. No training follows. Lines ROLE_PROF name median mean min (ms)."""
    T = {}
    ms = lambda t: 1e3 * (time.perf_counter() - t)  # noqa: E731

    def run_(name, fn, *a):
        t = time.perf_counter()
        out = fn(*a)
        T.setdefault(name + ".call", []).append(ms(t))
        jax.block_until_ready(out)
        T.setdefault(name, []).append(ms(t))
        return out

    def to_learners(starts, rep):
        sL = jax.make_array_from_single_device_arrays(starts_shape, shard_s, [jax.device_put(s, dv) for s, dv in zip(starts, devL)])
        rL = jax.make_array_from_single_device_arrays(rep.shape, rep_s, [jax.device_put(rep, dv) for dv in devL])
        return sL, rL

    def to_actor(pi):
        return progs["unpack"](jax.device_put(pi.addressable_shards[0].data, devA))

    for _ in range(-(-cfg.warmup_steps // cfg.env_steps)):
        cA, _ = progs["collect"](cA)
    jax.block_until_ready(cA)
    for _ in range(K):  # pass 1: every program and hand-over alone
        cA, _ = run_("collect", progs["collect"], cA)
        cA, _ = run_("wm", progs["wm"], cA)
        cA, starts, rep, _ = run_("message", progs["message"], cA)
        sL, rL = run_("to_learners", to_learners, starts, rep)
        cL, pi, _ = run_("learn", progs["learn"], cL, sL, rL, heights)
        cA = {**cA, "pi": run_("to_actor", to_actor, pi)}
    for _ in range(K):  # pass 2: the actor's programs and its hand-over started one after the other, one wait at the end
        t = time.perf_counter()
        cA, _ = progs["collect"](cA)
        t1 = ms(t)
        cA, _ = progs["wm"](cA)
        t2 = ms(t)
        cA, starts, rep, _ = progs["message"](cA)
        t3 = ms(t)
        sL, rL = to_learners(starts, rep)
        t4 = ms(t)
        jax.block_until_ready((cA, sL, rL))
        for k, v in (("chain.actor", ms(t)), ("chain.collect.call", t1), ("chain.wm.call", t2 - t1), ("chain.message.call", t3 - t2), ("chain.to_learners.call", t4 - t3)):
            T.setdefault(k, []).append(v)
        cL, pi, _ = run_("chain.learn", progs["learn"], cL, sL, rL, heights)
        cA = {**cA, "pi": run_("chain.to_actor", to_actor, pi)}
    cA, starts, rep, _ = progs["message"](cA)  # a fresh message for the first round of pass 3 (the last one is used up)
    sL, rL = to_learners(starts, rep)
    jax.block_until_ready((cA, sL, rL))
    for _ in range(K):  # pass 3: the learners' round started while the actor's chain runs (both cards busy), one wait at the end
        t = time.perf_counter()
        cL, pi, _ = progs["learn"](cL, sL, rL, heights)
        t1 = ms(t)
        cA, _ = progs["collect"](cA)
        cA, _ = progs["wm"](cA)
        cA, starts, rep, _ = progs["message"](cA)
        sL, rL = to_learners(starts, rep)
        t2 = ms(t)
        jax.block_until_ready((cA, sL, rL))
        t3 = ms(t)
        jax.block_until_ready((cL, pi))
        for k, v in (("both.learn.call", t1), ("both.actor.calls", t2 - t1), ("both.actor.done", t3), ("both.all.done", ms(t))):
            T.setdefault(k, []).append(v)
        cA = {**cA, "pi": run_("both.to_actor", to_actor, pi)}
    print(f"ROLE_PROF_HEAD layout AL, {len(devL)} learner(s), K={K}, flags fast={cfg.fast} lite={cfg.lite} ring={cfg.ring} flat={cfg.flat} unroll={cfg.imag_unroll} "
          f"remat={cfg.imag_remat} pi_batch={cfg.pi_batch} envs={cfg.num_envs}", flush=True)  # fmt: skip
    for k, v in T.items():
        v = np.asarray(v[min(5, len(v) // 4):])  # the first calls carry start-up effects
        print(f"ROLE_PROF {k} {np.median(v):.2f} {v.mean():.2f} {v.min():.2f}", flush=True)


# ---------------------------------------------------------------- layout AWL (xm campaign, TRACK-XSLAYOUT)
# GPU 0 = actor (policy, simulator, record), GPU 1 = world-model card (replay buffer, normalizers, the world-model fits, the
# learners' message), GPU 2.. = learners (learner_program, one round of L x pi_grads updates every `learn_every` iterations).
# Three host threads form a pipeline: the actor never waits for the learners (it takes the newest finished policy), the
# world-model card takes every record in order (so an iteration is still one step of all envs and wm_batches fits), and the
# learners take every message in order (so an iteration has exactly L x pi_grads / learn_every updates). Bounded queues give
# back-pressure. Every program that is called per iteration returns only its donated state: the record, the starts and the
# packed world model are buffers INSIDE the state, and the host copies them to the next card from there (no live output arrays,
# see xm1/launch/SHARED_FINDINGS.md: live outputs move buffer addresses and CUDA graphs are captured again).
W_KEYS = ("buf", "wm", "wm_b", "opt_wm", "key", "it", "env_steps", "wm_ema", "wm_ok", "ring")  # the world-model card's state


def actor_collect(xs: XSoma):
    """Layout AWL, GPU 0: `env_steps` steps of all envs without the replay buffer (train.XSoma.collect_step up to its ingest).
    The steps' records (env_steps, num_envs, D) and the penalty scale behind them go into the state's float32 vector "rec"."""
    c = xs.cfg

    def step(carry, key):
        s = carry["env"]
        noisy = (jnp.arange(c.num_envs) * c.det_share) % 1.0 >= c.det_share  # every 1 / det_share-th env acts without noise
        a = nets.pi_apply(carry["pi"], s.obs) + jnp.where(noisy, c.action_noise, 0.0)[:, None] * jax.random.normal(key, (c.num_envs, xs.J))
        s1, tr = xs.sim.step(s, a)
        rec, stats = xs.record(s, s1, tr)
        flat = rb.sanitize(rb.flatten(rec))
        flat["ok"] = flat["ok"] * (1 - tr.diverged.astype(jnp.float32))  # a physics failure is not a valid transition
        stats = {**stats, "nonfinite_env": 1 - flat["ok"].mean()}
        return {**carry, "env": s1}, (flat, stats)

    def collect(carry):
        key, k_c = jax.random.split(carry["key"])
        carry, (flat, st) = jax.lax.scan(step, {**carry, "key": key}, jax.random.split(k_c, c.env_steps))
        summed = ("done", "terminated", "len_sum", "rew_sums", "pushes", "diverged")
        it = carry["it"]
        rows = jnp.concatenate([x.reshape(x.shape[:2] + (-1,)).astype(jnp.float32) for x in jax.tree.leaves(flat)], -1)
        rec = jnp.concatenate([rows.ravel(), jnp.ravel(carry["env"].scale).astype(jnp.float32)])
        assert rec.shape == carry["rec"].shape, f"record vector {rec.shape}, the state's buffer {carry['rec'].shape}"
        return xs.ring_out("collect", {**carry, "it": it + 1, "rec": rec}, {k: (v.sum(0) if k in summed else v.mean(0)) for k, v in st.items()}, it)

    return collect


def w_programs(xs: XSoma, message, unpack_rec, unpack_scale, n_rows: int, sep: bool = False):
    """Layout AWL, GPU 1: the three programs of the world-model card. Each takes the card's state, the actor's record vector and
    the terrain heights, and returns only the state. `wmi_msg` leaves the learners' starts and the packed world model in the
    state's "starts" and "rep"."""
    c = xs.cfg

    def ingest(sub, vec, heights):
        rows = vec[:n_rows].reshape(c.env_steps, c.num_envs, -1)
        carry = {**sub, "env": _EnvView(_WorldView(heights), unpack_scale(vec[n_rows:]))}
        for e in range(c.env_steps):
            carry = xs.ingest(carry, unpack_rec(rows[e]))
        return carry

    def strip(carry):
        return {k: v for k, v in carry.items() if k != "env"}

    def wing(sub, vec, heights):  # a warm-up step: into the replay buffer and the normalizers only
        return strip(ingest(sub, vec, heights))

    def wmi(sub, vec, heights):  # an iteration without a message: ingest, the fits, the counters
        carry, _ = xs.wm_iter(ingest(sub, vec, heights))
        key, _ = jax.random.split(carry["key"])
        it = carry["it"]
        gated = ((it >= c.wm_only_iters) & ~carry["wm_ok"]).astype(jnp.float32)
        carry, _ = xs.ring_out("pi", {**carry, "key": key, "it": it + 1}, {"wm_gated": gated}, it)
        return strip(carry)

    def wmi_msg(sub, vec, heights):  # an iteration that ends with the learners' message
        carry, _ = xs.wm_iter(ingest(sub, vec, heights))
        carry, starts, rep, _ = message(carry)
        if sep:  # `--learn_every 0`: the message as outputs of their own, so the next program can start before it is copied
            return strip(carry), tuple(starts), rep
        return strip({**carry, "starts": tuple(starts), "rep": rep})

    return {"wing": wing, "wmi": wmi, "wmi_msg": wmi_msg}


def fence(devs, sizes, n=6):
    """`--awl_persist 1`: on every card of `devs`, n free holes of each byte size in `sizes`, each between two live buffers (the
    result: keep it). At every call XLA asks the device allocator for two buffers of the learners' program, a large temporary
    block and a small table of its results, and the allocator gives each the smallest free hole that fits. When another small
    buffer of the round (a message copy, a policy copy) leaves a hole in a new place, the next call lands elsewhere and XLA
    rewrites the program's whole CUDA graph: 3 to 4 ms of the host per round (MEASURED: xm1/results/raw/xsl18-lab1). With these
    holes every small buffer finds a hole of its own size, and the two buffers of the program keep their addresses."""
    live = []
    for d in devs:
        for nbytes in sizes:
            bufs = [jax.device_put(np.zeros((max(nbytes, 4) // 4,), np.float32), d) for _ in range(2 * n + 1)]
            jax.block_until_ready(bufs)
            live += bufs[0::2]  # the buffers between them are freed with the list
    return live


def run_awl(cfg, t_launch, lib_start_s=0.0):
    """Train with layout AWL for `minutes`: train.main's log, checkpoints and final evaluation, on L + 2 GPUs."""
    devs = jax.devices()
    ld = [int(x) for x in str(getattr(cfg, "awl_ldevs", "")).split(",") if x.strip() != ""]
    if ld:  # `--awl_ldevs`: the learners' cards by number. A learner may share its card with the actor (0) or the world model (1)
        assert len(set(ld)) == len(ld) and all(0 <= i < len(devs) for i in ld), f"--awl_ldevs {cfg.awl_ldevs}: each card once, of {len(devs)} GPUs"
        L = len(ld)
    else:
        L = cfg.learners or len(devs) - 2
        assert 1 <= L <= len(devs) - 2, f"layout AWL with {L} learners needs {L + 2} GPUs, found {len(devs)}"
    assert cfg.ring, "layout AWL needs --ring 1 (its programs return only their state)"
    G, K, R = max(cfg.pi_grads, 1), max(cfg.learn_every, 0), max(cfg.awl_rounds, 1)
    U = (1 if cfg.pi_mean else L * G) * R  # policy updates per message (R rounds one after the other)
    assert not (cfg.pi_mean and G > 1), "--pi_mean 1 takes one gradient per learner (--pi_grads 1)"
    devA, devW, devL = devs[0], devs[1], ([devs[i] for i in ld] if ld else devs[2 : L + 2])
    mesh = Mesh(np.array(devL), ("l",))
    rep_s, shard_s = NamedSharding(mesh, P()), NamedSharding(mesh, P(None, "l"))
    clock = time.perf_counter

    t_build = time.time()
    xs = XSoma(cfg)  # the simulator lives on the default device, GPU 0
    c0 = xs.init(jax.random.PRNGKey(cfg.seed))
    world, scale0 = c0["env"].world, c0["env"].scale
    lkeys = LEARNER_KEYS + (("critic", "critic_b", "opt_v") if cfg.critic else ())
    ring_L = {"ring": jnp.zeros((cfg.log_every, len(PI_STATS)), jnp.float32), "n": jnp.zeros((), jnp.int32)}
    cL = {**{k: c0[k] for k in lkeys}, "key": jax.random.fold_in(c0["key"], 7), **ring_L}
    if ld:  # a learner on the actor's card: fresh buffers from host copies, so that no donated state shares a buffer with another
        cL = jax.tree.map(np.asarray, cL)
    cL = jax.device_put(cL, rep_s)
    heights = jax.device_put(world.heights, rep_s)
    heightsW = jax.device_put(world.heights, devW)
    cW = jax.device_put({k: c0[k] for k in W_KEYS}, devW)
    buf_gib = sum(v.nbytes for v in jax.tree.leaves(c0["buf"])) / 2**30
    # the record of one env step, as the replay buffer holds it (half-precision leaves travel and are ingested as float32)
    rec_t = {k: jax.ShapeDtypeStruct(v.shape[2:], jnp.float32 if v.dtype == jnp.float16 else v.dtype) for k, v in c0["buf"].items() if k not in ("ptr", "size")}
    unpack_rec = make_unpack(rec_t)
    n_rows = cfg.env_steps * cfg.num_envs * sum(int(np.prod(v.shape)) for v in rec_t.values())
    scale_t = jax.ShapeDtypeStruct(scale0.shape, scale0.dtype)
    unpack_scale = make_unpack(scale_t)
    vec_len = n_rows + int(np.prod(scale0.shape))

    message = actor_message(xs, L, R, max(K, 1))
    view = {**cW, "env": _EnvView(_WorldView(heightsW), jax.device_put(scale0, devW))}  # what the message program reads
    _, starts_aval, rep_aval, _ = jax.eval_shape(message, view)
    st_aval = jax.eval_shape(xs.sample_starts, cW["buf"], cW["key"])
    unpack_starts = make_unpack({k: jax.ShapeDtypeStruct(st_aval[k].shape[1:], st_aval[k].dtype) for k in _start_keys(st_aval)})
    unpack_rep = make_unpack(jax.eval_shape(lambda cr: {"wm": cr["wm"], "wm_b": cr["wm_b"], "scale": cr["env"].scale, "active": cr["wm_ok"],
                                                       "first": cr["wm_ok"]}, view))  # fmt: skip
    unpack_pi = make_unpack(jax.eval_shape(lambda p: p, c0["pi"]))
    d = starts_aval[0].shape[-1]
    sep = K == 0 and not int(os.environ.get("XS_ROLE_PROF", "0"))  # the message as separate outputs and a copier thread
    if not sep:
        cW = {**cW, **jax.device_put({"starts": tuple(np.zeros(s.shape, np.float32) for s in starts_aval), "rep": np.zeros(rep_aval.shape, np.float32)}, devW)}
    cA = {"env": c0["env"]._replace(world=None), "pi": c0["pi"], "key": jax.random.fold_in(c0["key"], 11), "it": c0["it"],
          "ring": c0["ring"], "rec": jnp.zeros((vec_len,), jnp.float32)}  # fmt: skip
    jax.block_until_ready((cL, heights, heightsW, cW, cA))  # every copy is done before a program donates the state it came from
    del c0, view
    print(f"[xsoma] {cfg.terrain} x{cfg.terrain_scale} {cfg.foot} {cfg.preset}, {cfg.num_envs} envs, world-model input {xs.wm_in}, "
          f"buffer {buf_gib:.2f} GiB | layout AWL: actor {devA}, world model {devW}, learners {', '.join(str(x) for x in devL)}; {R} round(s) of "
          f"{U // R} policy update(s) " + (f"every {K} iteration(s)" if K else "per message, a message every iteration and the learners take the newest one") + f" ({G} gradient(s) of {cfg.pi_batch} rollouts per learner and round"
          + (", averaged into one update" if cfg.pi_mean else "") + f"), record vector {vec_len} floats", flush=True)  # fmt: skip

    starts_L = jax.ShapeDtypeStruct((R, L * G * cfg.pi_batch, d), jnp.float32, sharding=shard_s)
    rep_L = jax.ShapeDtypeStruct(rep_aval.shape, rep_aval.dtype, sharding=rep_s)
    pi_flat = jax.ShapeDtypeStruct((sum(x.size for x in jax.tree.leaves(cA["pi"])),), jnp.float32, sharding=SingleDeviceSharding(devA))
    vec_W = jax.ShapeDtypeStruct((vec_len,), jnp.float32, sharding=SingleDeviceSharding(devW))
    n_pi, pi_def, pi_spec = pi_flat.shape[0], jax.tree.structure(cA["pi"]), [(x.shape, x.size) for x in jax.tree.leaves(cA["pi"])]

    def host_tree(v):  # a packed policy on the host, as the tree that a checkpoint stores
        return jax.tree.unflatten(pi_def, [v[i - n : i].reshape(s) for (s, n), i in zip(pi_spec, np.cumsum([n for _, n in pi_spec]))])

    t_c = time.time()
    lowered = {"collect": jax.jit(no_world(actor_collect(xs)), donate_argnums=(0,)).lower(cA, world),
               "unpack": jax.jit(unpack_pi).lower(pi_flat),
               **{k: jax.jit(f, donate_argnums=(0,)).lower(cW, vec_W, heightsW) for k, f in w_programs(xs, message, unpack_rec, unpack_scale, n_rows, sep).items()},
               "learn": jax.jit(learner_program(xs, mesh, R, unpack_starts, unpack_rep), donate_argnums=(0, 1, 2)).lower(cL, starts_L, rep_L, heights)}  # fmt: skip
    persist = bool(getattr(cfg, "awl_persist", 0)) and sep  # `--awl_persist 1`: see Config
    pipe = bool(getattr(cfg, "awl_pipe", 0)) and sep  # `--awl_pipe 1`: see Config
    # `--first_calls parc` (TRACK XSLAYOUT): on the README clock the world-model card and the learner card stand idle during the
    # warm-up collection, and the learners' first call (the recording of its CUDA graph, 60 to 80 ms) sits between the first
    # message and the first update: the learner then runs about 17 updates behind for the whole run. With the flag both cards
    # make the first call of every program of theirs during the warm-up, on copies of their states and zero inputs. Every
    # result is dropped, the training itself is unchanged. Three L40S cards, 4 seeds each: 1.69 -> 1.55 s (best3 with the fits of
    # XSOMA_14), 1.90 -> 1.78 s (the older best3).
    parallel = cfg.first_calls == "parc"
    assert not parallel or (persist and not cfg.prime and not cfg.warm_learn and cfg.physics == "nabla" and not set(devL) & {devA, devW}), \
        "--first_calls parc needs --prime 0 --warm_learn 0 --learn_every 0 --awl_persist 1 --physics nabla and own cards for the learners"
    if persist:
        # the packed result of a round: live policy | averaged policy | PI_STATS | non-finite count
        learner, pi_L = learner_program(xs, mesh, R, unpack_starts, unpack_rep, full=True), jax.ShapeDtypeStruct((2 * n_pi + len(PI_STATS) + 1,), jnp.float32, sharding=rep_s)
        # the learners read the message out of the holders (not donated) and write the packed policy into the donated last one
        lowered["learn"] = jax.jit(lambda cL, sL, rL, h, pi_old: learner(cL, sL, rL, h), donate_argnums=(0, 4), keep_unused=True).lower(cL, starts_L, rep_L, heights, pi_L)
        keep = lambda holder, new: jnp.copy(new)  # noqa: E731  (the result takes the donated holder's buffer)
        # ONE result per small program: a program with several results asks the allocator for a table of them at every call
        lowered["holdS"] = jax.jit(keep, donate_argnums=(0,), keep_unused=True, out_shardings=shard_s).lower(starts_L, starts_L)
        lowered["holdR"] = jax.jit(keep, donate_argnums=(0,), keep_unused=True, out_shardings=rep_s).lower(rep_L, rep_L)
        if pipe:  # two rounds overlap: each of the two program copies keeps its own temporary block, a holder per round keeps the policy
            lowered["learn2"] = jax.jit(lambda cL, sL, rL, h, pi_old: learner(cL, sL, rL, h), donate_argnums=(0, 4), keep_unused=True).lower(cL, starts_L, rep_L, heights, pi_L)
            lowered["snap"] = jax.jit(keep, donate_argnums=(0,), keep_unused=True, out_shardings=rep_s).lower(pi_L, pi_L)
    with ThreadPoolExecutor(len(lowered)) as ex:
        progs = dict(zip(lowered, ex.map(lambda low: low.compile(), lowered.values())))
    print(f"[xsoma] build {t_c - t_build:.0f} s, compile {time.time() - t_c:.0f} s, start-up {time.time() - t_launch:.0f} s since launch", flush=True)

    def collect(cA):  # one actor step: the state, and the record vector copied to the world-model card (ready before the return)
        cA, _ = progs["collect"](cA, world)
        vW = jax.device_put(cA["rec"], devW)
        vW.block_until_ready()  # the next collection donates the state that holds the source
        return cA, vW

    def to_learners(cW, st=None, rp=None, wait=True):  # the message (out of the world-model card's state, or given), copied to the learner cards (ready before the return)
        st, rp = (cW["starts"], cW["rep"]) if st is None else (st, rp)
        sL = jax.make_array_from_single_device_arrays(starts_L.shape, shard_s, [jax.device_put(s, dv) for s, dv in zip(st, devL)])
        rL = jax.make_array_from_single_device_arrays(rep_L.shape, rep_s, [jax.device_put(rp, dv) for dv in devL])
        if wait:
            jax.block_until_ready((sL, rL))
        return sL, rL

    def to_actor(pi):  # the packed policy from a learner card, or from the host
        return progs["unpack"](jax.device_put(pi if isinstance(pi, np.ndarray) else pi.addressable_shards[0].data, devA))

    warm = -(-cfg.warmup_steps // cfg.env_steps)
    prof = int(os.environ.get("XS_ROLE_PROF", "0"))
    if prof:  # the role profile instead of training: every program and hand-over alone, the host waits after each
        T = {}
        ms = lambda t: 1e3 * (clock() - t)  # noqa: E731

        def run_(name, fn, *a):
            t = clock()
            out = fn(*a)
            T.setdefault(name + ".call", []).append(ms(t))
            jax.block_until_ready(out)
            T.setdefault(name, []).append(ms(t))
            return out

        for _ in range(warm):
            cA, vW = collect(cA)
            cW = progs["wing"](cW, vW, heightsW)
        jax.block_until_ready(cW)
        for _ in range(prof):
            cA, _ = run_("collect", progs["collect"], cA, world)
            vW = run_("to_w", jax.device_put, cA["rec"], devW)
            cW = run_("wmi", progs["wmi"], cW, vW, heightsW)
            cA, vW = run_("collect+to_w", collect, cA)
            cW = run_("wmi_msg", progs["wmi_msg"], cW, vW, heightsW)
            sL, rL = run_("to_learners", to_learners, cW)
            cL, pi, _ = run_("learn", progs["learn"], cL, sL, rL, heights)
            cA = {**cA, "pi": run_("to_actor", to_actor, pi)}
            cA, vW = collect(cA)
            cW = run_("wing", progs["wing"], cW, vW, heightsW)
        print(f"ROLE_PROF_HEAD layout AWL, {L} learner(s), K={prof}, flags fast={cfg.fast} ring={cfg.ring} flat={cfg.flat} unroll={cfg.imag_unroll} "
              f"pi_grads={G} learn_every={K} awl_rounds={R} pi_batch={cfg.pi_batch} envs={cfg.num_envs} kin={cfg.kin} muon={cfg.pi_muon} ahead={cfg.pi_ahead}", flush=True)  # fmt: skip
        for k, v in T.items():
            v = np.asarray(v[min(5, len(v) // 4):])  # the first calls carry start-up effects
            print(f"ROLE_PROF {k} {np.median(v):.2f} {v.mean():.2f} {v.min():.2f}", flush=True)
        return

    t_pre = clock()  # everything from here to the training clock is first calls (named in the line [xsoma-clock])
    if persist and not parallel:
        zS, zR = (lambda: jax.device_put(np.zeros(starts_L.shape, np.float32), shard_s)), (lambda: jax.device_put(np.zeros(rep_L.shape, np.float32), rep_s))
        hS, hR, pi_h = zS(), zR(), jax.device_put(np.zeros(pi_L.shape, np.float32), rep_s)
        t_warm = warm_learners(cfg, progs["learn"], cL, starts_L, rep_L, heights, shard_s, rep_s, jax.device_put(np.zeros(pi_L.shape, np.float32), rep_s))
        pi_s = [jax.device_put(np.zeros(pi_L.shape, np.float32), rep_s) for _ in range(2 * pipe)]  # `--awl_pipe 1`: a policy holder per round in flight
        if cfg.warm_learn:  # the small programs and the second copy once too, before the clock
            hS, hR = progs["holdS"](hS, zS()), progs["holdR"](hR, zR())
            if pipe:
                warm_learners(cfg, progs["learn2"], cL, starts_L, rep_L, heights, shard_s, rep_s, jax.device_put(np.zeros(pi_L.shape, np.float32), rep_s))
                pi_s = [progs["snap"](p, pi_h) for p in pi_s]
            jax.block_until_ready((hS, hR, pi_s))
    else:
        t_warm = warm_learners(cfg, progs["learn"], cL, starts_L, rep_L, heights, shard_s, rep_s)
    if cfg.warm_learn:
        print(f"[xsoma-host] --warm_learn 1: the first call of the learners' program took {t_warm:.2f} s before the training clock", flush=True)
    if cfg.prime > 0 and sep:  # `--prime N` in layout AWL (another clock: name the prime with every number): the warm-up and N iterations
        #                        of every program and hand-over before the training clock, then fresh states from the seed
        t_p = time.time()
        for _ in range(warm):
            cA, vW = collect(cA)
            cW = progs["wing"](cW, vW, heightsW)
        for i in range(cfg.prime):
            cA, vW = collect(cA)
            if i < cfg.prime // 2:
                cW = progs["wmi"](cW, vW, heightsW)
                continue
            cW, st, rp = progs["wmi_msg"](cW, vW, heightsW)
            sL, rL = to_learners(None, st, rp)
            if persist:
                hS, hR = progs["holdS"](hS, sL), progs["holdR"](hR, rL)
                cL, pi_h, _ = progs["learn2" if pipe and i % 2 else "learn"](cL, hS, hR, heights, pi_h)
                pi = np.asarray(pi_h.addressable_shards[0].data)[:n_pi]
            else:
                cL, pi, _ = progs["learn"](cL, sL, rL, heights)
            cA = {**cA, "pi": to_actor(pi)}
        jax.device_get((cW["ring"], cW["it"], cW["env_steps"], cA["ring"]))  # as a log line
        np.asarray(cL["ring"].addressable_shards[0].data)
        del cA, cW, cL, vW
        c0 = xs.init(jax.random.PRNGKey(cfg.seed))  # the start states again, as above
        cL = {**{k: c0[k] for k in lkeys}, "key": jax.random.fold_in(c0["key"], 7), **ring_L}
        cL = jax.device_put(jax.tree.map(np.asarray, cL) if ld else cL, rep_s)
        cW = jax.device_put({k: c0[k] for k in W_KEYS}, devW)
        cA = {"env": c0["env"]._replace(world=None), "pi": c0["pi"], "key": jax.random.fold_in(c0["key"], 11), "it": c0["it"],
              "ring": c0["ring"], "rec": jnp.zeros((vec_len,), jnp.float32)}  # fmt: skip
        jax.block_until_ready((cL, cW, cA))
        del c0
        print(f"[xsoma-host] --prime {cfg.prime}: {time.time() - t_p:.2f} s of first calls before the training clock", flush=True)
    if persist and not parallel:  # free holes for the small buffers of a round (see fence): the results' table of the learners' program, the message
        guards = fence(devL, (256, 512, 1024, 4 * int(np.prod(starts_L.shape)) // L, 4 * int(np.prod(rep_L.shape))))  # noqa: F841
    pre_s = lib_start_s + clock() - t_pre
    print(f"[xsoma-clock] pre_runtime_s={pre_s:.3f} before the training clock (warm_learn={cfg.warm_learn} prime={cfg.prime} persist={int(persist)} pipe={int(pipe)})", flush=True)
    stop, errors = threading.Event(), []
    first_ready = threading.Event()  # `--first_calls parc`: the learners' first calls are over (the copier holds the first message until then)
    cv, slot, n_msg = threading.Condition(), [None], [0]  # `--learn_every 0`: the newest message that the learners have not taken
    q_rec, q_msg, q_pi, q_alog, q_copy = queue.Queue(2), queue.Queue(2), queue.Queue(), queue.Queue(), queue.Queue(2)
    host_a, host_w, host_m, host_log = [], [], [], []

    def put(q, x):  # False: the run was stopped while the queue was full
        while not stop.is_set():
            try:
                q.put(x, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def get(q):
        while not stop.is_set():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                pass
        return STOP

    def guard(fn):
        def run_(*a):
            try:
                fn(*a)
            except Exception as e:  # noqa: BLE001  (raised again in the main thread)
                errors.append(e)
                stop.set()

        return run_

    def actor(cA):
        """GPU 0's thread: collect with the newest finished policy, hand the record to the world-model card."""
        for _ in range(warm):  # warm-up collection, as in train.main
            cA, vW = collect(cA)
            if not put(q_rec, ("warm", vW)):
                return
        i = 0
        while not stop.is_set():
            a0 = clock()
            pi = None
            while True:
                try:
                    pi = q_pi.get_nowait()
                except queue.Empty:
                    break
            if pi is not None:
                cA = {**cA, "pi": to_actor(pi)}
            a1 = clock()
            cA, vW = collect(cA)
            a2 = clock()
            if not put(q_rec, ("it", vW)):
                return
            a3 = clock()
            if (i + 1) % cfg.log_every == 0:
                q_alog.put(jax.device_get(cA["ring"]))
            host_a.append((a1 - a0, a2 - a1, a3 - a2, clock() - a3))
            i += 1

    def wm_card(cW):
        """GPU 1's thread: every record in order. Ingest, fit, and every K-th iteration (once the policy trains) the message."""
        if parallel:  # the first call of this card's three programs on a copy of its state and a zero record
            with jax.default_device(devW):
                cw = jax.tree.map(lambda x: jax.device_put(x, x.sharding, may_alias=False), cW)
                z = jax.device_put(np.zeros(vec_W.shape, np.float32), devW)
                jax.block_until_ready((cw, z))  # the live state is donated only after its copy is done
                for name in ("wing", "wmi"):
                    cw = progs[name](cw, z, heightsW)
                    jax.block_until_ready(cw)
                w_keep = progs["wmi_msg"](cw, z, heightsW)  # noqa: F841  (stays alive in this thread, never read)
                jax.block_until_ready(w_keep)
                del cw, z
        i = 0
        while True:
            w0 = clock()
            item = get(q_rec)
            if item is STOP:
                return
            w1 = clock()
            if item[0] == "warm":
                cW = progs["wing"](cW, item[1], heightsW)
                continue
            if i >= cfg.wm_only_iters and sep:  # a message every iteration, handed to the copier thread (no wait for the program)
                cW, st, rp = progs["wmi_msg"](cW, item[1], heightsW)
                w2 = w3 = clock()
                if not put(q_copy, (i, st, rp)):
                    return
                del st, rp
            elif i >= cfg.wm_only_iters and (K == 0 or (i + 1) % K == 0):
                cW = progs["wmi_msg"](cW, item[1], heightsW)
                w2 = clock()
                sL, rL = to_learners(cW)
                w3 = clock()
                if not put(q_msg, ("msg", sL, rL)):
                    return
            else:
                cW = progs["wmi"](cW, item[1], heightsW)
                w2 = w3 = clock()
            w4 = clock()
            if (i + 1) % cfg.log_every == 0:
                if not put(q_msg, ("log", jax.device_get((cW["ring"], cW["it"], cW["env_steps"])))):
                    return
                with cv:
                    cv.notify_all()
            host_w.append((w1 - w0, w2 - w1, w3 - w2, w4 - w3, clock() - w4))
            i += 1

    def copier():
        """`--learn_every 0`: waits for a message of the world-model card, coalesces queued messages before copying to the
        learner cards, and puts the newest one into the slot. The first message (carrying `first=True`) is never dropped."""
        while True:
            item = get(q_copy)
            if item is STOP:
                return
            if item[0] != cfg.wm_only_iters:
                while True:
                    try:
                        nxt = q_copy.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is STOP:
                        return
                    item = nxt
            i, st, rp = item
            while parallel and not first_ready.wait(0.05):  # the first message waits for the learners' first calls
                if stop.is_set():
                    return
            sL, rL = to_learners(None, st, rp, wait=not pipe)  # with a round always in flight the copier must not wait: its copy
            #   is ordered behind the learner cards' stream and is ready only when they have finished that round (with TRACK-XSOMA's
            #   XSOMA_20). Without the pipe it waits, so the learners never start a round on a message that is still on its way
            del item, st, rp
            with cv:
                slot[0] = ("msg", sL, rL)
                n_msg[0] += 1
                cv.notify_all()
            while i == cfg.wm_only_iters and slot[0] is not None and not stop.is_set():
                time.sleep(0.0005)  # the first message carries the `first` flag: it is never replaced

    def receive(q):
        while True:
            if errors:
                raise RuntimeError("a worker thread of layout AWL failed") from errors[0]
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                pass

    def receive0():  # `--learn_every 0`: a log item first, else the newest message
        while True:
            if errors:
                raise RuntimeError("a worker thread of layout AWL failed") from errors[0]
            try:
                return q_msg.get_nowait()
            except queue.Empty:
                pass
            with cv:
                if slot[0] is None:
                    cv.wait(0.02)
                m, slot[0] = slot[0], None
            if m is not None:
                return m

    gc.collect()
    gc.freeze()  # Python's generation-2 collections would otherwise stall the host
    logf = open(os.path.join(cfg.log_dir, "log.jsonl"), "a", buffering=1)
    t0 = time.time()  # the training clock: compilation is over, the warm-up counts
    threads = [threading.Thread(target=guard(actor), args=(cA,), daemon=True), threading.Thread(target=guard(wm_card), args=(cW,), daemon=True)]
    if sep:
        threads.append(threading.Thread(target=guard(copier), daemon=True))
    del cA, cW  # from here on only their threads hold (and touch) the states of GPU 0 and GPU 1
    for th in threads:
        th.start()
    if parallel:  # the main thread owns the learner card: the holders, then both copies of the round one after the other (two
        #           first captures at once on one card were slower) on a copy of the learners' state and zero inputs, then the fence
        try:
            zS = lambda: jax.device_put(np.zeros(starts_L.shape, np.float32), shard_s)  # noqa: E731
            zR = lambda: jax.device_put(np.zeros(rep_L.shape, np.float32), rep_s)  # noqa: E731
            zP = lambda: jax.device_put(np.zeros(pi_L.shape, np.float32), rep_s)  # noqa: E731
            hS, hR, pi_h = zS(), zR(), zP()
            pi_s = [zP() for _ in range(2 * pipe)]
            first_keep = []  # the dropped results stay alive, so no buffer of a real round takes their place
            for name in ("learn", "learn2")[: 1 + pipe]:
                with jax.default_device(devL[0]):
                    cw = jax.tree.map(lambda x: jax.device_put(x, x.sharding, may_alias=False), cL)
                    s, r, p = zS(), zR(), zP()
                    jax.block_until_ready((cw, s, r, p))
                    first_keep.append(progs[name](cw, s, r, heights, p))
                    del cw, s, r, p
                    jax.block_until_ready(first_keep[-1])
            hS, hR = progs["holdS"](hS, zS()), progs["holdR"](hR, zR())
            pi_s = [progs["snap"](p, pi_h) for p in pi_s]
            jax.block_until_ready((hS, hR, pi_s))
            guards = fence(devL, (256, 512, 1024, 4 * int(np.prod(starts_L.shape)) // L, 4 * int(np.prod(rep_L.shape))))  # noqa: F841
            first_ready.set()  # real messages are placed only after the holes exist
        except BaseException:
            stop.set()
            for th in threads:
                th.join()
            raise
    zeros = {k: 0.0 for k in PI_STATS}
    n_learn = n_logged = 0  # rounds started, rounds whose statistics are in a log line
    pend = None  # `--awl_pipe 1` without the holders: the policy of the round in flight
    vec, rows_h, writers = None, [], []  # `--awl_persist 1`: the newest finished round on the host, the statistics since the last log line, checkpoint writers
    last_ckpt, n_ckpt, prev_s, prev_env = 0.0, 0, 0.0, 0.0
    try:
        while True:
            m0 = clock()
            item = receive(q_msg) if K else receive0()
            m1 = clock()
            if item[0] == "msg":
                if persist:
                    hS, hR = progs["holdS"](hS, item[1]), progs["holdR"](hR, item[2])
                    j = n_learn % 2 if pipe else 0
                    cL, pi_h, _ = progs["learn2" if j else "learn"](cL, hS, hR, heights, pi_h)
                    if pipe:  # one round in flight: this round's policy goes into holder j, the round before it wrote the other holder
                        pi_s[j] = progs["snap"](pi_s[j], pi_h)
                    done = pi_h if not pipe else pi_s[1 - j] if n_learn else None
                    n_learn += 1
                    m2 = clock()
                    if done is not None:  # the copy to the host waits for that round. The actor gets a host array: a copy on the
                        #                   learner card would be one more buffer that changes its place from round to round
                        vec = np.asarray(done.addressable_shards[0].data)
                        q_pi.put(vec[:n_pi])
                        rows_h.append(vec[2 * n_pi : -1])
                    host_m.append((m1 - m0, m2 - m1, clock() - m2))
                    continue
                cL, pi, _ = progs["learn"](cL, item[1], item[2], heights)
                n_learn += 1
                m2 = clock()
                if pipe:  # one round in flight (TRACK-XSOMA, XSOMA_19): the actor gets each policy one round later
                    pi, pend = pend, pi
                if pi is not None:
                    jax.block_until_ready(pi)  # the actor takes only finished policies, so it never waits for a round
                    q_pi.put(pi)
                host_m.append((m1 - m0, m2 - m1, clock() - m2))
                continue
            ring_w, it, env_steps = item[1]
            ring_a = receive(q_alog)
            if vec is not None:  # `--awl_persist 1`: the finished rounds' host copies, no wait for the round in flight
                rows_l, rows_h, nonfin = rows_h, [], int(vec[-1])
            else:
                ring_l = np.asarray(cL["ring"].addressable_shards[0].data)
                rows_l = [ring_l[j % cfg.log_every] for j in range(max(n_logged, n_learn - cfg.log_every), n_learn)]
                nonfin = int(cL["nonfinite"])
            pst = dict(zip(PI_STATS, np.mean(rows_l, 0))) if rows_l else zeros
            n_logged = n_learn
            cs = [r["collect"] for r in ring_rows(xs, ring_a, ("collect",))]
            ws = [{**r["wm"], **r["pi"]} for r in ring_rows(xs, ring_w, ("wm", "pi"))]
            n_done = max(sum(float(x["done"]) for x in cs), 1.0)
            rew = np.sum([x["rew_sums"] for x in cs], 0) / n_done
            stats = {"ep_len": sum(float(x["len_sum"]) for x in cs) / n_done, "done": n_done,
                     "contact": sum(float(x["terminated"]) for x in cs) / n_done, **{f"rew_{k}": float(v) for k, v in zip(task.TERMS, rew)},
                     **{k: float(np.mean([x[k] for x in cs])) for k in ("reward", "scale", "avg_len", "term_geom", "nacon", "nonfinite_env")},
                     "diverged": sum(float(x["diverged"]) for x in cs),
                     **{k: float(np.mean([x[k] for x in ws])) for k in ws[0]}, **{k: float(v) for k, v in pst.items()}}  # fmt: skip
            train_s = time.time() - t0
            it, env_steps = int(it), float(env_steps)
            rec = {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "nonfinite": nonfin,
                   "pi_updates_done": n_learn * U, "lib_start_s": lib_start_s, "pre_runtime_s": pre_s, "train_s_plus_pre": train_s + pre_s, **stats}  # fmt: skip
            logf.write(json.dumps(rec) + "\n")
            print(f"it {it} | {train_s / 60:.2f} min | {env_steps / 1e6:.1f}M steps | len {stats['ep_len']:.0f} lin {stats['rew_tracking_lin_vel']:.3f} "
                  f"ang {stats['rew_tracking_ang_vel']:.3f} r {stats['reward']:.4f} s {stats['scale']:.3f} | wm {stats['wm']:.4f} e8 {stats['wm8']:.4f} | "
                  f"G {stats['G']:.3f} r_im {stats['r']:.4f} surv {stats['surv']:.3f} gn {stats['gn']:.2f} | {cfg.log_every / max(train_s - prev_s, 1e-9):.1f} it/s "
                  f"{(env_steps - prev_env) / max(train_s - prev_s, 1e-9) / 1e3:.0f}k steps/s | updates {n_learn * U}"
                  + (f" | gated wm {stats['wm_gated']:.2f} gn {stats['gn_gated']:.2f}" if stats["wm_gated"] or stats["gn_gated"] else "")
                  + (f" | diverged {stats['diverged']:.0f}" if stats["diverged"] else ""),
                  flush=True)  # fmt: skip
            prev_s, prev_env = train_s, env_steps
            if train_s - last_ckpt >= 60 * cfg.ckpt_minutes or train_s >= 60 * cfg.minutes:
                ck = (os.path.join(cfg.log_dir, "ckpt", f"{n_ckpt:04d}"), {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "lib_start_s": lib_start_s, "pre_runtime_s": pre_s, "train_s_plus_pre": train_s + pre_s})
                if vec is not None:  # the newest finished round, written beside the main thread
                    writers.append(threading.Thread(target=guard(lambda v=vec, ck=ck: save_ckpt(ck[0], host_tree(v[n_pi : 2 * n_pi]), host_tree(v[:n_pi]), ck[1]))))
                    writers[-1].start()
                else:
                    save_ckpt(ck[0], cL["avg"], cL["pi"], ck[1])
                last_ckpt, n_ckpt = train_s, n_ckpt + 1
            host_log.append((clock() - m1,))
            if train_s >= 60 * cfg.minutes:
                break
    finally:
        stop.set()  # both threads end after their current step (their queue calls give up once the flag is set)
        for th in threads + writers:
            th.join()
    if errors:  # a failed worker or checkpoint writer must not end as "done"
        raise RuntimeError("a worker or checkpoint writer of layout AWL failed") from errors[0]
    print(f"done: {it} iterations, {env_steps / 1e6:.1f}M env steps, {train_s / 60:.2f} min", flush=True)
    skip = cfg.wm_only_iters + 200  # the steady state with policy updates
    print(host_line("actor thread", ("new_pi", "collect", "put_rec", "log"), host_a, skip), flush=True)
    print(host_line("world-model thread", ("wait_rec", "program", "to_learners", "put_msg", "log"), host_w, skip), flush=True)
    print(host_line("main thread, per round", ("wait_msg", "learn", "ready"), host_m, 200 // max(K, 1)), flush=True)
    print(f"[xsoma-host] layout AWL: {n_learn} learner calls of {U} update(s) in {it} iterations = {n_learn * U / max(it - cfg.wm_only_iters, 1):.2f} updates per policy iteration"
          + (f", {n_msg[0]} messages made" if K == 0 else ""), flush=True)
    print(host_line("main thread, per log line", ("log",), host_log, 4), flush=True)
    diff = max(float(np.abs(np.asarray(s.data) - np.asarray(x.addressable_shards[0].data)).max())
               for x in jax.tree.leaves({k: cL[k] for k in ("pi", "avg", "opt_pi")}) for s in x.addressable_shards)  # fmt: skip
    if diff:
        print(f"[xsoma] warning: the learners' copies of the training state differ by up to {diff:.3g}", flush=True)
    if cfg.eval_n > 0:
        from . import evaluate

        del cL, progs, xs  # free the training state before the evaluation builds its own simulator
        gc.collect()
        evaluate.main([cfg.log_dir, "--n", str(cfg.eval_n), "--scale", str(cfg.eval_scale), "--sole_friction", str(cfg.eval_sole_friction),
                       "--preset", cfg.preset])  # fmt: skip


# ---------------------------------------------------------------- training
def run(cfg, t_launch, lib_start_s=0.0):
    """Train with layout AL for `minutes`: train.main's loop, log, checkpoints and final evaluation, on L + 1 GPUs."""
    if cfg.layout == "AWL":
        return run_awl(cfg, t_launch, lib_start_s)
    devs = jax.devices()
    L = cfg.learners or len(devs) - 1
    assert cfg.layout == "AL", f"unknown layout {cfg.layout!r} (1GPU | AL | AWL)"
    assert 1 <= L <= len(devs) - 1, f"layout AL with {L} learners needs {L + 1} GPUs, found {len(devs)}"
    G = max(cfg.pi_grads, 1)
    rounds = math.ceil(cfg.pi_updates / (1 if cfg.pi_mean else L * G))  # `--pi_mean 1`: one update per round
    devA, devL = devs[0], devs[1 : L + 1]
    mesh = Mesh(np.array(devL), ("l",))
    rep_s, shard_s = NamedSharding(mesh, P()), NamedSharding(mesh, P(None, "l"))

    t_build = time.time()
    xs = XSoma(cfg)  # the simulator lives on the default device, GPU 0
    cA = xs.init(jax.random.PRNGKey(cfg.seed))  # the actor's state: train.XSoma's carry; its policy is the one the actor acts with
    lkeys = LEARNER_KEYS + (("critic", "critic_b", "opt_v") if cfg.critic else ())
    ring_L = {"ring": jnp.zeros((cfg.log_every, len(PI_STATS)), jnp.float32), "n": jnp.zeros((), jnp.int32)} if cfg.ring else {}
    cL = jax.device_put({**{k: cA[k] for k in lkeys}, "key": jax.random.fold_in(cA["key"], 7), **ring_L}, rep_s)
    heights = jax.device_put(cA["env"].world.heights, rep_s)
    jax.block_until_ready((cL, heights))  # copied before the actor's first program takes over (donates) the state they come from
    print(f"[xsoma] {cfg.terrain} x{cfg.terrain_scale} {cfg.foot} {cfg.preset}, {cfg.num_envs} envs, world-model input {xs.wm_in}, "
          f"buffer {sum(v.nbytes for v in jax.tree.leaves(cA['buf'])) / 2**30:.2f} GiB | layout AL: actor {devA}, learners "
          f"{', '.join(str(d) for d in devL)}; {rounds} round(s) of {L * G} policy update(s) per iteration"
          + (f" ({G} gradients per learner and round)" if G > 1 else ""), flush=True)  # fmt: skip

    message = actor_message(xs, L, rounds)
    _, starts_aval, rep_aval, _ = jax.eval_shape(message, cA)
    st_aval = jax.eval_shape(xs.sample_starts, cA["buf"], cA["key"])
    unpack_starts = make_unpack({k: jax.ShapeDtypeStruct(st_aval[k].shape[1:], st_aval[k].dtype) for k in _start_keys(st_aval)})
    unpack_rep = make_unpack(jax.eval_shape(lambda cr: {"wm": cr["wm"], "wm_b": cr["wm_b"], "scale": cr["env"].scale, "active": cr["wm_ok"],
                                                       "first": cr["wm_ok"]}, cA))  # fmt: skip
    unpack_pi = make_unpack(jax.eval_shape(lambda p: p, cA["pi"]))
    d = starts_aval[0].shape[-1]
    starts_L = jax.ShapeDtypeStruct((rounds, L * G * cfg.pi_batch, d), jnp.float32, sharding=shard_s)
    rep_L = jax.ShapeDtypeStruct(rep_aval.shape, rep_aval.dtype, sharding=rep_s)
    pi_flat = jax.ShapeDtypeStruct((sum(x.size for x in jax.tree.leaves(cA["pi"])),), jnp.float32, sharding=SingleDeviceSharding(devA))
    t_c = time.time()  # lowered one after the other, compiled in parallel threads (as train.XSoma.compile_programs)
    lowered = {"collect": jax.jit(xs.collect_iter, donate_argnums=(0,)).lower(cA), "wm": jax.jit(xs.wm_iter, donate_argnums=(0,)).lower(cA),
               "message": jax.jit(message, donate_argnums=(0,)).lower(cA), "unpack": jax.jit(unpack_pi).lower(pi_flat),
               "learn": jax.jit(learner_program(xs, mesh, rounds, unpack_starts, unpack_rep), donate_argnums=(0, 1, 2)).lower(cL, starts_L, rep_L, heights)}  # fmt: skip
    wrap = {}
    if cfg.lite:  # train.lower_lite: the actor's programs without the state they only pass through
        lite, wrap = lower_lite(xs, cA, (("message", message),))
        lowered.update(lite)
    if cfg.wm_eval:
        lowered["wm_eval"] = jax.jit(lambda cr: xs.wm_eval(cr, jax.random.fold_in(cr["key"], 3))).lower(cA)
    with ThreadPoolExecutor(len(lowered)) as ex:
        progs = dict(zip(lowered, ex.map(lambda low: low.compile(), lowered.values())))
    progs = {k: wrap[k](v) if k in wrap else v for k, v in progs.items()}
    print(f"[xsoma] build {t_c - t_build:.0f} s, compile {time.time() - t_c:.0f} s, start-up {time.time() - t_launch:.0f} s since launch", flush=True)

    if int(os.environ.get("XS_ROLE_PROF", "0")):  # the role profile instead of training
        return role_profile(cfg, progs, cA, cL, heights, starts_L.shape, shard_s, rep_s, devA, devL, int(os.environ["XS_ROLE_PROF"]))

    t_pre = time.perf_counter()
    t_warm = warm_learners(cfg, progs["learn"], cL, starts_L, rep_L, heights, shard_s, rep_s)
    if cfg.warm_learn:
        print(f"[xsoma-host] --warm_learn 1: the first call of the learners' program took {t_warm:.2f} s before the training clock", flush=True)
    q_pi, q_msg = queue.Queue(), queue.Queue()  # main thread -> actor: policies; actor -> main thread: messages and statistics
    host_a, host_m, host_log = [], [], []  # host seconds per iteration: the actor's thread, the main thread, the main thread's log work
    clock = time.perf_counter

    def actor(cA):
        """The actor's thread: iteration i collects with the policy of the learners' round i - 1 (iterations 0 and 1: the initial
        one), then sends its message; every log_every iterations it adds its statistics, fetched to the host."""
        try:
            for _ in range(-(-cfg.warmup_steps // cfg.env_steps)):  # warm-up collection, as in train.main
                cA, _ = progs["collect"](cA)
            stats, i = [], 0
            while True:
                c0 = c1 = clock()
                if i >= 2:
                    pi = q_pi.get()
                    c1 = clock()
                    if pi is STOP:
                        return
                    if pi is not None:  # None: no round ran (world-model-only iterations), the policy is unchanged
                        cA = {**cA, "pi": progs["unpack"](jax.device_put(pi.addressable_shards[0].data, devA))}
                c2 = clock()
                cA, cs = progs["collect"](cA)
                c3 = clock()
                cA, ws = progs["wm"](cA)
                c4 = clock()
                cA, starts, rep, ms = progs["message"](cA)
                c5 = clock()
                sL = jax.make_array_from_single_device_arrays(starts_L.shape, shard_s, [jax.device_put(s, dv) for s, dv in zip(starts, devL)])
                rL = jax.make_array_from_single_device_arrays(rep.shape, rep_s, [jax.device_put(rep, dv) for dv in devL])
                c6 = clock()
                if not cfg.ring:
                    stats.append((cs, {**ws, **ms}))
                log = None
                if (i + 1) % cfg.log_every == 0:
                    log = jax.device_get((cA["ring"] if cfg.ring else stats, progs["wm_eval"](cA) if cfg.wm_eval else {}, cA["it"], cA["env_steps"]))
                    stats = []
                q_msg.put((sL, rL, log))
                host_a.append((c1 - c0, c2 - c1, c3 - c2, c4 - c3, c5 - c4, c6 - c5, clock() - c6))
                i += 1
        except Exception as e:  # noqa: BLE001  (raised again in the main thread)
            q_msg.put(e)

    def receive():
        msg = q_msg.get()
        if isinstance(msg, Exception):
            raise RuntimeError("the actor's thread failed") from msg
        return msg

    gc.collect()
    gc.freeze()  # Python's generation-2 collections would otherwise stall the host
    logf = open(os.path.join(cfg.log_dir, "log.jsonl"), "a", buffering=1)
    pre_s = lib_start_s + time.perf_counter() - t_pre
    t0 = time.time()  # the training clock: compilation is over, the warm-up counts
    thread = threading.Thread(target=actor, args=(cA,), daemon=True)
    thread.start()
    del cA  # from here on only the actor's thread holds (and touches) GPU 0's state
    sL, rL, _ = receive()  # actor iteration 0
    zeros = {k: 0.0 for k in PI_STATS}
    lstats, i = [zeros], 1  # the learners' statistics per iteration (iteration 0 has no round)
    n_learn = 0  # calls of the learners' program (`--ring 1`: its statistics are in row n_learn % log_every of the learners' ring)
    last_ckpt, n_ckpt, prev_s, prev_env = 0.0, 0, 0.0, 0.0
    while True:
        m0 = clock()
        if i - 1 >= cfg.wm_only_iters:  # round i, on the message of actor iteration i - 1 (whose counter is i - 1)
            cL, pi, st = progs["learn"](cL, sL, rL, heights)
            lstats.append(n_learn % cfg.log_every if cfg.ring else st)
            n_learn += 1
            q_pi.put(pi)  # for actor iteration i + 1
        else:
            lstats.append(zeros)
            q_pi.put(None)
        m1 = clock()
        sL, rL, log = receive()  # actor iteration i
        m2 = clock()
        host_m.append((m1 - m0, m2 - m1))
        i += 1
        if log is None:
            continue
        actor_stats, ev, it, env_steps = log
        if cfg.ring:  # the same values from the actor's and the learners' rings
            rows, ring_l = ring_rows(xs, actor_stats), np.asarray(cL["ring"].addressable_shards[0].data)
            cs = [r["collect"] for r in rows]
            ls = [{**r["wm"], **r["pi"], **(p if isinstance(p, dict) else dict(zip(PI_STATS, ring_l[p])))} for r, p in zip(rows, lstats)]
        else:
            cs = [s[0] for s in actor_stats]
            ls = [{**s[1], **p} for s, p in zip(actor_stats, jax.device_get(lstats))]
        lstats = []
        # from here as in train.main
        n_done = max(sum(float(x["done"]) for x in cs), 1.0)
        rew = np.sum([x["rew_sums"] for x in cs], 0) / n_done
        stats = {"ep_len": sum(float(x["len_sum"]) for x in cs) / n_done, "done": n_done,
                 "contact": sum(float(x["terminated"]) for x in cs) / n_done, **{f"rew_{k}": float(v) for k, v in zip(task.TERMS, rew)},
                 **{k: float(np.mean([x[k] for x in cs])) for k in ("reward", "scale", "avg_len", "term_geom", "nacon", "nonfinite_env")},
                 "diverged": sum(float(x["diverged"]) for x in cs),
                 **{k: float(np.mean([x[k] for x in ls])) for k in ls[0]}, **{k: float(v) for k, v in ev.items()}}  # fmt: skip
        train_s = time.time() - t0
        it, env_steps = int(it), float(env_steps)
        rec = {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "nonfinite": int(cL["nonfinite"]), **stats}
        logf.write(json.dumps(rec) + "\n")
        print(f"it {it} | {train_s / 60:.2f} min | {env_steps / 1e6:.1f}M steps | len {stats['ep_len']:.0f} lin {stats['rew_tracking_lin_vel']:.3f} "
              f"ang {stats['rew_tracking_ang_vel']:.3f} r {stats['reward']:.4f} s {stats['scale']:.3f} | wm {stats['wm']:.4f} e8 {stats['wm8']:.4f} | "
              f"G {stats['G']:.3f} r_im {stats['r']:.4f} surv {stats['surv']:.3f} gn {stats['gn']:.2f} | {cfg.log_every / max(train_s - prev_s, 1e-9):.1f} it/s "
              f"{(env_steps - prev_env) / max(train_s - prev_s, 1e-9) / 1e3:.0f}k steps/s"
              + (f" | h_err {stats['h_err8'] * 100:.1f}/{stats['h_errK'] * 100:.1f} cm term env {stats['term_env']:.3f} wm {stats['term_wm']:.3f}" if cfg.wm_eval else "")
              + (f" | gated wm {stats['wm_gated']:.2f} gn {stats['gn_gated']:.2f}" if stats["wm_gated"] or stats["gn_gated"] else "")
              + (f" | diverged {stats['diverged']:.0f}" if stats["diverged"] else ""),
              flush=True)  # fmt: skip
        prev_s, prev_env = train_s, env_steps
        if train_s - last_ckpt >= 60 * cfg.ckpt_minutes or train_s >= 60 * cfg.minutes:
            save_ckpt(os.path.join(cfg.log_dir, "ckpt", f"{n_ckpt:04d}"), cL["avg"], cL["pi"],
                      {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "lib_start_s": lib_start_s, "pre_runtime_s": pre_s, "train_s_plus_pre": train_s + pre_s})  # fmt: skip
            last_ckpt, n_ckpt = train_s, n_ckpt + 1
        host_log.append((clock() - m2,))
        if train_s >= 60 * cfg.minutes:
            break
    q_pi.put(STOP)
    thread.join()  # the actor finishes its iteration before the evaluation uses GPU 0
    print(f"done: {it} iterations, {env_steps / 1e6:.1f}M env steps, {train_s / 60:.2f} min", flush=True)
    skip = cfg.wm_only_iters + 200  # the steady state with policy updates
    print(host_line("actor thread", ("wait_pi", "put_pi", "collect", "wm", "message", "put_msg", "log"), host_a, skip), flush=True)
    print(host_line("main thread", ("learn", "wait_actor"), host_m, skip), flush=True)
    print(host_line("main thread, per log line", ("log",), host_log, 4), flush=True)
    diff = max(float(np.abs(np.asarray(s.data) - np.asarray(x.addressable_shards[0].data)).max())
               for x in jax.tree.leaves({k: cL[k] for k in ("pi", "avg", "opt_pi")}) for s in x.addressable_shards)  # fmt: skip
    if diff:
        print(f"[xsoma] warning: the learners' copies of the training state differ by up to {diff:.3g}", flush=True)
    if cfg.eval_n > 0:
        from . import evaluate

        del cL, progs, xs  # free the training state before the evaluation builds its own simulator
        gc.collect()
        evaluate.main([cfg.log_dir, "--n", str(cfg.eval_n), "--scale", str(cfg.eval_scale), "--sole_friction", str(cfg.eval_sole_friction),
                       "--preset", cfg.preset])  # fmt: skip

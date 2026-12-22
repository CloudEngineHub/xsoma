"""XSoma training: a world model of the robot and a policy trained by backpropagation through imagined rollouts in it, on
Holosoma's G1 velocity-tracking task.

One iteration:
  1. collect `env_steps` steps of all envs into a replay buffer (sim.Sim). The policy acts with Gaussian noise added, except in
     a share `det_share` of the envs, which act without noise;
  2. fit the world model `wm_batches` times on `wm_window`-step windows of real transitions. It predicts a window open loop:
     from the window's first state only, fed with the PD targets that were applied;
  3. update the policy `pi_updates` times: from replayed states, roll the policy out `horizon` steps in the world model and
     ascend the discounted sum of Holosoma's rewards along it. Observations, rewards and terminations of the imagined states
     are the task's own functions (task.py) on forward kinematics and the exact terrain surface (sim.Sim.view_state), so the
     gradient flows through the world model, the policy and the reward alike. There is no critic.
The three parts are separate programs, compiled ahead of time and in parallel. Each takes the whole training state and updates it
in place (donated buffers). The host only starts them and fetches statistics every `log_every` iterations. Checkpoints record
the training time and the wall-clock time since launch.

The file holds `Config` (every option, also the command-line flags), `XSoma` (the simulator, the networks and the programs of
one iteration) and `main` (the loop with logging, checkpoints and the final evaluation).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import gc
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from . import buffer as rb
from . import nets, optim, task
from .sim import Sim, SimCfg, unflatten


@dataclasses.dataclass
class Config:
    """Every training option; each field is also a command-line flag of the same name. The defaults are the published ones."""

    # task and simulator (sim.SimCfg)
    num_envs: int = 4096
    terrain: str = "mix"  # mix: Holosoma's terrain_locomotion_mix | plane
    terrain_scale: float = 0.5  # Holosoma's terrain scale factor; 0.5 as in its MuJoCo Warp runs (1.0 trains too, see scene.py)
    foot: str = "capsules"  # capsules: Holosoma's MJCF soles | box: one box per sole
    preset: str = "fast_sac"  # Holosoma's reward and penalty-curriculum preset: fast_sac (g1_29dof_fast_sac) | ppo (g1_29dof);
    #                           they differ in the penalty curriculum and in the alive weight; the larger one (10, against 1)
    #                           makes a policy that looks 1 s ahead value not falling
    sole_friction: int = 1  # friction randomization reaches the soles (Holosoma's MuJoCo backends keep them at 0.8)
    random_start: int = 1  # episode counters start uniform in [0, 1000), so episodes end at different times (as Holosoma's PPO)
    stagger: int = 0  # 1: the episode after a fall times out at a step drawn from U{1..1000} (sim.SimCfg.stagger), so the time-outs
    #                   of the worlds stay spread over the cycle. 0: they come as one wave per 1001 iterations (MEASURED)
    push_stagger: int = 0  # 1: initialize push_t ~ U[0, push_at) on init and reset (sim.SimCfg.push_stagger)
    # schedule
    minutes: float = 15.0  # training time, start-up excluded
    env_steps: int = 1  # env steps of all envs per iteration
    buffer_steps: int = 200  # replay buffer length in env steps (x num_envs transitions)
    #                          xm campaign (TRACK-XSALGO, patch XSALGO_02, label ALGO): the recipe REC is
    #                          --pi_lr 2e-3 --pi_ema 0.95 --buffer_steps 100 --wm_only_iters 100. It passes the target after
    #                          about 385 iterations instead of 1077 at the same cost per iteration (4 runs against 4 on
    #                          H200 and on L40S), and holds its level over the published 15 minutes (4 seeds)
    warmup_steps: int = 32  # env steps collected before the first iteration
    wm_defer: int = 0  # 1 (with --kin 5): the weight and bias gradients of a world-model fit come from ONE product per layer
    #                    over all steps of the window (fast.deferred_grads, as in the policy update) in place of one per step
    first_calls: str = "off"  # parc (layout AWL on the README clock, --prime 0 --warm_learn 0): the world-model card and the learner
    #                           card make the first call of each of their programs beside the actor's warm-up collection, inside the
    #                           clock, on copies of their states and zero inputs, results dropped (see multi_gpu.run_awl)
    lib_start: int = 0  # 1: library start-up at the process start: one small matrix product per card, before the build, the compilation and the clock (see lib_start)
    prime: int = 0  # layout 1GPU (TRACK-XSOMA generation 11): N > 0 runs the warm-up and N iterations of the compiled programs
    #                 BEFORE the training clock on the first state, drops that state and starts the clock on a fresh state of the
    #                 same seed. The first calls of the programs (library handles, kernel modules, allocator growth) then lie
    #                 outside the clock, as in the sweep engine's workers. The algorithm and its start are unchanged. Use with
    #                 --flat 1. Name it with every number.
    wm_only_iters: int = 200  # first iterations, which fit only the world model (no policy updates); REC: 100
    # world model
    wm_hidden: str = "512,512,512"  # hidden layer widths
    wm_window: int = 8  # steps per training window; the model predicts them open loop
    wm_batches: int = 3  # gradient steps per iteration
    wm_batch: int = 2048  # windows per gradient step
    wm_lr: float = 4e-4
    wm_lr_end: float = 1.0  # the world-model rate falls linearly to wm_lr x wm_lr_end, from iteration wm_decay_at over wm_decay_len iterations (1.0 = off)
    wm_decay_at: int = 100
    wm_decay_len: int = 50
    wm_muon: int = 1  # Muon on the hidden weight matrices, Adam elsewhere (BlinkMimic's MuonAdam)
    wm_gate: float = 2.0  # skip an iteration's policy updates while the world-model loss exceeds wm_gate x its running average
    wm_eval: int = 1  # once per log interval, check the world model open loop on 32-step windows of real data
    # policy
    horizon: int = 48  # imagined steps per update (0.96 s)
    pi_batch: int = 2048  # imagined rollouts per update
    pi_updates: int = 2  # policy updates per iteration
    pi_lr: float = 3e-4  # xm campaign (TRACK-XSALGO, patch XSALGO_01, label ALGO): --pi_lr 2e-3 passes the target after about
    #                      640 iterations instead of 1070 at the same cost per iteration (4 runs against 4 on H200 and on L40S)
    pi_lr_end: float = 1.0  # TRACK-XSOMA generation 12 (ALGO): the policy rate falls linearly to pi_lr x pi_lr_end, from iteration pi_decay_at over pi_decay_len iterations (1.0 = off, the constant rate)
    pi_decay_at: int = 300
    pi_decay_len: int = 300
    pi_lr_warm: int = 0  # ALGO: the policy rate rises linearly over the first pi_lr_warm policy iterations after the start phase (0 = off). The first updates meet a young world model. The four-card recipe L1 needs it (x1.16 in seconds without it, sweep engine, 4 seeds)
    pi_clip: float = 1.0  # gradient-norm clip
    pi_gn_gate: float = 10.0  # skip an update whose gradient norm exceeds pi_gn_gate x the running average
    pi_ema: float = 0.995  # the evaluated policy is an exponential moving average of the trained one; REC: 0.95 (the
    #                        average of a fast-moving policy lags it: 0.995 spans 100 iterations, 0.95 spans 10)
    track_dense: float = 0.0  # ALGO: start weight of task.dense_tracking in the IMAGINED reward (the actor's loss only), it falls to
    #                           zero with the penalty curriculum; form best1: 0.3
    close_feet_st: float = 0.0  # ALGO: straight-through gradient weight for close_feet_xy in imagination (forward reward unchanged)
    close_feet_bw: float = 0.02  # sigmoid bandwidth (m) for close_feet_xy straight-through gradient
    close_feet_st_start: float = -1.0  # >=0: linearly ramp ST weight from this at cur_init to close_feet_st at cur_max
    pi_term_credit: float = -1.0  # -1 original, >=0 replace first-death continuation, -2 exact positive-continuation gate
    gamma: float = 0.99  # discount of the imagined return
    action_noise: float = 0.3  # std of the collected actions' Gaussian exploration noise
    action_noise_end: float = -1.0  # >=0: linearly decay action_noise to this value from action_noise_decay_at over action_noise_decay_len
    action_noise_decay_at: int = 0
    action_noise_decay_len: int = 0
    det_share: float = 0.5  # share of envs that collect without noise, spread over the terrain; when every collected action is
    #                         noisy, policies trained for about 45 minutes or more come to rely on the noise and fall without it
    cmd_fresh: float = 0.5  # share of imagined rollouts that start with a freshly drawn command
    term_tau: float = 0.02  # width (m) of the sigmoid that gives imagined terminations their gradient; their value stays exact
    # runtime
    imag_unroll: int = 4  # unrolling of the imagination loop (speed saturates at 4; compile time grows with it)
    imag_remat: str = "none"  # rematerialization of the imagination steps: none | dots | full (less memory, slower)
    mm_bf16: str = "imag"  # where matmuls output bf16, so their backward passes run on bf16 tensor cores: "" nowhere, "imag" in
    #                        imagination, "all" also in the world-model fits (collection and evaluation always output fp32)
    log_every: int = 50  # iterations per log line; the host waits for the GPU only here
    ckpt_minutes: float = 1.0  # minutes of training between checkpoints
    eval_n: int = 2048  # > 0: after training, evaluate every checkpoint with this many envs (evaluate.py) into <log_dir>/eval.jsonl
    eval_scale: float = 0.5  # evaluation terrain scale
    eval_sole_friction: int = 0  # 0: soles at friction 0.8 in evaluation, as in Holosoma's MuJoCo training
    seed: int = 0  # the terrain is drawn with seed 42 + seed, so seed 0 uses Holosoma's default terrain seed (42)
    log_dir: str = "runs/xsoma"
    jax_cache: str = "~/.cache/xsoma/jax"  # persistent compilation cache ("" for none): later runs load their programs
    xla_flags: str = "auto"  # extra XLA flags, comma-separated, set before JAX's backend starts ("auto": cuBLAS on Hopper/A100, Triton GEMM on Ada/sm_86)
    # several GPUs (multi_gpu.py)
    layout: str = "1GPU"  # 1GPU | AL: GPU 0 collects and fits the world model, the other GPUs update the policy | AWL (xm
    #                       campaign): GPU 0 collects, GPU 1 holds the replay buffer and fits the world model, the others update the policy
    learners: int = 0  # AL: the number of GPUs that update the policy; 0: every visible GPU but the first
    # xm campaign (TRACK-XSOMA); the defaults are the published behaviour
    fast: int = 0  # 1: the fast learner (fast.py): the same policy update with fewer, larger GPU kernels
    lite: int = 0  # 1: a program gets only the state it changes. The world-model and policy programs do not take the simulator
    #                state (MEASURED on an L40S: passing it through costs 2.3 ms per program call), collection does not take
    #                the constant World. The computations are the same.
    one_fetch: int = 0  # 1: the statistics of a log interval come to the host as one array (one transfer). MEASURED on an
    #                     L40S: fetching them one by one (about 20 device scalars per iteration) costs about 14 ms per iteration.
    ring: int = 0  # 1: every program writes its statistics of the iteration into a buffer inside the training state
    #                (log_every rows) and returns none. The host fetches the buffer once per log line. MEASURED on an L40S:
    #                the statistics arrays that the host keeps alive until the log line cost 14 ms per iteration. Same values.
    flat: int = 0  # 1: the policy program has no branch and no loop around its updates (plain sequences of GPU kernels, which
    #                XLA records into CUDA graphs). A skipped update is computed and discarded (select), and before
    #                wm_only_iters the host starts a small idle program instead. Same values. --imag_unroll 12 or 48 on top
    #                is faster again but compiles for 7 or 20 minutes (MEASURED on an L40S box). The loop around the
    #                world-model fits stays: without it the fits were slower (12.8 against 11.9 ms).
    fuse_iter: int = 0  # 1GPU + --ring 1 (MACH): 1 = fuse collect+wm+pi into one flat step program with pipelined host readout
    #                     and packed D2H checkpoint transfer; 2 = scan log_every steps inside one XLA chunk program + pipelined readout.
    # xm campaign (TRACK NN, label ALGO); the defaults are the published networks
    wm_norm: str = "ln"  # ln | rms: the normalization after every hidden layer of the world model (rms = RMSNorm, gain only)
    pi_norm: str = "ln"  # ln | rms | none: the normalization after the first policy layer
    pi_hidden: str = "512,256,128"  # hidden layer widths of the policy (xs-nn02)
    pi_sym: int = 0  # 1: the policy commutes with the left-right mirror of the robot, by weight ties (sym.py). Label ALGO.
    wm_sym: int = 0  # 1: the world model commutes with the left-right mirror of the robot, by weight ties + symmetric normalizers.
    pi_sym_until: int = 0  # with --pi_sym 1, layout 1GPU: N > 0 ties the policy only below iteration N. It learns both body sides from
    #                        every rollout early and is free later (the fully tied policy falls more often late in 15 min runs)
    # kin 5 = kin 4, and the world-model fits run on the lean rollout with the same kernel tail and the fast layer forms
    # kin 4 = kin 1 with the tail (integration, kinematics, terrain, reward, termination) as ONE own CUDA kernel per direction
    #         (tailk.py, tailgen.py, native/xtk.cpp; build with bash native/build_xtk.sh; not with --pi_grads above 1)
    # kin 3 and 4 are TRACK-XSOMA's later forms (patches XSOMA_05, XSOMA_06): 3 = the lean tail with JAX's own backward pass,
    # 4 = the tail as ONE own CUDA kernel per direction (tailgen.py, tailk.py, native/xtk.cpp, build with bash native/build_xtk.sh)
    lnk: int = 0  # 1 (with --fast 1 and --kin 1, 3, 4 or 5): every normalized layer of the imagined step (bias, LayerNorm or
    #               RMSNorm, activation and the cast to the next GEMM's type) is ONE own CUDA kernel per direction (lnk.py,
    #               the same library as --kin 4: bash native/build_xtk.sh). Same math, the fp32 sums run in another order.
    kin: int = 0  # 1 (with --fast 1): the lean imagined step (lean.py): packed state and features, integration, kinematics,
    #               terrain, reward and termination as one function that recomputes itself in the backward pass, kinematics
    #               in two segments from constant matrix products. Same algorithm (fp32 rounding order differs).
    #               2: the world-model fits use the same state layout, kinematics and terrain lookup as well (MEASURED on
    #               an L40S: no gain there, 12.0 against 11.7 ms for the three fits. Not yet measured on H200).
    pi_grads: int = 1  # layout AL (TRACK-XSLAYOUT): gradients per learner and round. G > 1: one learner takes G gradients of pi_batch
    #                    rollouts each from the same policy in ONE imagination program (G x pi_batch rollouts) and the learners apply
    #                    all L x G gradients one after another. That is the published update rule of the 3- and 4-GPU layouts (stale
    #                    gradients within a round) on fewer cards: 2 GPUs with G = 2 make the updates of the published 3-GPU layout.
    #                    An iteration has ceil(pi_updates / (L x G)) rounds. Label ALGO against the same card count.
    learn_every: int = 1  # layout AWL (TRACK-XSLAYOUT): the learners make one round of L x pi_grads updates every this many
    #                       iterations, so an iteration has L x pi_grads / learn_every policy updates. Label ALGO.
    pi_mean: int = 0  # layouts AL and AWL (TRACK-XSLAYOUT): 1: the learners average their gradients of a round into ONE update
    #                   (the one-GPU update rule on L x pi_batch rollouts, computed in parallel). With --pi_batch 2048 / L the
    #                   update is that of one GPU and the round is shorter. Label ALGO (fewer updates per iteration).
    pi_ahead: float = 0.0  # layouts AL and AWL (TRACK-XSLAYOUT): > 0: the j-th gradient of a round (j = 0 .. L x pi_grads - 1) is
    #                        taken at the policy moved j predicted Adam steps ahead (pi - pi_ahead * j * lr * m_hat / sqrt(v_hat), the
    #                        step Adam takes when the next gradient equals its first moment), so every gradient of the round is
    #                        taken near the policy it is applied to (weight prediction for delayed gradients). 1.0 = the full
    #                        predicted step. 0 = the published rule (all gradients of a round from the same policy). Label ALGO.
    njmax: int = 576  # constraint rows per world of the simulator (sim.SimCfg.njmax)
    nconmax: int = 96  # contacts per world of the simulator's contact pool (sim.SimCfg.nconmax)
    # xm campaign (TRACK-XSALGO, patch XSALGO_03, label ALGO); the default is the published recipe
    pi_muon: int = 0  # 1: Muon on the policy's hidden weight matrices (as the world model has it), Adam elsewhere
    # xm campaign (TRACK-XSLAYOUT patch XSLAYOUT_04 and the recipe fields of TRACK-XSALGO, merged by hand by TRACK-INTEGRATE generation 7); the defaults are the published recipe
    awl_persist: int = 0  # layout AWL with --learn_every 0 (MACH): 1: every buffer of the learners' program keeps its address from
    #                       call to call, so XLA starts the program's CUDA graph without rewriting it (0.4 ms of the host in place
    #                       of 3 to 4 ms with --flat 1 --imag_unroll 48, the one-graph form). How: the message is copied into
    #                       two holders by small programs that donate them, the packed policy is written into the buffer of the
    #                       last one, the actor's copy goes through the host, and free holes of the right sizes keep the small
    #                       buffers of a round away from the program's temporary block (multi_gpu.fence). Same numbers.
    #                       The averaged policy, the round's statistics and the non-finite count ride behind the packed policy,
    #                       so a log line and a checkpoint read the host copy of the newest FINISHED round and never wait for
    #                       the learner cards (before: 14 ms of the main thread per log line, 1.5 rounds lost).
    awl_pipe: int = 0  # layout AWL with --learn_every 0 (ALGO timing, with TRACK-XSOMA's XSOMA_19): 1: ONE round in flight. The host
    #                    starts the next round while the learner cards still work on the last one, so a round takes the card
    #                    time alone. The actor gets each policy one round later. With --awl_persist 1 two copies of the
    #                    learners' program take turns (each keeps its own temporary block) and two holders keep the policies.
    warm_learn: int = 0  # layouts AL and AWL (TRACK-XSLAYOUT): 1: the learners' program runs once on a copy of the learners' state
    #                      and an all-zero message (flag `active` 0, outputs dropped) BEFORE the training clock starts, so its
    #                      first-call cost (about 1 s on two H200 learner cards) is paid with the compilation. The training is
    #                      unchanged bit for bit. Label MACH, but say it with every number: it moves start-up cost out of the clock.
    pi_gloop: int = 0  # layouts AL and AWL (TRACK-XSLAYOUT): 1 with --pi_grads G > 1: a learner takes its G gradients as G separate
    #                    chains of ONE program instead of one batched (vmap) imagination. Same update rule as --pi_grads G. The
    #                    kernel tail (--kin 4, 5) works in this form, and the chains may run side by side inside XLA's CUDA graph.
    awl_ldevs: str = ""  # layout AWL (TRACK-XSLAYOUT): the learners' cards as device numbers, for example 2,3,0 = a third learner
    #                      beside the actor on card 0 (the order is the order of the gradients in a round). Empty: cards 2 .. L + 1.
    #                      Each card at most once (JAX refuses a mesh that names a device twice). Label ALGO (more gradients per round).
    awl_rounds: int = 1  # layout AWL (TRACK-XSLAYOUT): rounds of the learners per message. The message carries the starts of
    #                      awl_rounds rounds and the learners make them one after the other (sequential updates), so an iteration
    #                      has awl_rounds x L x pi_grads / learn_every policy updates. Label ALGO.
    pi_ema_warm: float = 0.0  # K > 0: the policy average uses the decay min(pi_ema, (1 + t) / (K + t)) after t accepted policy
    #                           updates (0: the fixed decay pi_ema from the first update on, the published average)
    pi_b1: float = 0.9  # Adam beta1 of the policy (published 0.9)
    pi_b2: float = 0.95  # Adam beta2 of the policy (published 0.95)
    pi_mom: float = 0.95  # momentum of Muon on the policy's hidden matrices (only with pi_muon 1)
    wm_mom: float = 0.95  # momentum of Muon on the world model's hidden matrices
    ns_steps: int = 5  # Muon Newton-Schulz iterations (5 = published; 3..4 faster)
    ns_polar: int = 0  # 1: Polar Express optimal per-step coefficients
    wm_huber: float = 0.0  # >0: pseudo-Huber delta in wm_loss (0 = MSE)
    wm_step_gamma: float = 1.0  # <1: geometric window discount emphasizing near-term WM accuracy (normalized to mean 1)
    wm_strapdown: int = 0  # 1: SO(3) body-frame world model (singularity-free ori6 & body-frame dp)
    pi_gam: float = 0.0  # >0: start actor discount in imagination, fading linearly back to gamma with the penalty curriculum (0 = gamma)
    pi_normuon: int = 0  # 1: NorMuon per-output-neuron RMS equalization on policy hidden matrices
    wm_normuon: int = 0  # 1: NorMuon per-output-neuron RMS equalization on world-model hidden matrices
    pi_gclip: float = 0.0  # >0: fast O(B) per-rollout cotangent norm clip multiplier in imagination
    pi_lr_cos: int = 0  # 1: cosine policy LR decay from pi_decay_at over pi_decay_len to pi_lr * pi_lr_end
    pi_ema_end: float = 0.0  # >0: linearly anneal EMA decay from pi_ema to pi_ema_end over pi_ema_ramp policy updates
    pi_ema_ramp: int = 0
    pi_wd: float = 0.0  # >0: decoupled weight decay on policy 2D weight matrices
    critic: int = 0  # 1: lightweight mirror-invariant HL-Gauss value bootstrap (zero inference cost)
    critic_hidden: str = "256,128"
    critic_lr: float = 3e-3
    critic_lam: float = 0.95
    critic_w: float = 1.0
    critic_steps: int = 2
    critic_sym: int = 1
    critic_v_min: float = -15.0
    critic_v_max: float = 50.0
    wm_b2: float = 0.999  # Adam beta2 of the world model's non-Muon leaves (published 0.999)
    phys_call: str = "mjx"  # mjx (reference) | thin (one direct MuJoCo Warp call per policy step, xsoma/thin.py): the same physics
    phys_fuse: int = 0  # thin: 1 = fused backward tree passes, 2 = also fused solver trips (9 instead of 12 launches per trip)
    nabla_mode: str = "analytic"  # NablaEngine heightfield contact rule: analytic (sample points) | native (prisms)
    nabla_cap_points: int = 3  # NablaEngine, mode analytic: sample points per capsule
    nabla_iters: int = 0  # >0: override Newton iterations for NablaEngine training collection only (0 = default 100)
    physics: str = "mjwarp"  # the physics of collection: mjwarp (MuJoCo Warp, the reference) | nabla (NablaEngine's generated CUDA,
    #                          sim.Sim._init_nabla; its heightfield contact rule differs, so this is another algorithm). The
    #                          evaluation always runs on MuJoCo Warp.
    # ---- opt-in sim2real knobs (all default 0 = zero overhead on headline benchmarks)
    sim2real: int = 0  # 1: hardware-ready preset (terrain_scale=1.0, delay 0-30 ms, speed_limit=1, w_action_jerk=-0.05, wider DR)
    delay_max_substeps: int = 0  # 0: stock {0, 1} policy steps; >0: substep-exact U{0..N} substeps (6 = 0..30 ms) + differentiable blend in BPTT
    speed_limit: int = 0  # 1: asymmetric DC motor torque-speed curve (rolls off motoring torque, keeps full braking torque)
    w_action_jerk: float = 0.0  # <0: 2nd-order action smoothness sum((a_t - 2 a_{t-1} + a_{t-2})^2) in imagination


# The world-model loss measures each state dimension's error in units of its typical one-step change, but never below these
# floors: position, rotation, linear and angular velocity (3 values each). The floors of q and qd are added in XSoma.__init__.
ERR_FLOOR = ((3, 3e-3), (3, 5e-3), (3, 2e-2), (3, 5e-2))


def widths(s: str):
    """Layer widths from a comma-separated string: "512,512,512" gives (512, 512, 512)."""
    return tuple(int(x) for x in s.split(","))


def patch_cross_node_jax_cache() -> bool:
    """Ignore per-node host/PCIe topology in JAX persistent cache keys so identical-GPU SLURM nodes share cache hits.

    Avoids calling jax.process_count() before backend setup (which can initialize PJRT/CUDA early before XLA env flags
    or device setup); checks multi-host launchers via environment variables instead.
    """
    if os.environ.get("XSOMA_CROSS_NODE_CACHE", "1") == "0":
        return False
    for env_k in ("JAX_PROCESS_COUNT", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        raw = os.environ.get(env_k, "")
        if raw.isdigit() and int(raw) > 1:
            return False
    try:
        from jax._src import cache_key

        if not getattr(cache_key._hash_accelerator_config, "_xsoma_patched", False):
            def _hash_devices_only(hash_obj, accelerators, *unused):
                return cache_key._hash_devices(hash_obj, accelerators)

            _hash_devices_only._xsoma_patched = True
            cache_key._hash_accelerator_config = _hash_devices_only
        return True
    except Exception:
        return False


def set_jax(cache_dir: str = ""):
    """Global JAX settings: bf16 matrix multiplications, cross-node cache key patch, and safe per-arch persistent cache."""
    jax.config.update("jax_default_matmul_precision", "bfloat16")
    patch_cross_node_jax_cache()
    # Never enable xla_gpu_kernel_cache_file (cross-arch/NVLink poisoning); keep per-fusion autotune cache only.
    os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "xla_gpu_per_fusion_autotune_cache_dir"
    if cache_dir:
        if cache_dir == "~/.cache/xsoma/jax" and os.environ.get("JAX_COMPILATION_CACHE_DIR"):
            cache_dir = os.environ["JAX_COMPILATION_CACHE_DIR"]
        arch = os.environ.get("XSOMA_GPU_ARCH_TAG", "")
        tag = os.environ.get("XSOMA_XLA_DESC_TAG", "")
        cd = os.path.expanduser(cache_dir)
        if cache_dir == "~/.cache/xsoma/jax" and arch and not cd.rstrip("/").endswith(arch):
            cd = cd.rstrip("/") + "_" + arch
        if tag and not cd.rstrip("/").endswith(tag):
            cd = cd.rstrip("/") + "_" + tag
        jax.config.update("jax_compilation_cache_dir", cd)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")


_WorldView = collections.namedtuple("_WorldView", "heights")
_EnvView = collections.namedtuple("_EnvView", "world scale")


def no_env(fn):
    """`fn(carry) -> (carry, ...)` reads of the simulator state only the terrain heights and the penalty scale. The returned
    function takes the carry without "env", and the heights and the scale as separate (not donated) arguments."""

    def run(sub, heights, scale):
        out = fn({**sub, "env": _EnvView(_WorldView(heights), scale)})
        return ({k: v for k, v in out[0].items() if k != "env"},) + tuple(out[1:])

    return run


def with_env(prog):
    """Call a compiled `no_env` program with a whole carry, as the host loop calls every program."""

    def call(carry):
        e = carry["env"]
        out = prog({k: v for k, v in carry.items() if k != "env"}, e.world.heights, e.scale)
        out[0]["env"] = e
        return out

    return call


def no_world(fn):
    """Collection without the constant World among its donated and returned state (`with_world` is the host side)."""

    def run(carry, world):
        out, st = fn({**carry, "env": carry["env"]._replace(world=world)})
        return {**out, "env": out["env"]._replace(world=None)}, st

    return run


def with_world(prog):
    def call(carry):
        e = carry["env"]
        out, st = prog({**carry, "env": e._replace(world=None)}, e.world)
        out["env"] = out["env"]._replace(world=e.world)
        return out, st

    return call


def lower_lite(xs, carry, extra=()):
    """The lowered programs of `--lite 1` and their host-side wrappers: collection, the world-model fits, and `extra`
    (name, fn) programs that do not change the simulator state (the policy updates, layout AL's message)."""
    env = carry["env"]
    sub = {k: v for k, v in carry.items() if k != "env"}
    lowered = {"collect": jax.jit(no_world(xs.collect_iter), donate_argnums=(0,)).lower({**carry, "env": env._replace(world=None)}, env.world)}
    wrap = {"collect": with_world}
    for name, fn in (("wm", xs.wm_iter),) + tuple(extra):
        lowered[name] = jax.jit(no_env(fn), donate_argnums=(0,)).lower(sub, env.world.heights, env.scale)
        wrap[name] = with_env
    return lowered, wrap


RING_W = 64  # `--ring 1`: float32 values per program and iteration in the statistics ring
RING_SLOT = {"collect": 0, "wm": 1, "pi": 2}  # the ring's slot of each program (layout AL: "pi" is the actor's message)


def ring_rows(xs, ring, names=("collect", "wm", "pi")):
    """The statistics that `--ring 1` programs wrote, from the fetched ring (log_every, slots, RING_W): one dict per iteration
    with each program's statistics tree under its name."""
    out = []
    for i in range(ring.shape[0]):
        row = {}
        for name in names:
            tdef, spec = xs.stat_spec[name]
            vals, j = [], 0
            for shape in spec:
                n = int(np.prod(shape))
                vals.append(ring[i, RING_SLOT[name], j : j + n].reshape(shape))
                j += n
            row[name] = jax.tree.unflatten(tdef, vals)
        out.append(row)
    return out


def target_q(a):
    """Joint position targets of the PD law for raw actions a (Holosoma: default pose + 0.25 a)."""
    return task.DEFAULT_Q + task.ACTION_SCALE * a


class XSoma:
    """The learner. All training state lives in one pytree, the `carry` (see `init`): the simulator state, the replay buffer,
    the policy and the world model with their optimizer states, counters and running statistics. Every compiled program takes
    the carry and returns the updated one."""

    def __init__(self, cfg: Config):
        self.cfg = c = cfg
        set_jax(c.jax_cache)
        dr_kw = dict(gain_scale=(0.85, 1.15), friction_range=(0.4, 1.25), mass_scale=(0.88, 1.15)) if c.sim2real else {}
        sim_iters = c.nabla_iters if (c.physics == "nabla" and c.nabla_iters > 0) else 100
        self.sim = Sim(SimCfg(num_envs=c.num_envs, terrain=c.terrain, terrain_scale=c.terrain_scale, foot=c.foot, preset=c.preset,
                              sole_friction=bool(c.sole_friction), random_start=bool(c.random_start), stagger=bool(c.stagger), seed=42 + c.seed, njmax=c.njmax, nconmax=c.nconmax,
                              iterations=sim_iters,
                              phys_call=c.phys_call, phys_fuse=c.phys_fuse, physics=c.physics, nabla_mode=c.nabla_mode, nabla_cap_points=c.nabla_cap_points,
                              delay_max_substeps=c.delay_max_substeps, speed_limit=c.speed_limit,
                              track_prev2=(c.delay_max_substeps > task.DECIMATION) or (c.w_action_jerk != 0.0),
                              push_stagger=c.push_stagger, **dr_kw))  # fmt: skip
        self.J = task.J
        self.sym = None  # the mirror maps of sym.py (--pi_sym 1), built in init
        self.stat_spec = {}  # `--ring 1`: the tree and the shapes of each program's statistics, noted when it is traced
        self.n_soles = len(self.sim.sole_radius)  # the number of sole collider points
        J = self.J
        # error floors of the world-model loss for every state dimension: ERR_FLOOR's four groups, then q and qd
        self.err_floor = np.concatenate([np.full((n,), v, np.float32) for n, v in ERR_FLOOR] + [np.full((J,), 3e-3, np.float32), np.full((J,), 5e-2, np.float32)])

    # ------------------------------------------------------------------ state
    def init(self, key):
        c, J = self.cfg, self.J
        ks = jax.random.split(key, 4)  # keys for the env, the policy, the world model and the training loop
        env = self.sim.init(ks[0])
        # the shapes of one step's record, found without running the step
        rec_t = jax.eval_shape(lambda s: self.record(s, *self.sim.step(s, jnp.zeros((c.num_envs, J))))[0], env)
        rec_t = rb.flatten({**rec_t, "ok": jax.ShapeDtypeStruct((c.num_envs,), jnp.float32)})
        self.xi_dim = rec_t["xi"].shape[-1]
        self.wm_in = (13 + 2 * J) + self.n_soles + J + self.xi_dim  # invariant state, sole clearances, PD error, dynamics context
        pi = nets.pi_init(ks[1], task.ACTOR_DIM, J, norm=c.pi_norm, hidden=widths(c.pi_hidden))
        if c.pi_sym_until and not (c.pi_sym and c.layout == "1GPU"):  # the multi-card learners pass no iteration: the tie would stay
            raise ValueError("--pi_sym_until needs --pi_sym 1 and --layout 1GPU")
        if c.pi_sym or c.wm_sym or (c.critic and c.critic_sym):  # the mirror tie: prove the maps once, then start from tied weights
            from . import sym

            if self.sym is None:
                self.sym = sym.build(self)
                sym.check(self, self.sym)
            if c.pi_sym:
                pi = sym.tie_init(pi, self.sym["pi"])
        # wm: network weights, wm_b: its normalizers; 12 + 2 J outputs: the changes of position, rotation, v, w (3 each), q, qd
        wm, wm_b = nets.wm_init(ks[2], self.wm_in, 12 + 2 * J, widths(c.wm_hidden), norm=c.wm_norm)
        if c.wm_sym:
            from . import sym

            wm = {"net": sym.tie_init(wm["net"], self.sym["wm"])}
        # Muon masks (Muon where True, Adam elsewhere): none for the policy, the hidden weight matrices for the world model
        self.pi_mask = nets.muon_mask(pi) if c.pi_muon else jax.tree.map(lambda _: False, pi)
        self.wm_mask = {"net": nets.muon_mask(wm["net"]) if c.wm_muon else jax.tree.map(lambda _: False, wm["net"])}
        # avg: the averaged policy that gets evaluated; wm_ema, gn_ema: the running averages behind the two gates; wm_ok: the
        # world-model gate's verdict for the iteration; nonfinite: the number of non-finite policy gradients
        carry = {"env": env, "buf": rb.init(c.buffer_steps, {k: jnp.zeros(v.shape, v.dtype) for k, v in rec_t.items()}),
                 "pi": pi, "avg": jax.tree.map(jnp.copy, pi), "wm": wm, "wm_b": wm_b,
                 "opt_pi": optim.init(pi, self.pi_mask), "opt_wm": optim.init(wm, self.wm_mask),
                 "key": ks[3], "it": jnp.zeros((), jnp.int32), "env_steps": jnp.zeros((), jnp.float32), "nonfinite": jnp.zeros((), jnp.int32),
                 "wm_ema": jnp.zeros((), jnp.float32), "gn_ema": jnp.zeros((), jnp.float32), "wm_ok": jnp.ones((), bool)}  # fmt: skip
        if c.critic:
            self.critic_in = 13 + 3 * J + 7  # 107: height, ori6, v_b, w_b, q-q0, 0.05*qd, a_last, cmd, cos/sin phase
            critic, critic_b = nets.critic_init(jax.random.fold_in(ks[2], 19), self.critic_in, hidden=widths(c.critic_hidden), norm="rms", v_min=c.critic_v_min, v_max=c.critic_v_max)
            if c.critic_sym:
                from . import sym

                critic = {"net": sym.tie_init(critic["net"], self.sym["critic"])}
            self.critic_mask = jax.tree.map(lambda _: False, critic)
            carry.update(critic=critic, critic_b=critic_b, opt_v=optim.init(critic, self.critic_mask))
        if c.ring:
            carry["ring"] = jnp.zeros((c.log_every, len(RING_SLOT), RING_W), jnp.float32)
        # make weakly typed scalars strongly typed, so that the carry has the same types going into and coming out of each program
        strong = lambda x: jnp.asarray(x, dtype=x.dtype) if isinstance(x, jax.Array) and x.weak_type else x  # noqa: E731
        return jax.tree.map(strong, carry)

    def ring_out(self, name, carry, stats, it):
        """The end of an iteration program. `--ring 1`: write the program's statistics into row `it` % log_every of the
        carry's ring and return none of them (the host reads the ring once per log line, see ring_rows)."""
        if not self.cfg.ring:
            return carry, stats
        leaves, tdef = jax.tree.flatten(stats)
        self.stat_spec[name] = (tdef, [x.shape for x in leaves])
        v = jnp.concatenate([jnp.ravel(x).astype(jnp.float32) for x in leaves])
        assert v.size <= RING_W, f"{name}: {v.size} statistics values, the ring holds {RING_W}"
        ring = carry["ring"].at[it % self.cfg.log_every, RING_SLOT[name], : v.size].set(v)
        return {**carry, "ring": ring}, {}

    # ------------------------------------------------------------------ collection
    def record(self, s, s1, tr):
        """One step's record for the replay buffer: the state the action was taken in with its task context (a start for
        imagination), the PD target and the state after the physics (one world-model transition), the dynamics context xi, and
        the done and termination flags and the reward."""
        rec = {"s_qpos": tr.qpos, "s_qvel": tr.qvel, "s1_qpos": tr.qpos1, "s1_qvel": tr.qvel1, "target": tr.target, "xi": self.sim.context(s),
               "a_last": s.a_last, "cmd": s.cmd, "phase": s.phase, "t": s.t, "freq": s.freq, "offset": s.offset, "delay": s.delay,
               "done": (tr.terminated | tr.truncated).astype(jnp.float32), "term": tr.terminated.astype(jnp.float32), "r": tr.reward}  # fmt: skip
        if s.a_prev2 is not None:
            rec["a_prev2"] = s.a_prev2
        return rec, tr.stats

    def ingest(self, carry, flat):
        """Add one step of all envs' transitions to the replay buffer and to the world model's normalizers."""
        rec, heights = rb.nest(flat), carry["env"].world.heights
        S0, S1 = unflatten(rec["s_qpos"], rec["s_qvel"]), unflatten(rec["s1_qpos"], rec["s1_qvel"])
        v0 = self.sim.view_state(S0, heights)
        wb, ok = carry["wm_b"], rec["ok"] > 0
        upd = lambda st, x: nets.rn_update(st, x, weights=ok)  # noqa: E731
        sd = bool(self.cfg.wm_strapdown)
        wm_b = {"in_norm": upd(wb["in_norm"], nets.wm_inputs(S0, v0.height, v0.soles, target_q(rec["target"]), rec["xi"], strapdown=sd)),
                "out_norm": upd(wb["out_norm"], nets.wm_targets(S0, S1, task.DT, strapdown=sd)), "inc_norm": upd(wb["inc_norm"], nets.increments(S0, S1, strapdown=sd))}  # fmt: skip
        if self.cfg.wm_sym:
            from . import sym

            wm_b = {"in_norm": sym.rn(wm_b["in_norm"], self.sym["wm_in"]), "out_norm": sym.rn(wm_b["out_norm"], self.sym["wm_out"]),
                    "inc_norm": sym.rn(wm_b["inc_norm"], self.sym["wm_out"])}  # fmt: skip
        return {**carry, "buf": rb.add(carry["buf"], flat), "wm_b": wm_b, "env_steps": carry["env_steps"] + self.cfg.num_envs}

    def action_noise_now(self, it):
        c = self.cfg
        if c.action_noise_end < 0.0 or c.action_noise_decay_len <= 0:
            return jnp.float32(c.action_noise)
        prog = jnp.clip((it - c.action_noise_decay_at).astype(jnp.float32) / max(c.action_noise_decay_len, 1), 0.0, 1.0)
        return jnp.float32(c.action_noise) + (jnp.float32(c.action_noise_end) - jnp.float32(c.action_noise)) * prog

    def collect_step(self, carry, key):
        c = self.cfg
        s = carry["env"]
        noisy = (jnp.arange(c.num_envs) * c.det_share) % 1.0 >= c.det_share  # every 1 / det_share-th env acts without noise
        a = nets.pi_apply(carry["pi"], s.obs) + jnp.where(noisy, self.action_noise_now(carry["it"]), 0.0)[:, None] * jax.random.normal(key, (c.num_envs, self.J))
        s1, tr = self.sim.step(s, a)
        rec, stats = self.record(s, s1, tr)
        flat = rb.sanitize(rb.flatten(rec))
        flat["ok"] = flat["ok"] * (1 - tr.diverged.astype(jnp.float32))  # a physics failure is not a valid transition
        stats = {**stats, "nonfinite_env": 1 - flat["ok"].mean()}
        return self.ingest({**carry, "env": s1}, flat), stats

    # ------------------------------------------------------------------ world model
    def wm_rollout(self, wm, wm_b, S, targets, xis, heights, unroll=True, taps=None):
        """Open-loop rollout of the world model from the state S, fed with a window's recorded PD targets and its own predictions.
        Returns the k predicted states, (B, k, ...) per state part."""

        if self.cfg.kin in (2, 5):
            from . import lean

            return lean.wm_rollout(self, wm, wm_b, S, targets, xis, heights, unroll, taps)

        def step(S, x):
            tgt, xi = x
            v = self.sim.view_state(S, heights)
            S1 = nets.wm_step(wm, wm_b, S, v.height, v.soles, target_q(tgt), xi, task.DT, out_bf16=self.cfg.mm_bf16 == "all", strapdown=bool(self.cfg.wm_strapdown))
            return S1, S1

        _, Ss = jax.lax.scan(step, S, (jnp.swapaxes(targets, 0, 1), jnp.swapaxes(xis, 0, 1)), unroll=unroll)
        return tuple(jnp.swapaxes(P, 0, 1) for P in Ss)

    def wm_loss(self, wm, wm_b, w, heights, taps=None):
        """World-model loss on windows w: the squared open-loop error of every state dimension (in units of its typical one-step
        change, at least its ERR_FLOOR), averaged over the dimensions and the windows, and summed over each window's valid steps.
        Also returns the error at the last step of each window."""
        S_hat = self.wm_rollout(wm, wm_b, unflatten(w["s_qpos"][:, 0], w["s_qvel"][:, 0]), w["target"], w["xi"], heights, taps=taps)
        ins = None
        if taps is not None:  # --wm_defer 1: the layers' bf16 inputs of every step come back for the deferred weight gradients
            S_hat, ins = S_hat
        S_true = unflatten(w["s1_qpos"], w["s1_qvel"])
        std = jnp.maximum(nets.rn_std(wm_b["inc_norm"], 1e-4), self.err_floor)
        en = nets.state_error(S_hat, S_true, strapdown=bool(self.cfg.wm_strapdown)) / std
        if self.cfg.wm_huber > 0.0:
            hd = float(self.cfg.wm_huber)
            e = (hd * hd * (jnp.sqrt(1.0 + (en / hd) ** 2) - 1.0)).mean(-1)
        else:
            e = (en ** 2).mean(-1)
        wm_w = w["mask"]
        if self.cfg.wm_step_gamma != 1.0:
            K = wm_w.shape[1]
            sw = jnp.asarray(self.cfg.wm_step_gamma, jnp.float32) ** jnp.arange(K, dtype=jnp.float32)
            sw = sw * (jnp.float32(K) / jnp.maximum(sw.sum(), 1e-6))
            wm_w = wm_w * sw[None, :]
        loss = (e * wm_w).sum() / wm_w.shape[0]
        return (loss, e[:, -1]) if taps is None else (loss, (e[:, -1], ins))

    def wm_vg(self, wm, wm_b, w, heights):
        """((loss, error at the last step), gradient) of wm_loss. `--wm_defer 1` (with --kin 5): the weights and biases of the
        network are constants inside the rollout, zero taps on the pre-activations receive their cotangents, and ONE product
        per layer over all steps of the window gives dW and db (fast.deferred_grads), as in the policy update."""
        c = self.cfg
        if not (c.wm_defer and c.kin == 5):
            return jax.value_and_grad(self.wm_loss, has_aux=True)(wm, wm_b, w, heights)
        from . import fast

        B, K = w["target"].shape[:2]
        taps = [jnp.zeros((K, B, layer["b"].shape[0]), fast.BF16) for layer in wm["net"]]
        (loss, (e_last, ins)), (g, dt) = jax.value_and_grad(lambda p, t: self.wm_loss(p, wm_b, w, heights, taps=t), argnums=(0, 1), has_aux=True)(wm, taps)
        return (loss, e_last), {**g, "net": [{**gl, **d} for gl, d in zip(g["net"], fast.deferred_grads(ins, dt))]}

    def pi_lr_now(self, it):
        """The policy rate at iteration `it`: constant, with --pi_lr_warm a linear ramp over the first policy iterations, with
        --pi_lr_end below 1 a linear fall to pi_lr x pi_lr_end."""
        c = self.cfg
        lr = c.pi_lr
        if c.pi_lr_warm > 0:
            lr = lr * jnp.clip((it - c.wm_only_iters + 1).astype(jnp.float32) / c.pi_lr_warm, 0.0, 1.0)
        if c.pi_lr_end != 1.0:
            prog = jnp.clip((it - c.pi_decay_at).astype(jnp.float32) / max(c.pi_decay_len, 1), 0.0, 1.0)
            if c.pi_lr_cos:
                mult = c.pi_lr_end + 0.5 * (1.0 - c.pi_lr_end) * (1.0 + jnp.cos(jnp.float32(np.pi) * prog))
            else:
                mult = 1.0 + (c.pi_lr_end - 1.0) * prog
            lr = lr * mult
        return lr

    def pi_lr_step(self, t):
        """The layouts (TRACK-INTEGRATE generation 11): the policy rate by the policy update count `t` of the optimizer. The
        learners do not see the collector's iteration. The one-card loop has made t updates at iteration wm_only_iters +
        t / pi_updates, so the ramp and the fall have the same place in policy updates as on one card."""
        c = self.cfg
        if c.pi_lr_end == 1.0 and c.pi_lr_warm == 0:
            return c.pi_lr
        return self.pi_lr_now(c.wm_only_iters + t // max(c.pi_updates, 1))

    def wm_lr_now(self, it):
        """The world-model rate at iteration `it`: constant, or with --wm_lr_end below 1 a linear fall to wm_lr x wm_lr_end."""
        c = self.cfg
        if c.wm_lr_end == 1.0:
            return c.wm_lr
        x = jnp.clip((it - c.wm_decay_at).astype(jnp.float32) / max(c.wm_decay_len, 1), 0.0, 1.0)
        return c.wm_lr * (1.0 + (c.wm_lr_end - 1.0) * x)

    def wm_update(self, carry, key):
        """One gradient step of the world model on replayed windows. The statistics are the loss per step and the error at the
        window's last step."""
        c = self.cfg
        w = rb.sample_windows(carry["buf"], key, c.wm_batch, c.wm_window)
        (loss, e_last), grads = self.wm_vg(carry["wm"], carry["wm_b"], w, carry["env"].world.heights)
        if c.wm_sym:
            from . import sym

            grads = {"net": sym.proj(grads["net"], self.sym["wm"])}
        grads, _ = optim.clip_by_global_norm(grads, 1.0)
        wm, opt = optim.step(carry["wm"], grads, carry["opt_wm"], self.wm_mask, self.wm_lr_now(carry["it"]), betas=(0.9, c.wm_b2), momentum=c.wm_mom, ns_steps=c.ns_steps, ns_polar=c.ns_polar, sym_block=bool(c.wm_sym), normuon=bool(c.wm_normuon))
        m = w["mask"][:, -1]
        return {**carry, "wm": wm, "opt_wm": opt}, {"wm": loss / c.wm_window, "wm8": (e_last * m).sum() / jnp.maximum(m.sum(), 1)}

    def wm_eval(self, carry, key, B: int = 512, K: int = 32):
        """Check of the world model on real data, for the log only: open-loop rollouts of K steps from real states with the
        recorded PD targets (valid steps of each window only). Returns the pelvis height error after 8 and after K steps, and how
        often the simulator terminated against how often the model's states imply a termination."""
        heights = carry["env"].world.heights
        w = rb.sample_windows(carry["buf"], key, B, K)
        S_hat = self.wm_rollout(carry["wm"], carry["wm_b"], unflatten(w["s_qpos"][:, 0], w["s_qvel"][:, 0]), w["target"], w["xi"], heights,
                                unroll=2)  # fmt: skip
        v_hat = self.sim.view_state(S_hat, heights)
        v_true = self.sim.view(w["s1_qpos"], w["s1_qvel"], heights)
        herr = jnp.abs(v_hat.height - v_true.height)
        m = w["mask"]
        mean = lambda x, j: (x[:, j] * m[:, j]).sum() / jnp.maximum(m[:, j].sum(), 1)  # noqa: E731
        tp = (v_hat.clearance.min(-1) < 0).astype(jnp.float32)
        return {"h_err8": mean(herr, 7), "h_errK": mean(herr, K - 1), "term_env": (w["term"] * m).sum() / jnp.maximum(m.sum(), 1),
                "term_wm": (tp * m).sum() / jnp.maximum(m.sum(), 1)}  # fmt: skip

    # ------------------------------------------------------------------ imagination
    def sample_starts(self, buf, key):
        """Starting states for imagination: replayed states with their task context. A share (`cmd_fresh`) gets a freshly drawn
        command and gait frequency, with the gait phase recomputed, because in the real task a new command can arrive at any
        state (every 500 steps and after a reset)."""
        c, B = self.cfg, self.cfg.pi_batch
        k_s, k_u, k_c = jax.random.split(key, 3)
        start = rb.nest(rb.sample_starts(buf, k_s, B))
        cmd, freq = task.sample_commands(k_c, B)
        fresh = jax.random.uniform(k_u, (B,)) < c.cmd_fresh
        start["cmd"] = jnp.where(fresh[:, None], cmd, start["cmd"])
        start["freq"] = jnp.where(fresh, freq, start["freq"])
        start["phase"] = jnp.where(fresh[:, None], task.gait_phase(start["t"], start["freq"], start["offset"], start["cmd"]), start["phase"])
        return start

    def termination(self, clearance):
        """Termination flags of imagined states. The value is the exact 0/1 event: a termination collider below the terrain
        surface, which agrees with the simulator's contact-force termination on about 99 % of steps. The gradient is that of a
        sigmoid of the smallest clearance, so that the policy gets a signal before the robot has fallen."""
        cmin = clearance.min(-1)
        soft = jax.nn.sigmoid(-cmin / self.cfg.term_tau)
        hard = (cmin < 0).astype(jnp.float32)
        return hard + soft - jax.lax.stop_gradient(soft)

    def imagine(self, pi, wm, wm_b, start, keys, scale, heights):
        """The loss of the policy update: the negative mean discounted return of `horizon` imagined steps from `start`. A step
        follows the task's order: the policy acts on the observation, the world model moves the robot, the reward and the
        termination are read on the new state, then the gait phase advances and the command resamples every 500 steps."""
        c, B = self.cfg, self.cfg.pi_batch
        bf16 = c.mm_bf16 in ("imag", "all")
        rcfg = self.sim.reward_cfg
        S0 = unflatten(start["s_qpos"], start["s_qvel"])
        xi, delay, offset = start["xi"], start["delay"], start["offset"]

        use_prev2 = (c.delay_max_substeps > task.DECIMATION) or (c.w_action_jerk != 0.0)
        a_prev2_0 = start["a_prev2"] if (use_prev2 and "a_prev2" in start) else start["a_last"]

        def step(carry, k):
            if use_prev2:
                S, v, a_last, a_prev2, cmd, freq, phase, t = carry
            else:
                S, v, a_last, cmd, freq, phase, t = carry
                a_prev2 = a_last
            k_o, k_c = jax.random.split(k)
            obs, _ = task.observations(v.robot, a_last, cmd, phase, k_o)
            a = nets.pi_apply(pi, obs, out_bf16=bf16)
            # the PD target: stock {0, 1}-step delay, or differentiable substep-averaged delay when delay_max_substeps > 0
            if c.delay_max_substeps > 0:
                tgt = jnp.clip(task.delay_blend(delay, a, a_last, a_prev2), -task.ACTION_CLIP, task.ACTION_CLIP)
            else:
                tgt = jnp.clip(jnp.where(delay[:, None] == 0, a, a_last), -task.ACTION_CLIP, task.ACTION_CLIP)
            S1 = nets.wm_step(wm, wm_b, S, v.height, v.soles, target_q(tgt), xi, task.DT, out_bf16=bf16)
            v1 = self.sim.view_state(S1, heights)
            r = task.reward(task.reward_terms(v1.robot, v1.foot_h, a, a_last, cmd, phase), rcfg, scale)
            if c.track_dense:
                r = r + task.dense_tracking(jnp.einsum("nji,nj->ni", v1.robot.R, v1.robot.v), v1.robot.w, cmd, c.track_dense,
                                            rcfg.tracking_lin_vel, rcfg.tracking_ang_vel, scale, self.sim.curriculum_cfg)  # fmt: skip
            if c.w_action_jerk != 0.0:
                r = r + (task.DT * c.w_action_jerk * scale) * jnp.square(a - 2.0 * a_last + a_prev2).sum(-1)
            d = self.termination(v1.clearance)
            t1 = t + 1
            phase1 = task.gait_phase(t1, freq, offset, cmd)
            cmd2, freq2 = task.sample_commands(k_c, B)
            new = t1 % task.RESAMPLE == 0
            cmd1, freq1 = jnp.where(new[:, None], cmd2, cmd), jnp.where(new, freq2, freq)
            next_c = (S1, v1, a, a_last, cmd1, freq1, phase1, t1) if use_prev2 else (S1, v1, a, cmd1, freq1, phase1, t1)
            return next_c, (r, d)

        if c.imag_remat == "dots":
            step = jax.checkpoint(step, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
        elif c.imag_remat == "full":
            step = jax.checkpoint(step)
        v0 = self.sim.view_state(S0, heights)
        init = (S0, v0, start["a_last"], a_prev2_0, start["cmd"], start["freq"], start["phase"], start["t"]) if use_prev2 else (S0, v0, start["a_last"], start["cmd"], start["freq"], start["phase"], start["t"])
        _, (r, d) = jax.lax.scan(step, init, keys, unroll=c.imag_unroll)
        alive = jnp.cumprod(1 - d, 0)
        alive_before = jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1]), 0)  # a step's reward counts if alive before it
        disc = self.imag_gam(scale) ** jnp.arange(c.horizon, dtype=jnp.float32)[:, None]
        G = task.imag_return(r, d, alive_before, disc, c.pi_term_credit)
        # statistics: mean return, mean reward per step, and the share of rollouts still alive at the end of the horizon
        return -G.mean(), {"G": G.mean(), "r": (alive_before * r).sum(0).mean() / c.horizon, "surv": alive[-1].mean()}

    def imagine_grad(self, pi, wm, wm_b, start, keys, scale, heights, it=None, critic=None, critic_b=None):
        """((loss, statistics[, crit_data]), gradient) of the policy update: `imagine` with JAX's backward pass, or the fast learner."""
        if self.cfg.fast:
            from . import fast

            out, g = fast.imagine_grad(self, pi, wm, wm_b, start, keys, scale, heights, critic=critic, critic_b=critic_b)
        else:
            if critic is not None and bool(self.cfg.critic):
                raise ValueError("--critic 1 currently requires --fast 1 --kin >= 1")
            out, g = jax.value_and_grad(self.imagine, has_aux=True)(pi, wm, wm_b, start, keys, scale, heights)
        if self.cfg.pi_sym:  # the gradient on the mirror-tied set
            from . import sym

            gp, n = sym.proj(g, self.sym["pi"]), self.cfg.pi_sym_until
            g = gp if n <= 0 or it is None else jax.tree.map(lambda x, y: jnp.where(it < n, x, y), gp, g)  # tied below iteration n
        return out, g

    def critic_update(self, critic, critic_b, opt_v, crit_data, ok, pmean_fn=None, n_devices: int = 1):
        """Update the HL-Gauss critic on imagined transitions (X_all, r, d) via GAE(lambda) + cross-entropy."""
        c = self.cfg
        X_all, r, d = crit_data
        xf = X_all.reshape(-1, X_all.shape[-1]).astype(jnp.float32)
        if pmean_fn is None:
            norm = nets.rn_update(critic_b["norm"], xf)
        else:
            st = critic_b["norm"]
            n_tot = jnp.float32(xf.shape[0] * n_devices)
            m = pmean_fn(xf.mean(0))
            v = pmean_fn(((xf - m) ** 2).mean(0))
            cnt = st["count"]
            tot = cnt + n_tot
            delta = m - st["mean"]
            mean = st["mean"] + delta * n_tot / tot
            var = (st["var"] * cnt + v * n_tot + delta**2 * cnt * n_tot / tot) / tot
            live = (cnt < 2e8) & jnp.all(jnp.isfinite(mean)) & jnp.all(jnp.isfinite(var))
            norm = {"mean": jnp.where(live, mean, st["mean"]), "var": jnp.where(live, var, st["var"]), "count": jnp.where(live, tot, cnt)}
        if c.critic_sym:
            from . import sym

            norm = sym.rn(norm, self.sym["critic_in"])
        cb_new = {"norm": jax.tree.map(lambda a, b: jnp.where(ok, a, b), norm, critic_b["norm"])}
        V_all = jax.lax.stop_gradient(nets.critic_value(critic, cb_new, X_all, c.critic_v_min, c.critic_v_max))
        cont = 1.0 - d
        delta = r + jnp.float32(c.gamma) * cont * V_all[1:] - V_all[:-1]

        def gae_step(adv, x):
            del_, co = x
            adv = del_ + jnp.float32(c.gamma * c.critic_lam) * co * adv
            return adv, adv

        _, adv = jax.lax.scan(gae_step, jnp.zeros_like(V_all[-1]), (delta, cont), reverse=True)
        targets = jnp.clip(jax.lax.stop_gradient(adv + V_all[:-1]), c.critic_v_min, c.critic_v_max)
        Xf, Yf = X_all[:-1].reshape(-1, X_all.shape[-1]), targets.reshape(-1)

        def c_step(st, _):
            cr, ov = st
            loss, g = jax.value_and_grad(lambda p: nets.critic_hlg_loss(p, cb_new, Xf, Yf, c.critic_v_min, c.critic_v_max))(cr)
            if pmean_fn is not None:
                g = pmean_fn(g)
            if c.critic_sym:
                from . import sym

                g = {"net": sym.proj(g["net"], self.sym["critic"])}
            g, _ = optim.clip_by_global_norm(g, 1.0)
            cr, ov = optim.step(cr, g, ov, self.critic_mask, c.critic_lr, betas=(0.9, 0.99), ok=ok)
            return (cr, ov), loss

        (critic_new, opt_v_new), _ = jax.lax.scan(c_step, (critic, opt_v), None, length=max(c.critic_steps, 1))
        return critic_new, cb_new, opt_v_new

    def imag_gam(self, scale):
        """Actor imagination discount: fades --pi_gam linearly back to gamma with the penalty curriculum."""
        c = self.cfg
        if c.pi_gam <= 0.0:
            return c.gamma
        cur = self.sim.curriculum_cfg
        return c.gamma + jnp.clip((cur.max - scale) / max(cur.max - cur.initial, 1e-6), 0.0, 1.0) * (c.pi_gam - c.gamma)

    def ema_decay(self, t):
        """The decay of the policy average after t accepted policy updates: pi_ema (optionally annealed to pi_ema_end over
        pi_ema_ramp updates), or with pi_ema_warm = K > 0 capped by (1 + t) / (K + t)."""
        c = self.cfg
        base = c.pi_ema
        if c.pi_ema_end > 0.0 and c.pi_ema_ramp > 0:
            u = jnp.clip(t.astype(jnp.float32) / max(c.pi_ema_ramp, 1), 0.0, 1.0)
            base = c.pi_ema + (c.pi_ema_end - c.pi_ema) * u
        if c.pi_ema_warm <= 0:
            return base
        tf = t.astype(jnp.float32)
        return jnp.minimum(base, (1.0 + tf) / (c.pi_ema_warm + tf))

    def policy_update(self, carry, start, key):
        """One gradient step of the policy through imagination. The step is skipped when the gradient norm is not finite or
        exceeds `pi_gn_gate` times its running average."""
        c = self.cfg
        env = carry["env"]
        out, grads = self.imagine_grad(carry["pi"], carry["wm"], carry["wm_b"], start, jax.random.split(key, c.horizon), env.scale, env.world.heights, it=carry["it"],
                                       critic=carry.get("critic"), critic_b=carry.get("critic_b"))
        aux = out[1]
        grads, gn = optim.clip_by_global_norm(grads, c.pi_clip)  # gn is the norm before clipping
        finite = jnp.isfinite(gn)
        first = carry["gn_ema"] <= 0
        ok = finite & (first | (c.pi_gn_gate <= 0) | (gn < c.pi_gn_gate * carry["gn_ema"]))
        # the average follows accepted steps and grows by 1 % after a skipped one, so that a lasting rise is accepted in the end
        gn_ema = jnp.where(ok, jnp.where(first, gn, 0.98 * carry["gn_ema"] + 0.02 * gn), 1.01 * carry["gn_ema"])
        grads = jax.tree.map(lambda g: jnp.where(ok, g, 0.0), grads)
        pi, opt_pi = optim.step(carry["pi"], grads, carry["opt_pi"], self.pi_mask, self.pi_lr_now(carry["it"]), betas=(c.pi_b1, c.pi_b2), momentum=c.pi_mom, ok=ok, ns_steps=c.ns_steps, ns_polar=c.ns_polar, sym_block=bool(c.pi_sym and c.pi_sym_until == 0), normuon=bool(c.pi_normuon), wd=c.pi_wd)
        # the averaged policy is a copy of the policy at the first policy update, then follows it as an exponential moving average
        avg = optim.ema(carry["avg"], pi, self.ema_decay(opt_pi["t"]), carry["it"] == c.wm_only_iters)
        stats = {**aux, "gn": gn, "gn_gated": (finite & ~ok).astype(jnp.float32)}
        res = {"pi": pi, "opt_pi": opt_pi, "avg": avg, "gn_ema": gn_ema, "nonfinite": carry["nonfinite"] + (~finite).astype(jnp.int32)}
        if c.critic:
            cr, cb, ov = self.critic_update(carry["critic"], carry["critic_b"], carry["opt_v"], out[2], ok)
            res.update(critic=cr, critic_b=cb, opt_v=ov)
        return res, stats

    # ------------------------------------------------------------------ iteration programs
    def collect_iter(self, carry):
        """env_steps steps of all envs; per-step statistics, summed (counts) or averaged (rates) over the steps."""
        key, k_c = jax.random.split(carry["key"])
        carry, st = jax.lax.scan(self.collect_step, {**carry, "key": key}, jax.random.split(k_c, self.cfg.env_steps),
                                 unroll=True if self.cfg.env_steps <= 4 else 1)  # fmt: skip
        summed = ("done", "terminated", "len_sum", "rew_sums", "pushes", "diverged")
        return self.ring_out("collect", carry, {k: (v.sum(0) if k in summed else v.mean(0)) for k, v in st.items()}, carry["it"])

    def wm_iter(self, carry):
        """wm_batches world-model fits, and the gate that keeps the policy from training on a model whose loss jumped."""
        c = self.cfg
        key, k_w = jax.random.split(carry["key"])
        if os.environ.get("XS_WM_UNROLL", "0") == "1":
            ks, ws = jax.random.split(k_w, c.wm_batches), []
            carry = {**carry, "key": key}
            for i in range(c.wm_batches):
                carry, w1 = self.wm_update(carry, ks[i])
                ws.append(w1)
            wstats = {k: jnp.stack([w[k] for w in ws]) for k in ws[0]}
        else:
            carry, wstats = jax.lax.scan(self.wm_update, {**carry, "key": key}, jax.random.split(k_w, c.wm_batches))
        wm_now = wstats["wm"].mean()
        first = carry["wm_ema"] <= 0
        healthy = first | (c.wm_gate <= 0) | (wm_now < c.wm_gate * carry["wm_ema"])
        # as for the gradient gate: the average grows by 0.5 % after an unhealthy iteration, so a lasting rise gets through
        wm_ema = jnp.where(healthy, jnp.where(first, wm_now, 0.98 * carry["wm_ema"] + 0.02 * wm_now), 1.005 * carry["wm_ema"])
        return self.ring_out("wm", {**carry, "wm_ema": wm_ema, "wm_ok": healthy}, {"wm": wm_now, "wm8": wstats["wm8"][-1]}, carry["it"])

    def pi_iter(self, carry):
        """pi_updates policy updates (after wm_only_iters iterations, while the world model is healthy)."""
        c = self.cfg
        key, k_p = jax.random.split(carry["key"])
        names = ("pi", "opt_pi", "avg", "gn_ema", "nonfinite") + (("critic", "critic_b", "opt_v") if c.critic else ())

        def one(sub, k):
            k_s, k_u = jax.random.split(k)
            return self.policy_update({**carry, **sub}, self.sample_starts(carry["buf"], k_s), k_u)

        def do(sub):
            if c.flat:  # the updates one after the other, no loop around them
                ks, sts = jax.random.split(k_p, c.pi_updates), []
                for i in range(c.pi_updates):
                    sub, st = one(sub, ks[i])
                    sts.append(st)
                return sub, {k: jnp.mean(jnp.stack([s[k] for s in sts])) for k in sts[0]}
            sub, st = jax.lax.scan(one, sub, jax.random.split(k_p, c.pi_updates))
            return sub, jax.tree.map(jnp.mean, st)

        def skip(sub):
            return sub, {k: jnp.zeros((), jnp.float32) for k in ("G", "r", "surv", "gn", "gn_gated")}

        active = carry["it"] >= c.wm_only_iters
        sub0 = {k: carry[k] for k in names}
        if c.flat:  # no branch: the updates always run, a skipped iteration keeps the old state and reports zeros
            on = active & carry["wm_ok"]
            new, st = do(sub0)
            sub = jax.tree.map(lambda a, b: jnp.where(on, a, b), new, sub0)
            pstats = {k: jnp.where(on, v, 0.0).astype(jnp.float32) for k, v in st.items()}
        else:
            sub, pstats = jax.lax.cond(active & carry["wm_ok"], do, skip, sub0)
        out = {**carry, **sub, "key": key, "it": carry["it"] + 1}
        return self.ring_out("pi", out, {**pstats, "wm_gated": (active & ~carry["wm_ok"]).astype(jnp.float32)}, carry["it"])

    def pi_idle(self, carry):
        """pi_iter for an iteration that cannot update the policy (before wm_only_iters): the key and the iteration counter
        advance as in pi_iter and the statistics are zeros. `--flat 1` starts it instead of the policy program."""
        key, _ = jax.random.split(carry["key"])
        zeros = {k: jnp.zeros((), jnp.float32) for k in ("G", "r", "surv", "gn", "gn_gated", "wm_gated")}
        return self.ring_out("pi", {**carry, "key": key, "it": carry["it"] + 1}, zeros, carry["it"])

    def step_idle(self, carry):
        carry, _ = self.collect_iter(carry)
        carry, _ = self.wm_iter(carry)
        carry, _ = self.pi_idle(carry)
        return carry, {}

    def step_iter(self, carry):
        carry, _ = self.collect_iter(carry)
        carry, _ = self.wm_iter(carry)
        carry, _ = self.pi_iter(carry)
        return carry, {}

    def warm_chunk(self, carry):
        """Warm-up collection + wm_only_iters idle iterations in one compiled program (fuse_iter >= 1)."""
        n_warm = -(-self.cfg.warmup_steps // self.cfg.env_steps)
        carry = jax.lax.fori_loop(0, n_warm, lambda _, cr: self.collect_iter(cr)[0], carry)
        if self.cfg.wm_only_iters > 0:
            carry = jax.lax.fori_loop(0, self.cfg.wm_only_iters, lambda _, cr: self.step_idle(cr)[0], carry)
        return carry, {}

    def _pack_snap(self, carry):
        pi_vec = jnp.concatenate([x.astype(jnp.float32).ravel() for x in jax.tree.leaves((carry["avg"], carry["pi"]))])
        return (jnp.copy(carry["ring"]), carry["it"], carry["env_steps"], carry["nonfinite"], pi_vec)

    def iter_chunk(self, carry):
        """log_every full iterations in one compiled program + packed snapshot for pipelined host readout (fuse_iter >= 2)."""
        unroll = 1 if self.cfg.fuse_iter == 2 else (2 if self.cfg.fuse_iter == 3 else 4)
        carry, _ = jax.lax.scan(lambda cr, _: (self.step_iter(cr)[0], None), carry, None, length=self.cfg.log_every, unroll=unroll)
        return carry, self._pack_snap(carry)

    def compile_programs(self, carry):
        """Compile the programs of an iteration ahead of time: collection, world-model fits and policy updates (each updates the
        carry in place, by donation), plus the world-model check, which leaves the carry intact. Lowering (tracing) holds Python's
        GIL, so the programs are lowered one after the other; XLA's compile step releases it, so they compile in parallel threads
        and the start-up waits for the largest program, not for their sum."""
        from . import aot_cache

        wrap = {}
        specs = []
        if self.cfg.fuse_iter:
            assert self.cfg.ring, "--fuse_iter requires --ring 1"
            env = carry["env"]
            c_nw = {**carry, "env": env._replace(world=None)}
            specs.append(("warm", jax.jit(no_world(self.warm_chunk), donate_argnums=(0,)), (c_nw, env.world)))
            wrap["warm"] = with_world
            if self.cfg.fuse_iter >= 2:
                specs.append(("chunk", jax.jit(no_world(self.iter_chunk), donate_argnums=(0,)), (c_nw, env.world)))
                wrap["chunk"] = with_world
            else:
                specs.append(("step", jax.jit(no_world(self.step_iter), donate_argnums=(0,)), (c_nw, env.world)))
                wrap["step"] = with_world
                specs.append((
                    "snap",
                    jax.jit(lambda r, it, es, nf, avg, pi: (jnp.copy(r), it, es, nf,
                            jnp.concatenate([x.astype(jnp.float32).ravel() for x in jax.tree.leaves((avg, pi))]))),
                    (carry["ring"], carry["it"], carry["env_steps"], carry["nonfinite"], carry["avg"], carry["pi"]),
                ))
        else:
            idle = (("pi_idle", self.pi_idle),) if self.cfg.flat else ()
            if self.cfg.lite:
                lowered, wrap = lower_lite(self, carry, (("pi", self.pi_iter),) + idle)
            else:
                lowered = {"collect": jax.jit(self.collect_iter, donate_argnums=(0,)).lower(carry),
                           "wm": jax.jit(self.wm_iter, donate_argnums=(0,)).lower(carry),
                           "pi": jax.jit(self.pi_iter, donate_argnums=(0,)).lower(carry),
                           **{k: jax.jit(fn, donate_argnums=(0,)).lower(carry) for k, fn in idle}}  # fmt: skip
            if self.cfg.wm_eval:
                lowered["wm_eval"] = jax.jit(lambda cr: self.wm_eval(cr, jax.random.fold_in(cr["key"], 3))).lower(carry)
            ordered = aot_cache.lpt_sort_lowered(lowered)
            compiled = aot_cache.compile_all([lowered[k].compile for k in ordered], names=ordered)
            progs = dict(zip(ordered, compiled))
            return {k: wrap[k](v) if k in wrap else v for k, v in progs.items()}
        if self.cfg.wm_eval:
            specs.append(("wm_eval", jax.jit(lambda cr: self.wm_eval(cr, jax.random.fold_in(cr["key"], 3))), (carry,)))
        cache = aot_cache.AOTCache.from_env(xs=self, cfg=self.cfg)
        if cache is not None:
            compiled = cache.compile_specs([aot_cache.AOTSpec(name=k, fn=fn, args=args) for k, fn, args in specs])
            progs = dict(zip((k for k, _, _ in specs), compiled))
        else:
            lowered = {k: fn.lower(*args) for k, fn, args in specs}
            ordered = aot_cache.lpt_sort_lowered(lowered)
            compiled = aot_cache.compile_all([lowered[k].compile for k in ordered], names=ordered)
            progs = dict(zip(ordered, compiled))
        return {k: wrap[k](v) if k in wrap else v for k, v in progs.items()}


def _write_ckpt_arrays(path, flat, meta):
    np.savez(path + ".tmp.npz", **flat)
    os.replace(path + ".tmp.npz", path + ".npz")
    with open(path + ".json", "w") as f:
        json.dump(meta, f)


def save_ckpt_packed(path, pi_vec_np, tdef, spec, meta, executor=None):
    """Unpack a single float32 host vector holding (avg, live) and write checkpoint off the training thread."""
    def _unpack_and_write():
        out, idx = [], 0
        for shape, dtype, n in spec:
            out.append(pi_vec_np[idx : idx + n].reshape(shape).astype(dtype))
            idx += n
        pi_avg, pi_live = jax.tree.unflatten(tdef, out)
        flat = {}
        for name, layers in (("avg", pi_avg), ("live", pi_live)):
            for i, layer in enumerate(layers):
                for k, v in layer.items():
                    flat[f"{name}/{i}/{k}"] = v
        _write_ckpt_arrays(path, flat, meta)
    if executor is not None:
        return executor.submit(_unpack_and_write)
    _unpack_and_write()
    return None


def save_ckpt(path, pi_avg, pi_live, meta, executor=None):
    """Write the averaged and the live policy to <path>.npz, through a temporary file so that a reader never sees a partial one,
    and the metadata (iteration, times, env steps) to <path>.json. With an executor, disk I/O runs off the training thread."""
    flat = {}
    for name, layers in (("avg", pi_avg), ("live", pi_live)):
        for i, layer in enumerate(layers):
            for k, v in layer.items():
                flat[f"{name}/{i}/{k}"] = np.asarray(v)
    if executor is not None:
        return executor.submit(_write_ckpt_arrays, path, flat, meta)
    _write_ckpt_arrays(path, flat, meta)
    return None


def parse(argv=None) -> Config:
    """The Config given by the command-line flags, `--field value` for every field."""
    p = argparse.ArgumentParser(description="Train XSoma on Holosoma's G1 velocity-tracking task.", allow_abbrev=False)
    for f in dataclasses.fields(Config):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    ns = p.parse_args(argv)
    if ns.sim2real:
        import sys

        toks = {a.partition("=")[0] for a in (sys.argv[1:] if argv is None else argv)}
        for k, v in (("terrain_scale", 1.0), ("eval_scale", 1.0), ("delay_max_substeps", 6), ("speed_limit", 1), ("w_action_jerk", -0.05)):
            if f"--{k}" not in toks:
                setattr(ns, k, v)
    return Config(**vars(ns))


def jaxlib_at_least(major, minor):
    """True when the installed jaxlib is at least major.minor (read from the package metadata)."""
    try:
        from importlib.metadata import version

        v = version("jaxlib").split(".")
        return (int(v[0]), int(v[1])) >= (major, minor)
    except Exception:  # noqa: BLE001
        return False


def lib_start():
    """Library start-up, before the build, the compilation and the clock: one 64 x 64 matrix product per card in fp32 and in
    bf16. The first product of a process loads the BLAS libraries and makes the handle of the card. Without this step the first
    training program that holds a product pays for it inside the clock (three L40S cards: the first call of the world-model
    program took 2.62 s, every other first call 0.06 s or less). No training program runs here and no training data is read."""
    t = time.time()
    f = jax.jit(lambda a: (a @ a, a.astype(jnp.bfloat16) @ a.astype(jnp.bfloat16)))
    devs = jax.devices()
    jax.block_until_ready([f(jax.device_put(np.eye(64, dtype=np.float32), d)) for d in devs])
    # The first copy from a card to the host also has a start-up cost (60 to 70 ms on an L40S, and the copies of the other
    # threads wait for it). Without this step the layouts with several cards pay it inside the clock, once per card: at the
    # first policy that goes to the host and at the first log line. One 4 MB copy per card to the host and to every other card.
    for d in devs:
        x = jax.device_put(np.zeros(1 << 20, np.float32), d)
        np.asarray(x)
        jax.block_until_ready([jax.device_put(x, e) for e in devs if e != d])
    elapsed = time.time() - t
    print(f"[xsoma-clock] library start-up: one 64 x 64 product (fp32 and bf16) and one 4 MB copy to the host and to the other cards "
          f"per card at the process start, {elapsed:.2f} s", flush=True)
    return elapsed


def main(argv=None):
    """Train for `minutes`, log every `log_every` iterations and save checkpoints, then evaluate every checkpoint."""
    t_launch = time.time()  # the wall clock of a comparison counts from here (start-up and compilation included)
    cfg = parse(argv)
    xf = cfg.xla_flags
    if xf == "auto":
        import subprocess
        try:
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            cmd = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
            if vis:
                cmd[1:1] = ["-i", vis]
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=2, text=True).splitlines()
            cc = tuple(int(x) for x in out[0].strip().split("."))
        except Exception:
            cc = (0, 0)
        xf = "" if (cc in ((8, 0), (8, 6), (8, 9)) or cc[0] >= 12) else "--xla_gpu_enable_triton_gemm=false"
    flags = [f for f in xf.split(",") if f.startswith("--")]
    if jaxlib_at_least(0, 12) and "horizontal_fusion" not in xf + os.environ.get("XLA_FLAGS", ""):
        # jaxlib 0.12 can fuse independent small kernels side by side (x1.06 for xsoma on an H200). jaxlib 0.7.2 stops on the
        # unknown flag, so it is added only here. Switch it off with --xla_gpu_experimental_enable_horizontal_fusion=false.
        flags.append("--xla_gpu_experimental_enable_horizontal_fusion=true")
    if flags:  # XLA reads XLA_FLAGS when its backend starts, so they are set before XSoma(cfg) first uses the GPU
        os.environ["XLA_FLAGS"] = " ".join([os.environ.get("XLA_FLAGS", "")] + flags).strip()
    lib_start_s = lib_start() if cfg.lib_start else 0.0
    os.makedirs(os.path.join(cfg.log_dir, "ckpt"), exist_ok=True)
    env_rec = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("XS_", "XSOMA_", "XTK_", "XLA_")) or k == "CUDA_VISIBLE_DEVICES"}
    with open(os.path.join(cfg.log_dir, "config.json"), "w") as f:
        json.dump({**dataclasses.asdict(cfg), "_env": env_rec}, f, indent=1)
    if cfg.layout != "1GPU":  # several GPUs: multi_gpu.run trains, logs, saves checkpoints and evaluates in the same formats
        from .multi_gpu import run

        return run(cfg, t_launch, lib_start_s)
    t_build = time.time()
    xs = XSoma(cfg)
    carry = xs.init(jax.random.PRNGKey(cfg.seed))
    print(f"[xsoma] {cfg.terrain} x{cfg.terrain_scale} {cfg.foot} {cfg.preset}, {cfg.num_envs} envs, world-model input {xs.wm_in}, "
          f"buffer {sum(v.nbytes for v in jax.tree.leaves(carry['buf'])) / 2**30:.2f} GiB, device {jax.devices()[0]}", flush=True)  # fmt: skip
    t_c = time.time()
    progs = xs.compile_programs(carry)
    print(f"[xsoma] build {t_c - t_build:.0f} s, compile {time.time() - t_c:.0f} s, start-up {time.time() - t_launch:.0f} s since launch", flush=True)
    gc.collect()
    gc.freeze()  # Python's generation-2 collections would otherwise stall the host loop
    logf = open(os.path.join(cfg.log_dir, "log.jsonl"), "a", buffering=1)
    pack_stats = jax.jit(lambda leaves: jnp.concatenate([jnp.ravel(x).astype(jnp.float32) for x in leaves]))
    pre_runtime_start = time.perf_counter()
    if cfg.prime > 0:  # the first calls of every program before the clock, on a state that is dropped (see Config.prime)
        t_p, first = time.time(), {}
        c2 = carry
        if cfg.fuse_iter:
            t_1 = time.perf_counter()
            c2, _ = progs["warm"](c2)
            jax.block_until_ready(c2["it"])
            first["warm"] = time.perf_counter() - t_1
            if cfg.fuse_iter >= 2:
                t_1 = time.perf_counter()
                c2, snap_p = progs["chunk"](c2)
                jax.device_get(snap_p)
                first["chunk"] = time.perf_counter() - t_1
            else:
                t_1 = time.perf_counter()
                c2, _ = progs["step"](c2)
                jax.block_until_ready(c2["it"])
                first["step"] = time.perf_counter() - t_1
                t_1 = time.perf_counter()
                snap_p = progs["snap"](c2["ring"], c2["it"], c2["env_steps"], c2["nonfinite"], c2["avg"], c2["pi"])
                jax.device_get(snap_p)
                first["snap"] = time.perf_counter() - t_1
                for _ in range(max(cfg.prime - 1, 1)):
                    c2, _ = progs["step"](c2)
                jax.block_until_ready(c2["it"])
        else:
            def call(name, c2):
                t_1 = time.perf_counter()
                c2, _ = progs[name](c2)
                if name not in first:  # the first call of a program, waited for: what the clock would have paid
                    jax.block_until_ready(c2["it"])
                    first[name] = time.perf_counter() - t_1
                return c2

            for _ in range(-(-cfg.warmup_steps // cfg.env_steps)):
                c2 = call("collect", c2)
            for i in range(cfg.prime):
                c2 = call("collect", c2)
                c2 = call("wm", c2)
                c2 = call("pi_idle" if cfg.flat and i < cfg.prime // 2 else "pi", c2)
            t_1 = time.perf_counter()
            if cfg.ring:
                np.asarray(c2["ring"])
            if cfg.wm_eval:
                jax.device_get(progs["wm_eval"](c2))
            [np.asarray(v) for layers in (c2["avg"], c2["pi"]) for layer in layers for v in layer.values()]  # as save_ckpt
            jax.block_until_ready(c2["it"])
            first["log_line"] = time.perf_counter() - t_1
        xs.sim.mx = c2["env"].world.model  # the programs take the simulator's model arrays by donation: hand them back
        del c2
        carry = xs.init(jax.random.PRNGKey(cfg.seed))
        jax.block_until_ready(carry["pi"])
        print(f"[xsoma] --prime {cfg.prime}: {time.time() - t_p:.2f} s before the training clock, first calls "
              + " ".join(f"{k} {1e3 * v:.0f} ms" for k, v in first.items()), flush=True)
    pre_s = lib_start_s + time.perf_counter() - pre_runtime_start
    print(f"[xsoma-clock] pre_runtime_s={pre_s:.6f} prime={cfg.prime}", flush=True)
    t0 = time.time()  # the training clock: compilation is over, the warm-up counts
    # time of the last checkpoint, checkpoint counter, and training time and env steps at the previous log line (for the speed)
    last_ckpt, n_ckpt, prev_s, prev_env = 0.0, 0, 0.0, 0.0
    n_it = 0  # iterations started (the host's copy of carry["it"])
    ckpt_ex = ThreadPoolExecutor(max_workers=1)
    ckpt_futs = []
    if cfg.fuse_iter:
        _leaves_pi, _tdef_pi = jax.tree.flatten((carry["avg"], carry["pi"]))
        _spec_pi = [(x.shape, np.dtype(x.dtype), int(np.prod(x.shape))) for x in _leaves_pi]
        carry, _ = progs["warm"](carry)

        def _dispatch_block(cr):
            if cfg.fuse_iter >= 2:
                return progs["chunk"](cr)
            for _ in range(cfg.log_every):
                cr, _ = progs["step"](cr)
            snap = progs["snap"](cr["ring"], cr["it"], cr["env_steps"], cr["nonfinite"], cr["avg"], cr["pi"])
            return cr, snap

        try:
            carry, prev_snap = _dispatch_block(carry)
            while True:
                # Pipelined: queue the NEXT block on GPU BEFORE reading prev_snap, so GPU runs continuously with zero host stall.
                carry, next_snap = _dispatch_block(carry)
                ring_np, it_v, env_v, nf_v, pi_vec_np = jax.device_get(prev_snap)
                train_s = time.time() - t0
                it, env_steps, nonfinite = int(it_v), float(env_v), int(nf_v)
                rows = ring_rows(xs, ring_np)
                cs, ls = [r["collect"] for r in rows], [{**r["wm"], **r["pi"]} for r in rows]
                ev = {}
                n_done = max(sum(float(x["done"]) for x in cs), 1.0)
                rew = np.sum([x["rew_sums"] for x in cs], 0) / n_done
                stats = {"ep_len": sum(float(x["len_sum"]) for x in cs) / n_done, "done": n_done,
                         "contact": sum(float(x["terminated"]) for x in cs) / n_done, **{f"rew_{k}": float(v) for k, v in zip(task.TERMS, rew)},
                         **{k: float(np.mean([x[k] for x in cs])) for k in ("reward", "scale", "avg_len", "term_geom", "nacon", "nonfinite_env")},
                         "diverged": sum(float(x["diverged"]) for x in cs),
                         **{k: float(np.mean([x[k] for x in ls])) for k in ls[0]}, **{k: float(v) for k, v in ev.items()}}  # fmt: skip
                rec = {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "nonfinite": nonfinite, "lib_start_s": lib_start_s, "pre_runtime_s": pre_s, "train_s_plus_pre": train_s + pre_s, **stats}
                logf.write(json.dumps(rec) + "\n")
                print(f"it {it} | {train_s / 60:.2f} min | {env_steps / 1e6:.1f}M steps | len {stats['ep_len']:.0f} lin {stats['rew_tracking_lin_vel']:.3f} "
                      f"ang {stats['rew_tracking_ang_vel']:.3f} r {stats['reward']:.4f} s {stats['scale']:.3f} | wm {stats['wm']:.4f} e8 {stats['wm8']:.4f} | "
                      f"G {stats['G']:.3f} r_im {stats['r']:.4f} surv {stats['surv']:.3f} gn {stats['gn']:.2f} | {cfg.log_every / max(train_s - prev_s, 1e-9):.1f} it/s "
                      f"{(env_steps - prev_env) / max(train_s - prev_s, 1e-9) / 1e3:.0f}k steps/s"
                      + (f" | gated wm {stats['wm_gated']:.2f} gn {stats['gn_gated']:.2f}" if stats["wm_gated"] or stats["gn_gated"] else "")
                      + (f" | diverged {stats['diverged']:.0f}" if stats["diverged"] else ""),
                      flush=True)  # fmt: skip
                prev_s, prev_env = train_s, env_steps
                if train_s - last_ckpt >= 60 * cfg.ckpt_minutes or train_s >= 60 * cfg.minutes:
                    ckpt_futs.append(save_ckpt_packed(os.path.join(cfg.log_dir, "ckpt", f"{n_ckpt:04d}"), pi_vec_np, _tdef_pi, _spec_pi,
                                     {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "lib_start_s": lib_start_s, "pre_runtime_s": pre_s, "train_s_plus_pre": train_s + pre_s}, executor=ckpt_ex))  # fmt: skip
                    last_ckpt, n_ckpt = train_s, n_ckpt + 1
                prev_snap = next_snap
                if train_s >= 60 * cfg.minutes:
                    jax.block_until_ready(prev_snap)
                    break
        finally:
            for fut in ckpt_futs:
                if fut is not None:
                    fut.result()
            ckpt_ex.shutdown(wait=True)
    else:
        for _ in range(-(-cfg.warmup_steps // cfg.env_steps)):  # warm-up collection, rounded up to whole iterations
            carry, _ = progs["collect"](carry)
        try:
            while True:
                cs, ls = [], []  # per-iteration statistics of the collection program and of the world-model and policy programs
                for _ in range(cfg.log_every):  # dispatched asynchronously; the host waits only for the statistics below
                    carry, cstats = progs["collect"](carry)
                    carry, wstats = progs["wm"](carry)
                    carry, pstats = progs["pi_idle" if cfg.flat and n_it < cfg.wm_only_iters else "pi"](carry)
                    n_it += 1
                    if not cfg.ring:
                        cs.append(cstats)
                        ls.append({**wstats, **pstats})
                if cfg.ring:  # the same values from the ring in the training state: one transfer, and no array kept alive per iteration
                    rows = ring_rows(xs, np.asarray(carry["ring"]))
                    cs, ls = [r["collect"] for r in rows], [{**r["wm"], **r["pi"]} for r in rows]
                    ev = jax.device_get(progs["wm_eval"](carry)) if cfg.wm_eval else {}
                elif cfg.one_fetch:  # the same values through one packed array instead of one transfer per statistic
                    leaves, tdef = jax.tree.flatten((cs, ls))
                    flat, at = np.asarray(pack_stats(leaves)), np.cumsum([0] + [x.size for x in leaves])
                    cs, ls = jax.tree.unflatten(tdef, [flat[i:j].reshape(x.shape) for x, i, j in zip(leaves, at[:-1], at[1:])])
                    ev = jax.device_get(progs["wm_eval"](carry)) if cfg.wm_eval else {}
                else:
                    cs, ls, ev = jax.device_get((cs, ls, progs["wm_eval"](carry) if cfg.wm_eval else {}))
                n_done = max(sum(float(x["done"]) for x in cs), 1.0)
                rew = np.sum([x["rew_sums"] for x in cs], 0) / n_done
                stats = {"ep_len": sum(float(x["len_sum"]) for x in cs) / n_done, "done": n_done,
                         "contact": sum(float(x["terminated"]) for x in cs) / n_done, **{f"rew_{k}": float(v) for k, v in zip(task.TERMS, rew)},
                         **{k: float(np.mean([x[k] for x in cs])) for k in ("reward", "scale", "avg_len", "term_geom", "nacon", "nonfinite_env")},
                         "diverged": sum(float(x["diverged"]) for x in cs),
                         **{k: float(np.mean([x[k] for x in ls])) for k in ls[0]}, **{k: float(v) for k, v in ev.items()}}  # fmt: skip
                train_s = time.time() - t0
                it, env_steps = int(carry["it"]), float(carry["env_steps"])
                rec = {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "nonfinite": int(carry["nonfinite"]), "lib_start_s": lib_start_s, "pre_runtime_s": pre_s, "train_s_plus_pre": train_s + pre_s, **stats}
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
                    ckpt_futs.append(save_ckpt(os.path.join(cfg.log_dir, "ckpt", f"{n_ckpt:04d}"), carry["avg"], carry["pi"],
                              {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "lib_start_s": lib_start_s, "pre_runtime_s": pre_s, "train_s_plus_pre": train_s + pre_s}, executor=ckpt_ex))  # fmt: skip
                    last_ckpt, n_ckpt = train_s, n_ckpt + 1
                if train_s >= 60 * cfg.minutes:
                    break
        finally:
            for fut in ckpt_futs:
                if fut is not None:
                    fut.result()
            ckpt_ex.shutdown(wait=True)
    print(f"done: {it} iterations, {env_steps / 1e6:.1f}M env steps, {train_s / 60:.2f} min", flush=True)
    if cfg.eval_n > 0:
        from . import evaluate

        del carry, progs, xs  # free the training state before the evaluation builds its own simulator
        gc.collect()
        evaluate.main([cfg.log_dir, "--n", str(cfg.eval_n), "--scale", str(cfg.eval_scale), "--sole_friction", str(cfg.eval_sole_friction),
                       "--preset", cfg.preset])  # fmt: skip


if __name__ == "__main__":
    main()

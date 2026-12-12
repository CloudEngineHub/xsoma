"""Train XSoma on Holosoma's G1 velocity-tracking task.

    python train.py --log_dir runs/xsoma            # 15 minutes of training (--minutes), then every checkpoint is evaluated
    python train.py --layout AL --log_dir runs/x4   # 2 or more GPUs: GPU 0 collects, the others update the policy (xsoma/multi_gpu.py)
    python train.py --form best1 --log_dir runs/b1   # the fastest measured form on one GPU (best2, best3, best4: two, three and four GPUs, see FORMS)

Every option of xsoma/train.py's Config is a flag (--name value); the defaults are the published H100 configuration.
Checkpoints, log.jsonl, config.json and eval.jsonl go to --log_dir.
"""

import os
import sys

# Named v2 presets (--form NAME): sets the layout, environment variables, and CLI flags for a measured configuration.
# Any explicit CLI flag overrides the preset (whether placed before or after --form), and already-set env vars are kept.
# best1 = 1 GPU (NablaEngine, fused imagined-step/layer FFI kernels, bf16 deferred WM fits, RMSNorm + Muon policy,
# mirror-tied below iteration 400). best2 = 2 GPUs (AL layout). best3 = 3 GPUs (AWL layout: actor | world model |
# persistent CUDA-graph learner). best4 = 4 GPUs (AWL with 2 gradient-averaging learners). best3r = best3 on the strict
# README clock (no pre-clock library warmup or priming). All v2 forms include decaying LR schedules and staggered episode
# timeouts for 15-minute stability, and require the Python 3.12 NablaEngine environment (tools/fast_env.sh).
_E1 = "--pi_lr 5.2e-3 --wm_lr 4.7e-3 --wm_only_iters 18 --pi_ema 0.9 --wm_lr_end 0.25"
_NET = "--pi_batch 512 --pi_muon 1 --num_envs 2048 --wm_norm rms --pi_norm rms --wm_hidden 512,512 --buffer_steps 50 --physics nabla --track_dense 0.3"
# --lib_start 1 warms cuBLAS once per GPU before compilation/clock so the first in-clock matmul does not pay library init.
_LONG = "--pi_lr_end 0.3 --pi_decay_at 300 --pi_decay_len 300 --stagger 1 --lib_start 1"
# Multi-GPU hyperparameter recipe with low final world-model LR (--wm_lr_end 0.2) to prevent late gradient spikes over 15 min.
_LO2 = ("--log_every 25 --pi_lr 0.009203 --pi_mom 0.7 --pi_ema 0.9 --pi_clip 1.698 --gamma 0.9912 --pi_b1 0.9 --pi_b2 0.9 "
        "--wm_b2 0.99 --wm_gate 4.0 --wm_lr 0.005677 --wm_lr_end 0.2 --wm_decay_at 100 --wm_decay_len 240 --wm_only_iters 7 "
        "--action_noise 0.2702 --det_share 0.5 --cmd_fresh 0.4011 --warmup_steps 32 --wm_eval 0")
_MULTI = ("--fast 1 --ring 1 --kin 5 --lnk 1 --learn_every 0 --pi_ahead 1 --warm_learn 1 " + _NET + " " + _LO2  # 3 and 4 GPUs
          + " --pi_lr_warm 4 --awl_persist 1 --flat 1 --imag_unroll 48 --awl_pipe 1 --pi_sym 1 --prime 20 --mm_bf16 all --wm_defer 1 " + _LONG)
# 2 GPUs (layout AL: GPU 0 collects and fits the world model, GPU 1 updates the policy once per iteration).
_TWO = ("--layout AL --pi_updates 1 --fast 1 --ring 1 --kin 5 --lnk 1 --warm_learn 1 " + _NET + " " + _LO2
        + " --pi_lr_warm 7 --pi_sym 1 --mm_bf16 all --wm_defer 1 --pi_lr_end 0.3 --pi_decay_at 600 --pi_decay_len 600 --stagger 1")
# Faded dense velocity-tracking penalty in imagination (--track_dense 0.3, enabled in _NET; pass --track_dense 0 to disable):
# pseudo-Huber shaping term whose weight fades to zero with the penalty curriculum so long runs optimize the exact published reward.
FORMS = {
    "best1": ("XS_LNK_RB=1", "--layout 1GPU --fast 1 --ring 1 --flat 1 --kin 5 --lnk 1 --imag_unroll 48 " + _NET + " " + _E1
              + " --wm_decay_at 100 --wm_decay_len 50 --mm_bf16 all --prime 20 --wm_defer 1 --warmup_steps 16 " + _LONG
              + " --pi_sym 1 --pi_sym_until 400 --pi_mom 0.9 --action_noise 0.2702 --cmd_fresh 0.4011"),
    "best2": ("", _TWO),
    # best3 uses 8 warm-up steps (minimum for a full wm_window + 1 = 9 buffer fill). best4 and best3r keep 32.
    "best3": ("", "--layout AWL --learners 1 " + _MULTI + " --warmup_steps 8"),
    "best4": ("", "--layout AWL --learners 2 --pi_mean 1 " + _MULTI),
}
# best3r = best3 on the strict README clock (compilation excluded, first runtime calls inside the clock, overlapped via --first_calls parc).
FORMS["best3r"] = (FORMS["best3"][0], FORMS["best3"][1] + " --warmup_steps 32 --lib_start 0 --prime 0 --warm_learn 0 --first_calls parc")


def form(argv):
    """--form NAME: set the switches of the form (unless set already) and put its flags in front of the other flags."""
    if "--form" not in argv:
        return argv
    i = argv.index("--form")
    env, flags = FORMS[argv[i + 1]]
    for kv in env.split():
        k, v = kv.split("=", 1)
        os.environ.setdefault(k, v)
    print(f"form {argv[i + 1]}: " + " ".join(f"{kv.split('=')[0]}={os.environ[kv.split('=')[0]]}" for kv in env.split()) + f" | {flags}", flush=True)
    return flags.split() + argv[:i] + argv[i + 2:]


def runtime_defaults():
    """Environment variables that JAX reads when it starts, set unless the user already set them: JAX reserves 90 % of the GPU
    memory up front, and compiled programs carry no Python tracebacks (so the programs in the compilation cache are smaller)."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")


if __name__ == "__main__":
    sys.argv[1:] = form(sys.argv[1:])
    runtime_defaults()
    from xsoma.train import main  # imported only now, so that JAX starts with the settings above

    main()

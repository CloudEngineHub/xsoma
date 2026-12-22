"""Train XSoma on Holosoma's G1 velocity-tracking task.

    python train.py --log_dir runs/xsoma            # 15 minutes of training (--minutes), then every checkpoint is evaluated
    python train.py --layout AL --log_dir runs/x4   # 2 or more GPUs: GPU 0 collects, the others update the policy (xsoma/multi_gpu.py)
    python train.py --form best1 --log_dir runs/b1   # the fastest measured form on one GPU (best2, best3, best4: two, three and four GPUs, see FORMS)

Every option of xsoma/train.py's Config is a flag (--name value); the defaults are the published H100 configuration.
Checkpoints, log.jsonl, config.json and eval.jsonl go to --log_dir.
"""

import os
import subprocess
import sys


def _gpu_info():
    """Return first visible GPU's ((major, minor), arch_tag) via nvidia-smi."""
    import re

    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        cmd = ["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"]
        if vis:
            cmd[1:1] = ["-i", vis]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=2, text=True).splitlines()
        line = out[0].strip()
        cc_s = line.split(",")[0].strip()
        maj, mn = cc_s.split(".")
        tag = re.sub(r"[^a-z0-9]+", "_", line.lower()).strip("_") or "unknown"
        return (int(maj), int(mn)), tag
    except Exception:
        return (0, 0), "unknown"


def _gpu_cc():
    return _gpu_info()[0]

# XLA's device description preload hook (native/xmdev.cpp -> native/bin/libxsdev.so, ported from xmimic).
# bw = L40S bandwidth (optimal for Hopper H100/H200); halfbw/qtrbw = lower bandwidth for aggressive fusion on Ampere/Ada GPUs.
XLA_DESCS = {
    "bw": {36: 9001000, 37: 384},
    "bwclk": {36: 9001000, 37: 384, 13: 2520000},
    "halfbw": {36: 4500000, 37: 384},
    "qtrbw": {36: 2250000, 37: 384},
}


def xla_description():
    name = os.environ.get("XSOMA_XLA_DESC", "")
    if name in ("", "none", "0"):
        return
    attrs = XLA_DESCS.get(name) or {int(k): int(v) for k, v in (kv.split("=") for kv in name.split(","))}
    tag = "desc" + "_".join(f"{k}-{v}" for k, v in sorted(attrs.items()))
    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "bin", "libxsdev.so")
    if not os.path.exists(lib):
        print(f"XSOMA_XLA_DESC={name}: {lib} is missing (bash native/build_xtk.sh), using real card desc", flush=True)
        return
    if lib in os.environ.get("LD_PRELOAD", "") and os.environ.get("XS_CUATTR_ON") == "1":
        return
    env = dict(os.environ, LD_PRELOAD=(lib + " " + os.environ.get("LD_PRELOAD", "")).strip(), XS_CUATTR_ON="1")
    env.update({f"XS_CUATTR_{k}": str(v) for k, v in attrs.items()})
    env["XSOMA_XLA_DESC_TAG"] = tag
    sys.stdout.flush()
    os.execve(sys.executable, list(sys.orig_argv), env)

# Named presets (--form NAME): sets the layout, environment variables, and CLI flags for a measured configuration.
# Any explicit CLI flag overrides the preset (whether placed before or after --form), and already-set env vars are kept.
# best1 = 1 GPU (NablaEngine, fused step-chunk + FFI kernels, Polar-5 Symblock Muon, mirror-tied WM, curriculum-faded pi_gam,
# straight-through close_feet_xy gradient surrogate with unchanged official reward). best2 = 2 GPUs (AL). best3/best4 = 3/4 GPUs
# (AWL with 1/2 gradient-averaging learners). sim2real1/sim2real4 = opt-in hardware-ready presets (0% overhead on best*).
# GPU architecture auto-tuning in runtime_defaults() adapts Triton GEMM, CPT, and XLA desc for H100/Ada/3090/A5000/A100.
_K4 = ("XS_LNK_FAST=1 XS_LNK_RB=1 XS_LNK_VEC=1 XS_WM_UNROLL=1 XTK_FASTMATH=1 "
       "XS_TAIL_SOLES=2 XS_TAIL_SOLE_BIAS=0 XS_TAIL_WM=1 XS_ELU_BF16=1 "
       "XSOMA_AOT_CACHE=1 XSOMA_DEDUP_LEARN=1 XSOMA_CROSS_NODE_CACHE=1 "
       "XSOMA_COMPILE_WORKERS=2 XSOMA_LLVM_PAR=0 XSOMA_XLA_DESC=auto")
_V4_MULTI = ("--wm_sym 1 --wm_step_gamma 0.94 --pi_normuon 1 --wm_normuon 1 "
             "--pi_lr_cos 1 --pi_decay_at 350 --pi_decay_len 700 --pi_lr_end 0.01 "
             "--pi_ema_end 0.997 --pi_ema_ramp 1200 --pi_wd 5e-4 --push_stagger 0 --pi_term_credit 0.0")
_V4_1GPU = ("--wm_sym 1 --wm_step_gamma 0.94 --pi_normuon 1 --wm_normuon 1 "
            "--pi_lr_cos 1 --pi_decay_at 400 --pi_decay_len 1200 --pi_lr_end 0.01 "
            "--pi_ema_end 0.997 --pi_ema_ramp 1500 --pi_wd 5e-4 --push_stagger 0 --pi_term_credit 0.0")
_NET = "--pi_muon 1 --num_envs 2048 --wm_norm rms --pi_norm rms --wm_hidden 512,512 --buffer_steps 50 --physics nabla --nabla_cap_points 2 --ns_steps 5 --ns_polar 1"
_LONG = "--pi_decay_at 280 --pi_decay_len 300 --stagger 1 --lib_start 1"
_LO2 = ("--log_every 25 --pi_mom 0.7 --pi_ema 0.88 --pi_ema_warm 6 --pi_clip 1.7 --gamma 0.9912 --pi_b1 0.9 --pi_b2 0.9 "
        "--wm_b2 0.99 --wm_gate 4.0 --wm_mom 0.85 --wm_window 6 --wm_huber 3.0 --wm_lr 0.0080 --wm_lr_end 0.2 "
        "--wm_decay_at 100 --wm_decay_len 240 --wm_only_iters 7 --action_noise 0.2702 --det_share 0.5 --cmd_fresh 0.4011 --wm_eval 0")
_MULTI = ("--fast 1 --ring 1 --kin 5 --lnk 1 --learn_every 0 --pi_ahead 1 --warm_learn 1 " + _NET + " --wm_sym 0 " + _LO2
          + " --pi_lr 0.0115 --pi_lr_end 0.15 --pi_lr_warm 4 --pi_gam 1.020 --track_dense 0.60 --close_feet_st 0.025 "
          + "--pi_term_credit 0 --awl_persist 1 --flat 1 --awl_pipe 1 --pi_sym 1 --prime 20 --mm_bf16 all --wm_defer 1 " + _LONG)
_TWO = ("--layout AL --pi_updates 1 --fast 1 --ring 1 --flat 1 --kin 5 --lnk 1 --warm_learn 1 " + _NET + " --wm_sym 1 " + _LO2
        + " --pi_batch 512 --horizon 40 --imag_unroll 40 --warmup_steps 8 --pi_lr 0.0115 --pi_lr_end 0.2 --pi_lr_warm 4 "
        + "--pi_mom 0.80 --wm_lr 0.0090 --pi_gam 1.025 --track_dense 0.50 --close_feet_st 0.025 --pi_term_credit 0 --pi_sym 1 --mm_bf16 all "
        + "--wm_defer 1 --pi_decay_at 600 --pi_decay_len 600 --stagger 1 --lib_start 1")
FORMS = {
    "best1": (_K4, "--layout 1GPU --fast 1 --ring 1 --flat 1 --fuse_iter 2 --kin 5 --lnk 1 --pi_updates 1 "
              + "--pi_batch 768 --wm_batches 2 --wm_batch 1024 --horizon 38 --imag_unroll 38 --pi_gam 1.025 " + _NET + " --wm_sym 1"
              + " --warmup_steps 8 --wm_only_iters 8 --pi_ema 0.90 --pi_ema_warm 5 --wm_mom 0.85 --wm_window 6 --wm_huber 2.5 "
              + "--wm_lr 9.0e-3 --wm_lr_end 0.15 --wm_decay_at 50 --wm_decay_len 60 --pi_mom 0.80 --pi_b2 0.90 --wm_b2 0.99 "
              + "--pi_clip 1.7 --gamma 0.9912 --pi_lr 1.15e-2 --pi_lr_end 0.12 --pi_lr_warm 4 --track_dense 0.50 --close_feet_st 0.025 "
              + "--pi_term_credit 0 --mm_bf16 all --prime 20 --wm_defer 1 --pi_sym 1 --pi_sym_until 400 --action_noise 0.2702 --cmd_fresh 0.4011 " + _LONG + " " + _V4_1GPU),
    "best2": (_K4, _TWO + " " + _V4_MULTI),
    "best3": (_K4, "--layout AWL --learners 1 --pi_batch 512 --horizon 40 --imag_unroll 40 --warmup_steps 8 " + _MULTI + " " + _V4_MULTI),
    "best4": (_K4, "--layout AWL --learners 2 --pi_mean 1 --awl_rounds 2 --pi_batch 256 --horizon 40 --imag_unroll 40 --warmup_steps 20 " + _MULTI + " " + _V4_MULTI),
}
# best3r/best4r = best3/best4 on the strict README clock (compilation excluded, first runtime calls inside the clock, overlapped via --first_calls parc).
FORMS["best3r"] = (FORMS["best3"][0], FORMS["best3"][1] + " --warmup_steps 32 --lib_start 0 --prime 0 --warm_learn 0 --first_calls parc")
FORMS["best4r"] = (FORMS["best4"][0], FORMS["best4"][1] + " --warmup_steps 32 --lib_start 0 --prime 0 --warm_learn 0 --first_calls parc")
# Full-return presets: kernel-consistent narrow-bandwidth ramped close_feet_xy surrogate (eliminates close_feet_xy violations).
FORMS["fullret1"] = (FORMS["best1"][0], FORMS["best1"][1] + " --close_feet_st 1.00 --close_feet_st_start 0.025 --close_feet_bw 0.008 --push_stagger 1 --pi_term_credit 1.0")
FORMS["fullret4"] = (FORMS["best4"][0], FORMS["best4"][1] + " --close_feet_st 1.00 --close_feet_st_start 0.025 --close_feet_bw 0.008 --push_stagger 1 --pi_term_credit 1.0")
# Hardware-ready sim2real presets (opt-in: full rough terrain s=1.0, 0-30 ms substep delay, speed_limit=1, jerk penalty, 4-ch IMU noise, wider DR).
FORMS["sim2real1"] = (FORMS["best1"][0], FORMS["best1"][1] + " --sim2real 1 --close_feet_st 0.25 --close_feet_bw 0.008 --push_stagger 1 --pi_term_credit 1.0")
FORMS["sim2real4"] = (FORMS["best4"][0], FORMS["best4"][1] + " --sim2real 1 --close_feet_st 0.25 --close_feet_bw 0.008 --push_stagger 1 --pi_term_credit 1.0")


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
    """Environment variables that JAX reads when it starts, auto-tuned per GPU architecture unless already set."""
    cc, arch_tag = _gpu_info()
    # CPT=8 (2-warp uint4) wins on every tested arch (H100/H200, Blackwell sm_120, Ada, A100, A6000/3090/3080Ti/A5000, 2080 Ti).
    # Hopper (9,0) uses cuBLAS + bw desc; Blackwell (12,x) uses Triton + bw desc; Ampere/Ada use Triton + native desc.
    os.environ.setdefault("XS_LNK_CPT", "8")
    os.environ.setdefault("XSOMA_GPU_ARCH_TAG", arch_tag)
    if os.environ.get("XSOMA_XLA_DESC") == "auto":
        os.environ["XSOMA_XLA_DESC"] = "bw" if (cc == (9, 0) or cc[0] >= 12) else "none"
    xla_description()
    # XOmnia v9.19e43c verified 3.00x compile recipe: workers=2 + LPT-first + llvm_par=false (never force_compilation_parallelism=1).
    if "XSOMA_COMPILE_WORKERS" not in os.environ and "XS_COMPILE_WORKERS" not in os.environ:
        os.environ["XSOMA_COMPILE_WORKERS"] = "2"
    os.environ.setdefault("XSOMA_LLVM_PAR", "0")
    if os.environ.get("XSOMA_LLVM_PAR", "0") != "1":
        xf_cur = os.environ.get("XLA_FLAGS", "")
        if "xla_gpu_enable_llvm_module_compilation_parallelism" not in xf_cur:
            os.environ["XLA_FLAGS"] = (xf_cur + " --xla_gpu_enable_llvm_module_compilation_parallelism=false").strip()
    # Safe per-GPU-arch persistent autotune & AOT cache dirs; NEVER enable xla_gpu_kernel_cache_file (cross-arch/NVLink poisoning).
    os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "xla_gpu_per_fusion_autotune_cache_dir"
    xdg = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    desc_tag = os.environ.get("XSOMA_XLA_DESC_TAG", "")
    suf = f"_{arch_tag}" + (f"_{desc_tag}" if desc_tag else "")
    os.environ.setdefault("XLA_AUTOTUNE_CACHE_DIR", os.path.join(xdg, "xsoma", f"autotune{suf}"))
    os.environ.setdefault("XSOMA_AOT_CACHE_DIR", os.path.join(xdg, "xsoma", f"aot_v1{suf}"))
    if "xla_gpu_per_fusion_autotune_cache_dir" not in os.environ.get("XLA_FLAGS", ""):
        os.makedirs(os.environ["XLA_AUTOTUNE_CACHE_DIR"], exist_ok=True)
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + f" --xla_gpu_per_fusion_autotune_cache_dir={os.environ['XLA_AUTOTUNE_CACHE_DIR']}").strip()
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")


if __name__ == "__main__":
    sys.argv[1:] = form(sys.argv[1:])
    runtime_defaults()
    from xsoma.train import main  # imported only now, so that JAX starts with the settings above

    main()

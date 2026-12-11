"""Train XSoma on Holosoma's G1 velocity-tracking task.

    python train.py --log_dir runs/xsoma            # 15 minutes of training (--minutes), then every checkpoint is evaluated
    python train.py --layout AL --log_dir runs/x4   # 2 or more GPUs: GPU 0 collects, the others update the policy (xsoma/multi_gpu.py)
    python train.py --form best1 --log_dir runs/b1   # the fastest measured form on one GPU (best2, best3, best4: two, three and four GPUs, see FORMS)

Every option of xsoma/train.py's Config is a flag (--name value); the defaults are the published H100 configuration.
Checkpoints, log.jsonl, config.json and eval.jsonl go to --log_dir.
"""

import os
import sys

# THE MEASURED BEST FORMS AS ONE WORD (TRACK INTEGRATE): python train.py --form best4 [more flags]. A form word sets the layout, the
# flags and the switches (environment words) of one form. Every other flag of the command line wins (also one in front of the word). Environment words that are set
# already stay. best1 = one card (recipe E1 on the lean rollout with layer kernels, bf16 fits, deferred fits, 16 warm-up steps, the
# program prime before the clock, the policy mirror-tied below iteration 400: it learns both body sides from every rollout
# early and is free later, the Muon momentum 0.9, and the two noise words of the recipe lo2: exploration noise 0.27 on the noisy
# half of the worlds and 40 percent of the imagined rollouts with a fresh command). best3 = three cards, the fastest multi-card form (layout AWL with ONE
# learner: actor | world model | learner, the learner round as one CUDA graph, the mirror-tied policy, recipe lo2 of the sweep
# engine, the fits in bf16 with deferred gradients, and the model rate falling to 0.2 of its start by iteration 340: the fast
# fits need this low late rate, with the ending 0.5 of the recipe they leave gradient spikes late in a 15 minute run). best4 = four cards
# (best3 with TWO learner cards that average their gradients into one update per round: actor | world model | learner | learner.
# The round is bound by its kernel count, not by the card, so the second learner halves the gradient noise at the same round
# time. It reaches the target at the time of best3, the fourth card buys a few percent at most). All carry the falling policy rate
# and the staggered time-outs: without them the level does not stay over the full 15 minutes. All need the Python 3.12
# environment with NablaEngine.
_E1 = "--pi_lr 5.2e-3 --wm_lr 4.7e-3 --wm_only_iters 18 --pi_ema 0.9 --wm_lr_end 0.25"
_NET = "--pi_batch 512 --pi_muon 1 --num_envs 2048 --wm_norm rms --pi_norm rms --wm_hidden 512,512 --buffer_steps 50 --physics nabla"
# --lib_start 1 (TRACK XSLAYOUT): one small matrix product per card at the process start, so the first program inside the clock
# does not pay the library start-up (about 1.4 s per card before the build, the compilation and the clock).
_LONG = "--pi_lr_end 0.3 --pi_decay_at 300 --pi_decay_len 300 --stagger 1 --lib_start 1"
# _LO2: the recipe of the multi-card forms (lo2 of the sweep engine with the late model rate of the fast fits).
_LO2 = ("--log_every 25 --pi_lr 0.009203 --pi_mom 0.7 --pi_ema 0.9 --pi_clip 1.698 --gamma 0.9912 --pi_b1 0.9 --pi_b2 0.9 "
        "--wm_b2 0.99 --wm_gate 4.0 --wm_lr 0.005677 --wm_lr_end 0.2 --wm_decay_at 100 --wm_decay_len 240 --wm_only_iters 7 "
        "--action_noise 0.2702 --det_share 0.5 --cmd_fresh 0.4011 --warmup_steps 32 --wm_eval 0")
_MULTI = ("--fast 1 --ring 1 --kin 5 --lnk 1 --learn_every 0 --pi_ahead 1 --warm_learn 1 " + _NET + " " + _LO2  # three and four cards
          + " --pi_lr_warm 4 --awl_persist 1 --flat 1 --imag_unroll 48 --awl_pipe 1 --pi_sym 1 --prime 20 --mm_bf16 all --wm_defer 1 " + _LONG)
# best2 = two cards (layout AL: the first card collects and fits the model, the second card updates the policy once per iteration
# and hands it back. The recipe of best3 with a longer ramp and a later fall of the policy rate, the mirror-tied policy, the fits
# in bf16 with deferred gradients).
_TWO = ("--layout AL --pi_updates 1 --fast 1 --ring 1 --kin 5 --lnk 1 --warm_learn 1 " + _NET + " " + _LO2
        + " --pi_lr_warm 7 --pi_sym 1 --mm_bf16 all --wm_defer 1 --pi_lr_end 0.3 --pi_decay_at 600 --pi_decay_len 600 --stagger 1")
# AN OPTION, NOT IN ANY FORM WORD (the form words keep the published reward mix): --track_dense 0.3 on top of a word adds the dense
# tracking term of TRACK NN, a pseudo-Huber penalty on the velocity error in the IMAGINED reward that pulls a policy that does not walk
# yet towards the command. Its weight fades to zero with the penalty curriculum, so the long run is trained on the published reward.
FORMS = {
    "best1": ("XS_LNK_RB=1", "--layout 1GPU --fast 1 --ring 1 --flat 1 --kin 5 --lnk 1 --imag_unroll 48 " + _NET + " " + _E1
              + " --wm_decay_at 100 --wm_decay_len 50 --mm_bf16 all --prime 20 --wm_defer 1 --warmup_steps 16 " + _LONG
              + " --pi_sym 1 --pi_sym_until 400 --pi_mom 0.9 --action_noise 0.2702 --cmd_fresh 0.4011"),
    "best2": ("", _TWO),
    # best3 starts with 8 warm-up collections in place of the 32 of the recipe (TRACK XSLAYOUT): a model fit needs wm_window + 1 = 9 steps
    # in the buffer, so 8 are the shortest start whose first fit is real. The 24 more cost 0.065 s and fill the 50-step buffer with the
    # untrained policy. best4 and best3r keep 32: the short start buys nothing there (measured).
    "best3": ("", "--layout AWL --learners 1 " + _MULTI + " --warmup_steps 8"),
    "best4": ("", "--layout AWL --learners 2 --pi_mean 1 " + _MULTI),
}
# best3r = best3 on the README clock (only the compilation runs before the clock, as in the published code): no library start-up
# and no program priming before the clock, and the learner card and the world-model card make the first calls of their programs
# beside the actor's warm-up collection (--first_calls parc, TRACK XSLAYOUT).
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

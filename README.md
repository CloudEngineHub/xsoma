# XSoma

**Humanoid velocity tracking on rough terrain, learned in 1.24 seconds.** XSoma trains the Unitree G1 task of
[Holosoma](https://github.com/amazon-far/holosoma) with a learned world model: the policy improves by backpropagating
Holosoma's own reward through motions it imagines. **XSoma v2** builds on the v1 release (`v1` tag, `46 s` on 4 H100s)
with NablaEngine training physics, custom XLA FFI CUDA kernels for the imagined step and normalized layers, a mirror-tied
RMSNorm + Muon policy, faded early tracking shaping, deferred world-model gradients, and a persistent single-graph multi-GPU
`AWL` pipeline. On H100s it reaches Holosoma's FastSAC tracking bar in **1.24 seconds** on 4 GPUs (**1.27 s** on 3 GPUs,
**2.66 s** on 1 GPU; **2.86 s** on 1 GPU on the strict README clock) — `457×` faster than Holosoma FastSAC (`9.44 min`) and
`33×` faster than matched XSoma v1 on the exact same fine checkpoint grid (`40.79 s`), while finishing full 15-minute runs
with lower velocity error (`0.28–0.29 m/s` vs `0.31 m/s`) and fewer falls (`0.1–0.4%` vs `0.4%`).

Paper (v1): [XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://arxiv.org/pdf/2611.20452)
(Nico Bohlinger, Jan Peters, 2026), which presents XSoma together with [XMimic](https://github.com/nico-bohlinger/xmimic).
Please [cite it](#citation) if you use XSoma. For the original v1 release, see tag `v1` or run `python train.py` without `--form`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/time_to_target_dark.png">
  <img alt="Training time to Holosoma's FastSAC tracking bar on H100s: XSoma v2, XSoma v1, Holosoma FastSAC, and Holosoma PPO" src="figures/time_to_target.png">
</picture>

## What XSoma is

[Holosoma](https://github.com/amazon-far/holosoma) (Amazon FAR) trains a G1 to follow velocity commands, walking forward,
sideways and turning, on randomized rough terrain with PPO or FastSAC. XSoma keeps Holosoma's task and replaces the learner:

- **The same task.** Holosoma's rewards, terminations, commands, randomization, pushes and terrain, rewritten in JAX and
  checked step by step against Holosoma's own environment ([`tests/test_task_holosoma.py`](tests/test_task_holosoma.py)).
- **Learning through imagination.** XSoma learns a world model that predicts how the robot moves. The policy imagines its
  next second of motion in that model and improves by backpropagating Holosoma's exact reward and terrain height through it.
- **v2 speed & stability.** Replaces MuJoCo Warp with NablaEngine during training (keeping MuJoCo Warp for every evaluation),
  fuses the entire imagined-step tail and RMSNorm layers into custom XLA FFI CUDA kernels (`native/xtk.cpp`), adds
  left-right mirror symmetry, Muon on the policy, and faded early tracking shaping (`--track_dense 0.3`), and runs a
  persistent CUDA-graph `AWL` multi-GPU pipeline (`best2`–`best4`).

<p align="center"><img src="figures/xsoma.gif" width="720" alt="The G1 walking over rough ground and pits under an XSoma policy, following a sequence of velocity commands"></p>
<p align="center"><sub>The G1 driven by an XSoma policy following a smooth sequence of velocity commands over Holosoma's rough ground and pits, replayed in MuJoCo.</sub></p>

## Results

Every method trains on H100s on Holosoma's task (half-size terrain, as recommended for Holosoma's MuJoCo Warp backend), and
every checkpoint is evaluated identically in the pinned MuJoCo Warp evaluator (`2048` robots, 20 s deterministic episodes).

Because the published 15-second checkpoint grid cannot resolve sub-15 s runs, v2 times to target are measured on a **fine
checkpoint grid** (with 100% of saved checkpoints evaluated and strict post-hold stability checked over the following
15–30 s), alongside matched **XSoma v1** controls on the **exact same fine grid**. Separate full **15-minute runs** (15 s
grid, verified on both checkpoints and every training log row) provide the 15-minute learning curves and final quality.

| method | runs | time to target (s) | speedup | env steps to target | after 15 min: velocity error, falls |
|---|---|---|---|---|---|
| XSoma v2, 4 GPUs | 4 | **1.24 (1.19–1.39)** | **457×** | 0.65 M | 0.29 m/s, 0.2 % |
| XSoma v2, 3 GPUs | 4 | 1.27 (1.03–1.42) | 444× | 0.66 M | 0.29 m/s, 0.1 % |
| XSoma v2, 2 GPUs | 4 | 1.73 (1.68–1.88) | 327× | 0.49 M | 0.29 m/s, 0.3 % |
| XSoma v2, 1 GPU | 4 | 2.66 (2.66–2.67) | 213× | 0.34 M | 0.28 m/s, 0.4 % |
| XSoma v1, 4 GPUs | 8 | 46.0 (45.9–46.4) | 12.3× | 4.6 M | 0.31 m/s, 0.4 % |
| XSoma v1, 1 GPU | 5 | 150.2 (137.7–158.7) | 3.8× | 4.8 M | 0.33 m/s, 0.4 % |
| Holosoma FastSAC | 8 | 566.4 (526.2–649.2) | 1.0× | 39.7 M | 0.49 m/s, 0.4 % |
| Holosoma PPO | 4 | not within 60 min | – | – | 0.66 m/s, 25.5 % |

Times are means over runs (range in brackets), in seconds of training with start-up and compilation excluded.

- **The target** is Holosoma's own bar for FastSAC (its nightly test): `rew_tracking_lin_vel ≥ 0.95` and
  `rew_tracking_ang_vel ≥ 0.8`, held for 3 consecutive checkpoints with zero subsequent dips.
- **Clocks & fine-grid v1 control.** The default v2 forms (`--form best1`..`best4`, shown above) warm cuBLAS and run 20
  priming iterations before starting the training clock (`--lib_start 1 --prime 20`), reaching the target in **1.24 s**
  (4 GPUs), **1.27 s** (3 GPUs), **1.73 s** (2 GPUs), and **2.66 s** (1 GPU). On the **strict README clock** (compilation
  excluded, first runtime calls inside the clock), 1-GPU `best1` reaches the bar in **2.86 s** (`2.85–2.88 s`), and
  without `--track_dense 0.3` the strict README clock takes **1.74 s** (`best3r`, 3 GPUs), **2.08 s** (`best2`, 2 GPUs),
  **2.27 s** (`best4`, 4 GPUs), and **3.29 s** (`best1`, 1 GPU). Matched **XSoma v1** controls re-run on the **exact same
  fine grid** take **40.79 s** (4 GPUs) and **126.82 s** (1 GPU) — giving `33×` (4 GPUs) and `48×` (1 GPU, `44×` README
  clock) same-grid, same-machine speedups over v1. On the original 15-second grid, every v2 form passes from its first
  checkpoint (~15 s).
- **15-minute quality & stability.** Across full 15-minute runs (2 seeds each across 1–4 GPUs, 60/60 checkpoints evaluated),
  XSoma v2 finishes at **`0.28–0.29 m/s`** velocity error and **`0.1–0.4%`** falls (vs `0.31 m/s, 0.4%` for v1 4-GPU and
  `0.49 m/s, 0.4%` for FastSAC), with `≥ 99.1%` non-fall rate at every single evaluated checkpoint after minute 0.25 and
  zero collapses across all 400M+ training steps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning_curves_dark.png">
  <img alt="Learning curves over 15 minutes of training on H100" src="figures/learning_curves.png">
</picture>

<details>
<summary><b>Clock & fine-grid breakdown</b>: primed vs strict README clock, matched v1 fine grid</summary>

<br>

All rows below were measured on the same NVIDIA H100 80 GB SXM cluster node with 100% of checkpoints evaluated in MuJoCo Warp
and zero post-hold dips across the following 15–30 s (`STRICT HELD`):

| configuration | GPUs | clock | `--track_dense` | runs | strict held (s) | range (s) | it/s |
|---|---:|---|---:|---:|---:|---:|---:|
| `best4` (default) | 4 | primed | 0.3 | 4 | **1.24** | 1.19–1.39 | 251.9 |
| `best3` (default) | 3 | primed | 0.3 | 4 | **1.27** | 1.03–1.42 | 252.5 |
| `best2` (default) | 2 | primed | 0.3 | 4 | **1.73** | 1.68–1.88 | 126.7 |
| `best1` (default) | 1 | primed | 0.3 | 4 | **2.66** | 2.66–2.67 | 52.5 |
| `best1` | 1 | strict README | 0.3 | 4 | **2.86** | 2.85–2.88 | 52.6 |
| `best3r` | 3 | strict README | 0.0 | 4 | 1.74 | 1.64–1.86 | 232.2 |
| `best2` | 2 | strict README | 0.0 | 4 | 2.08 | 1.97–2.17 | 128.7 |
| `best4` | 4 | strict README | 0.0 | 4 | 2.27 | 2.25–2.28 | 229.9 |
| `best1` | 1 | strict README | 0.0 | 4 | 3.29 | 3.28–3.30 | 53.3 |
| Matched v1 (`AL`) | 4 | strict README | — | 2 | 40.79 | 40.31–41.27 | 24.4 |
| Matched v1 (`1GPU`) | 1 | strict README | — | 2 | 126.82 | 125.24–128.39 | 7.1 |

On the strict README clock without pre-clock priming, `best3r` (3 GPUs) beats `best4` (4 GPUs) because the second learner GPU
in `best4` pays ~0.5 s of first-call library initialization inside the clock; with default priming (`--lib_start 1 --prime 20`),
`best4` leads at `1.24 s`.

</details>

<details>
<summary><b>How we measured</b></summary>

<br>

- **Hardware.** v2 runs and matched v1 fine-grid / 15-minute controls ran on NVIDIA H100 80 GB SXM GPUs on the same cluster.
  Published v1 (15 s grid) and Holosoma FastSAC/PPO baseline files (H100 95 GB) remain in `results/`.
- **Baselines.** Holosoma `79ba714`, presets `g1_29dof_fast_sac` and `g1_29dof`, unmodified, on its MuJoCo Warp backend at
  terrain scale 0.5 with 4096 robots ([`tools/run_holosoma.sh`](tools/run_holosoma.sh)).
- **Evaluation.** Every checkpoint of every method drives 2048 robots for one 20-s deterministic episode each in the pinned
  MuJoCo Warp evaluator (`python -m xsoma.evaluate`, friction 0.8, terrain scale 0.5, identical seed).
- **Training time & clocks.** Both the **primed clock** (`--lib_start 1 --prime 20`, default in `best1`–`best4`) and the
  **strict README clock** (compilation excluded; first calls inside the clock) are measured and reported separately above.
  Holosoma's first-interval compile cost is subtracted as in v1 (`results/README.md`).
- **Data.** Every number and figure is computed from [`results/`](results/) by [`tools/make_figures.py`](tools/make_figures.py).

</details>

## What changed in v2

1. **Custom XLA FFI CUDA kernels (`native/xtk.cpp`, `xsoma/tailgen.py`, `xsoma/tailk.py`, `xsoma/lnk.py`).** Compiles the
   entire kinematics, terrain lookup, reward, and termination tail of each imagined step into one CUDA kernel per direction
   (`--kin 5`, 4.3× faster per step on H100), and fuses every RMSNorm/LayerNorm + activation layer (`--lnk 1`), paired with
   bf16 world-model matmuls (`--mm_bf16 all`) and deferred weight gradients (`--wm_defer 1`).
2. **NablaEngine training physics (`xsoma/sim.py`, `--physics nabla`).** Runs 4.57× faster per task step on H100 during
   collection; all evaluations remain in MuJoCo Warp.
3. **Leaner networks, Muon policy, mirror symmetry, and faded dense shaping.** 2048 envs, 50-step replay buffer, `512,512`
   RMSNorm world model, RMSNorm policy trained with Muon (`--pi_muon 1`, `--pi_batch 512`), mirror-tied policy
   (`xsoma/sym.py`, `--pi_sym 1`; untied after iteration 400 on 1 GPU via `--pi_sym_until 400`), and a faded early
   pseudo-Huber velocity-tracking term in imagination (`--track_dense 0.3`, enabled in all v2 forms; pass `--track_dense 0`
   to disable) whose weight fades to zero with the penalty curriculum so 15-minute runs optimize the exact published reward
   while cutting time-to-target by 11–14% and improving 4-GPU 15-minute stability.
4. **15-minute stability.** Linearly decaying policy and world-model learning rates (`--pi_lr_end 0.3`, `--wm_lr_end 0.2/0.25`)
   and staggered post-fall episode timeouts (`--stagger 1`) keep tracking high and collapse-free over full 15-minute runs.
5. **Persistent multi-GPU `AWL` layout (`xsoma/multi_gpu.py`, `best2`–`best4`).** Separates `actor | world model | learner(s)`
   with address-stable CUDA graphs (`--awl_persist 1 --awl_pipe 1`), predicted-step look-ahead (`--pi_ahead 1`), and
   2-learner gradient averaging (`best4`, `--learners 2 --pi_mean 1`). `best3r` runs `best3` on the strict README clock
   (`--lib_start 0 --prime 0 --warm_learn 0 --first_calls parc`).

## What we found on the way

These matter for anyone who trains on MuJoCo Warp or with Holosoma's MuJoCo model, with or without XSoma:

1. **MuJoCo Warp's height-map collision breaks down far from the map's center.** XSoma builds one height map per tile,
   which describes the same surface and is stable everywhere ([`tools/stress_sim.py`](tools/stress_sim.py)).
2. **Explicit contact pairs ignore friction randomization.** XSoma converts the G1 sole contact pairs into priority contacts
   with identical parameters so sole friction randomizes as intended ([`tests/test_scene.py`](tests/test_scene.py)).
3. **Model mismatches.** The MJCF limits hip-roll motors to 88 Nm (config says 139) and stretches the height map by
   `n/(n-1)` relative to the mesh; XSoma's physics and rewards use one consistent surface.

## How to run

Linux with NVIDIA GPUs and CUDA 12. Warp's PyPI wheel needs driver ≥ 580; on driver 570 install `warp_lang-1.19.0+cu12` from
[NVIDIA Warp releases](https://github.com/NVIDIA/warp/releases).

**1. Evaluation & v1 baseline environment (Python 3.11):**

```bash
pip install -r requirements.txt
```

**2. v2 fast training environment (Python 3.12 + NablaEngine 1.0.5 + nvcc 12.8):**

```bash
. tools/fast_env.sh                               # builds once under ~/.xm_fast and exports PY_TRAIN
bash run_best.sh best1 runs/x1_warm 0 0.15        # warm up compilation caches once
bash run_best.sh best1 runs/x1_fast 0 0.6         # 1 GPU fine-grid time-to-target + evaluation
bash run_best.sh best3r runs/x3r_fast 0 0.35      # 3 GPUs strict README clock (best3: primed clock)
bash run_best.sh best4 runs/x4_fast 0 0.35        # 4 GPUs (best2: 2 GPUs)
bash run_best.sh best1 runs/x1_15m 0 15           # full 15-minute run on 15 s grid + evaluation
```

`run_best.sh` builds `native/bin/libxtk.so` automatically if missing, trains in `$PY_TRAIN`, and evaluates every checkpoint
in the pinned Python 3.11 MuJoCo Warp environment.

**To reproduce v1:** run `python train.py` without `--form` (or check out tag `v1`):

```bash
python train.py --log_dir runs/xsoma
python train.py --layout AL --minutes 15 --log_dir runs/xsoma_4gpu
```

Checks, figures, and GIF:

```bash
JAX_PLATFORMS=cpu python tests/test_task_holosoma.py   # task equivalence vs Holosoma
JAX_PLATFORMS=cpu python tests/test_scene.py           # contacts and tiled height maps
JAX_PLATFORMS=cpu python tests/test_multi_gpu.py       # multi-GPU learners vs 1-GPU (4 emulated devices)
$PY_TRAIN tools/check_tail.py                          # imagined-step FFI CUDA kernel check & timing (GPU)
$PY_TRAIN tools/check_lnk.py                           # RMSNorm/LayerNorm FFI kernel check & timing (GPU)
$PY_TRAIN tools/check_nabla.py                         # NablaEngine vs MuJoCo Warp check & timing (GPU)
python tools/make_figures.py                           # regenerate README figures and tables from results/
```

<details>
<summary><b>Faithfulness and caveats</b></summary>

<br>

- **Training vs evaluation physics (v2).** v2 trains with NablaEngine 1.0.5 while every reported evaluation runs in the
  pinned MuJoCo Warp evaluator (`xsoma/evaluate.py`, friction 0.8, terrain scale 0.5).
- **Faded early shaping (`--track_dense 0.3`).** Adds a pseudo-Huber tracking term in imagination whose weight fades to zero
  with the penalty curriculum; pass `--track_dense 0` to match the pure unshaped Holosoma reward from iteration 0 (both
  numbers are reported in the clock breakdown table above).
- **Which Holosoma.** Both baselines ran Holosoma's MuJoCo Warp backend (`79ba714`, terrain scale 0.5, 4096 robots).
  Holosoma's Isaac Sim preset differs in contact model, friction, and actuator limits.
- **Clocks & checkpoint grids.** Fine-grid v2 numbers are always paired with matched fine-grid v1 controls and explicit
  clock labels (primed vs README), plus full 15-minute stability runs.

</details>

## Repository

```
train.py           entry point (--form best1..best4 / best3r, or v1 --layout)
run_best.sh        end-to-end v2 launcher (builds FFI kernels, trains & evaluates)
native/            custom CUDA XLA FFI kernels (xtk.cpp, build_xtk.sh)
xsoma/             task.py, sim.py (MuJoCo Warp & NablaEngine), fast.py, lean.py, tailgen.py, tailk.py, lnk.py,
                   sym.py, train.py, multi_gpu.py, nets.py, buffer.py, optim.py, evaluate.py
assets/            Holosoma's G1 MJCF (meshes: tools/download_meshes.sh)
docs/              holosoma_task.md: Holosoma's task, line by line
results/           per-run evaluation files behind every number and figure
figures/           light & dark figures and the GIF
tools/             fast_env.sh, kernel checks (check_tail/lnk/fast/flat/nabla), make_figures.py, rollout, GIF
tests/             CPU equivalence tests against Holosoma, MuJoCo, and multi-GPU learners
```

## Acknowledgements

- **[Holosoma](https://github.com/amazon-far/holosoma)** (Amazon FAR): the task, the robot model and both baselines that
  XSoma reimplements and compares against. Its FastSAC recipe is described in *Learning Sim-to-Real Humanoid Locomotion in
  15 Minutes* (Seo et al., [arXiv:2512.01996](https://arxiv.org/abs/2512.01996)).
- **[XMimic](https://github.com/nico-bohlinger/xmimic)**, and through it [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)
  by Fuyi Chen, [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) by Huy-Quang-Dao and
  [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) by Chong Zhang (ETH Zurich): the world model, the
  policy-learning recipe and much of the training code.
- **SuperMimic** (Liao et al., arXiv:2610.28480) for the method, and **Terrain-Grounded Imagination** (Heyrman and Hutter,
  [code](https://github.com/leggedrobotics/terrain-grounded-imagination)) for grounding imagination in exact terrain lookups.
  XSoma is an independent work, not affiliated with or endorsed by these authors.
- **[NablaEngine](https://github.com/sailab-ai/NablaEngine)** (Apache-2.0) for fast GPU rigid-body physics in v2, alongside
  [MuJoCo](https://mujoco.org), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp),
  [NVIDIA Warp](https://github.com/NVIDIA/warp) and [JAX](https://github.com/jax-ml/jax).

Licenses and notices of the code and model XSoma derives from: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you use XSoma in your research, please cite:

```bibtex
@misc{bohlinger2026xmimicxsoma,
  title  = {XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute},
  author = {Bohlinger, Nico and Peters, Jan},
  year   = {2026},
  url    = {https://arxiv.org/pdf/2611.20452}
}
```

XSoma learns Holosoma's task with SuperMimic's method, so please also cite them (see [Acknowledgements](#acknowledgements)).

## License

XSoma is released under the [MIT License](LICENSE). The parts derived from Holosoma (the task reimplementation and the
bundled G1 MJCF) are under the Apache License 2.0, and the G1 model derives from Unitree's BSD-3-Clause description
(see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

# XSoma

**Humanoid velocity tracking on rough terrain in 1.24 seconds.** XSoma v2 trains the Unitree G1 task of
[Holosoma](https://github.com/amazon-far/holosoma) to Holosoma's FastSAC bar in **1.24 s** on 4 H100s (**2.66 s** on 1 H100;
**2.86 s** on the strict README clock) — **33× faster than matched XSoma v1** (`40.79 s` on the same fine grid) and
**457× faster than Holosoma FastSAC** (`9.44 min`), while finishing 15-minute runs with lower velocity error (`0.28–0.29 m/s`)
and fewer falls (`0.1–0.4%`).

Paper (v1): [XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://arxiv.org/pdf/2611.20452)
(Nico Bohlinger, Jan Peters, 2026), alongside [XMimic](https://github.com/nico-bohlinger/xmimic). For the original v1
release, see tag `v1` or run `python train.py` without `--form`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/time_to_target_dark.png">
  <img alt="Training time to Holosoma's FastSAC tracking bar on H100s: XSoma v2, XSoma v1, Holosoma FastSAC, and Holosoma PPO" src="figures/time_to_target.png">
</picture>

<p align="center"><img src="figures/xsoma.gif" width="720" alt="The G1 walking over rough ground and pits under an XSoma policy, following a sequence of velocity commands"></p>
<p align="center"><sub>The G1 driven by an XSoma policy over Holosoma's rough ground and pits, replayed in MuJoCo.</sub></p>

## Results

Every checkpoint is evaluated identically in the pinned MuJoCo Warp evaluator (`2048` robots, 20 s deterministic episodes,
terrain scale 0.5). Target: Holosoma's FastSAC bar (`rew_tracking_lin_vel ≥ 0.95`, `rew_tracking_ang_vel ≥ 0.8`), held
for 3 consecutive checkpoints with zero subsequent dips.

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

- **Fine-grid v1 control:** matched v1 controls on the exact same fine grid and H100 SXM node take `40.79 s` (4 GPUs) and `126.82 s` (1 GPU) — **33×** and **48×** slower than v2 (`44×` on strict README clock).
- **15-minute stability:** across all 1–4 GPU 15-minute runs (60/60 checkpoints evaluated), v2 maintains ≥ 99.1% non-fall rate at every checkpoint after 15 s with zero collapses.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning_curves_dark.png">
  <img alt="Learning curves over 15 minutes of training on H100" src="figures/learning_curves.png">
</picture>

<details>
<summary><b>Clock &amp; fine-grid breakdown</b> (primed vs strict README clock, matched v1 fine grid)</summary>

<br>

All rows below ran on the same NVIDIA H100 80 GB SXM node with 100% of checkpoints evaluated in MuJoCo Warp and zero post-hold dips over the next 15–30 s:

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

`best1`–`best4` default to primed timing (`--lib_start 1 --prime 20`, warming cuBLAS and 20 iterations before starting the clock); `best3r` runs on the strict README clock (first runtime calls inside the clock).

</details>

<details>
<summary><b>How we measured &amp; caveats</b></summary>

<br>

- **Hardware:** v2 runs and matched v1 controls ran on NVIDIA H100 80 GB SXM GPUs; published v1 (15 s grid) and Holosoma baselines (`79ba714`, MuJoCo Warp backend, terrain scale 0.5, 4096 envs, H100 95 GB) remain in [`results/`](results/).
- **Training vs evaluation physics:** v2 trains with NablaEngine 1.0.5 while every reported evaluation runs in the pinned MuJoCo Warp evaluator (`xsoma/evaluate.py`, friction 0.8, terrain scale 0.5).
- **Faded early shaping (`--track_dense 0.3`):** adds a pseudo-Huber tracking term in imagination whose weight fades to 0 with Holosoma's penalty curriculum; pass `--track_dense 0` to disable (both are reported above).
- **MuJoCo Warp fixes (from v1):** tiled height maps for far-field collision stability ([`tools/stress_sim.py`](tools/stress_sim.py)), priority sole contacts so friction randomizes ([`tests/test_scene.py`](tests/test_scene.py)), and consistent height-map / MJCF surfaces.
- **Reproducibility:** every number and figure is generated from [`results/`](results/) by [`tools/make_figures.py`](tools/make_figures.py).

</details>

## What changed in v2

- **Custom XLA FFI CUDA kernels (`native/xtk.cpp`):** fuses the imagined-step kinematics, terrain lookup, reward, and termination tail into one CUDA kernel per direction (`--kin 5`, 4.3× faster/step on H100) and fuses every `RMSNorm`/`LayerNorm` + activation layer (`--lnk 1`), with bf16 WM matmuls and deferred weight gradients (`--wm_defer 1`).
- **NablaEngine training physics (`--physics nabla`):** 4.6× faster per task step on H100 during collection; evaluation stays on MuJoCo Warp.
- **Muon policy, mirror symmetry, & leaner networks:** `2048` envs, `50`-step buffer, `512,512` `RMSNorm` WM, `RMSNorm` policy trained with Muon (`--pi_muon 1`, batch 512), left-right weight-tied symmetry (`--pi_sym 1`), and faded early dense tracking shaping (`--track_dense 0.3`).
- **15-minute stability recipe:** decaying policy/WM learning rates, gradient gating, and staggered post-fall episode timeouts (`--stagger 1`).
- **Persistent multi-GPU `AWL` (`best2`–`best4`):** separates `Actor | World model | Learner(s)` (`252 it/s`, 10× higher than v1 `AL`) with persistent CUDA graphs, look-ahead policy evaluation (`--pi_ahead 1`), and 2-learner gradient averaging (`best4`).

## How to run

Linux with NVIDIA GPUs and CUDA 12 (Warp's PyPI wheel needs driver ≥ 580; on driver 570 install `warp_lang-1.19.0+cu12` from [NVIDIA Warp releases](https://github.com/NVIDIA/warp/releases)).

**1. Evaluation & v1 environment (Python 3.11):**

```bash
pip install -r requirements.txt
```

**2. v2 fast training environment (Python 3.12 + NablaEngine 1.0.5 + nvcc 12.8):**

```bash
. tools/fast_env.sh                          # builds once under ~/.xm_fast and exports PY_TRAIN
bash run_best.sh best4 runs/x4_warm 0 0.15   # warm up compilation caches once
bash run_best.sh best4 runs/x4_fast 0 0.35   # 4 GPUs fine-grid run + MuJoCo Warp evaluation
bash run_best.sh best1 runs/x1_fast 0 0.6    # 1 GPU (also best2, best3, best3r)
bash run_best.sh best4 runs/x4_15m 0 15      # full 15-minute run
```

**Original v1:** run `python train.py --layout AL --minutes 15 --log_dir runs/xsoma_4gpu` (or checkout tag `v1`).

<details>
<summary><b>Verification scripts, figures, and repository layout</b></summary>

<br>

```bash
JAX_PLATFORMS=cpu python tests/test_task_holosoma.py   # task equivalence vs Holosoma
JAX_PLATFORMS=cpu python tests/test_scene.py           # contacts and tiled height maps
JAX_PLATFORMS=cpu python tests/test_multi_gpu.py       # multi-GPU learners vs 1-GPU (4 emulated devices)
$PY_TRAIN tools/check_tail.py                          # imagined-step FFI CUDA kernel check & timing (GPU)
$PY_TRAIN tools/check_lnk.py                           # RMSNorm/LayerNorm FFI kernel check & timing (GPU)
$PY_TRAIN tools/check_nabla.py                         # NablaEngine vs MuJoCo Warp check & timing (GPU)
python tools/make_figures.py                           # regenerate README figures and tables from results/
```

```
train.py       entry point (--form best1..best4 / best3r, or v1 --layout)
run_best.sh    end-to-end v2 launcher (FFI build, train, MuJoCo Warp eval)
native/        custom CUDA XLA FFI kernels (xtk.cpp, build_xtk.sh)
xsoma/         task, NablaEngine & MuJoCo Warp sim, FFI kernels, sym.py, multi_gpu.py, train.py, evaluate.py
assets/        Holosoma G1 MJCF (meshes: tools/download_meshes.sh)
docs/          holosoma_task.md (line-by-line task specification)
results/       per-run evaluation files behind every number and figure
figures/       light & dark figures and the GIF
tools/         fast_env.sh, kernel checks, make_figures.py, rollout & GIF scripts
tests/         CPU equivalence tests
```

</details>

## Acknowledgements

Built on [Holosoma](https://github.com/amazon-far/holosoma) (Amazon FAR, arXiv:2512.01996), [XMimic](https://github.com/nico-bohlinger/xmimic)
(and through it [BlinkMimic](https://github.com/fuyichen0725/blinkmimic), [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack),
and [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)), SuperMimic (arXiv:2610.28480),
[Terrain-Grounded Imagination](https://github.com/leggedrobotics/terrain-grounded-imagination),
[NablaEngine](https://github.com/sailab-ai/NablaEngine) (Apache-2.0), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp),
and [JAX](https://github.com/jax-ml/jax). Full notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@misc{bohlinger2026xmimicxsoma,
  title  = {XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute},
  author = {Bohlinger, Nico and Peters, Jan},
  year   = {2026},
  url    = {https://arxiv.org/pdf/2611.20452}
}
```

## License

Released under the [MIT License](LICENSE). Parts derived from Holosoma (task reimplementation and bundled G1 MJCF) are
Apache-2.0, and the G1 model derives from Unitree's BSD-3-Clause description ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

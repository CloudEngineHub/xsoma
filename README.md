# XSoma

**Humanoid velocity tracking on rough terrain in 0.99 seconds.** XSoma v3 trains the Unitree G1 task of
[Holosoma](https://github.com/amazon-far/holosoma) to Holosoma's FastSAC bar in **0.99 s** on 4 H100s (**1.88 s** on 1 H100) —
**572× faster than Holosoma FastSAC** (`9.44 min`), **41× faster than matched XSoma v1** (`40.79 s`), and **1.25× faster
than XSoma v2** (`1.24 s`), evaluated identically in MuJoCo Warp with 8/8 seeds passing and zero subsequent dips.

Paper (v1): [XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://arxiv.org/pdf/2611.20452)
(Nico Bohlinger, Jan Peters, 2026), alongside [XMimic](https://github.com/nico-bohlinger/xmimic). Earlier releases are
tagged `v1` and `v2` (run `python train.py` without `--form` for the original v1 setup).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/time_to_target_dark.png">
  <img alt="Training time to Holosoma's FastSAC tracking bar on H100s: XSoma v3, v2, v1, Holosoma FastSAC, and Holosoma PPO" src="figures/time_to_target.png">
</picture>

<p align="center"><img src="figures/xsoma.gif" width="720" alt="XSoma rough-terrain locomotion on the Unitree G1"></p>
<p align="center"><sub>The Unitree G1 driven by an XSoma policy over Holosoma's rough ground and pits, replayed in MuJoCo.</sub></p>

## Results

Every checkpoint is evaluated identically in the pinned MuJoCo Warp evaluator (`2048` robots, 20 s deterministic episodes,
terrain scale 0.5). Target: Holosoma's FastSAC bar (`rew_tracking_lin_vel ≥ 0.95`, `rew_tracking_ang_vel ≥ 0.8`), held
for 3 consecutive checkpoints with zero subsequent dips.

| method | runs | time to target (s) | speedup | env steps to target | end velocity error, falls |
|---|---:|---:|---:|---:|---|
| **XSoma v3, 4 GPUs** (`best4`) | 8 | **0.99 (0.92–1.07)** | **572×** | 0.65 M | 0.30 m/s, 0.7 % (at 15 s) |
| **XSoma v3, 1 GPU** (`best1`) | 8 | **1.88 (1.82–2.25)** | **302×** | 0.46 M | 0.31 m/s, 1.3 % (at 17 s) |
| XSoma v2, 4 GPUs | 4 | 1.24 (1.19–1.39) | 457× | 0.65 M | 0.29 m/s, 0.2 % (at 15 min) |
| XSoma v2, 1 GPU | 4 | 2.66 (2.66–2.67) | 213× | 0.34 M | 0.28 m/s, 0.4 % (at 15 min) |
| XSoma v1, 4 GPUs | 8 | 46.0 (45.9–46.4) | 12.3× | 4.6 M | 0.31 m/s, 0.4 % (at 15 min) |
| XSoma v1, 1 GPU | 5 | 150.2 (137.7–158.7) | 3.8× | 4.8 M | 0.33 m/s, 0.4 % (at 15 min) |
| Holosoma FastSAC | 8 | 566.4 (526.2–649.2) | 1.0× | 39.7 M | 0.49 m/s, 0.4 % (at 15 min) |
| Holosoma PPO | 4 | not within 60 min | – | – | 0.66 m/s, 25.5 % (at 15 min) |

- **Throughput:** v3 reaches `321 it/s` on 4 H100s (`best4`) and `117 it/s` on 1 H100 (`best1`, **2.2×** faster than v2's `52.5 it/s`).
- **Matched v1 fine-grid controls** on the same H100 node take `40.79 s` (4 GPUs, **41×** slower) and `126.82 s` (1 GPU, **67×** slower).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning_curves_dark.png">
  <img alt="Learning curves on H100 GPUs" src="figures/learning_curves.png">
</picture>

<details>
<summary><b>How we measured &amp; caveats</b></summary>

<br>

- **Hardware:** v3, v2, and matched v1 fine-grid controls ran on NVIDIA H100 80 GB SXM GPUs; original v1 (15 s grid) and Holosoma baselines (`79ba714`, MuJoCo Warp backend, terrain scale 0.5, 4096 envs) are preserved in [`results/`](results/).
- **Training vs evaluation physics:** v3 trains with NablaEngine 1.0.5 while every reported evaluation runs in the untouched MuJoCo Warp evaluator (`xsoma/evaluate.py`, friction 0.8, terrain scale 0.5).
- **Clock & faded shaping:** `best1`–`best4` use primed timing (`--lib_start 1 --prime 20`, warming cuBLAS and 20 iterations before starting the clock) and curriculum-faded dense tracking (`--track_dense`, which decays to 0 with Holosoma's penalty curriculum) plus straight-through `close_feet_xy` gradient shaping with the official reward unchanged (`best3r` uses the strict unprimed README clock).
- **Opt-in hardware-ready presets:** `--form sim2real1` and `--form sim2real4` enable full rough terrain (`scale=1.0`), 0–30 ms substep delay, speed-limit torque tapering, jerk regularization, IMU noise, and wider domain randomization with zero overhead on `best*` (audit via [`tools/eval_sim2real.py`](tools/eval_sim2real.py)).
- **Reproducibility:** every number and figure is generated from [`results/`](results/) by [`tools/make_figures.py`](tools/make_figures.py).

</details>

## What changed in v3

- **Fused CUDA imagination & fast-math kernels (`native/xtk.cpp`, `xsoma/lnk.py`):** fused WM+tail imagined step (`XS_TAIL_WM=1`), vectorized 2-warp `uint4` RMSNorm+ELU (`XS_LNK_CPT=8`), bf16 ELU activations, 2-sole contact pruning, and `--fuse_iter 2` fused 1-GPU iteration loop (`117 it/s` on 1 H100, `321 it/s` on 4 H100s).
- **Polar-5 Symblock Muon & mirror-tied WM:** 5-step Polar Express Newton-Schulz orthogonalization (`--ns_polar 1`) with mirror-tied world model (`--wm_sym 1` on 1–2 GPUs) and symmetry-aware block Muon updates.
- **Faster convergence without changing the official reward:** curriculum-faded imagined discount (`--pi_gam 1.020–1.025`), straight-through `close_feet_xy` gradient surrogate (`--close_feet_st 0.025`), and early dense tracking (`--track_dense 0.50–0.60`).
- **Auto-tuned across GPU architectures:** `train.py` automatically configures XLA device-description preloading (`native/xmdev.cpp`), Triton GEMM, and FFI block widths for Hopper (H100/H200), Blackwell, Ada, and Ampere GPUs.

## How to run

Linux with NVIDIA GPUs and CUDA 12 (Warp's PyPI wheel needs driver ≥ 580; on driver 570 install `warp_lang-1.19.0+cu12` from [NVIDIA Warp releases](https://github.com/NVIDIA/warp/releases)).

**1. Evaluation & v1 environment (Python 3.11):**

```bash
pip install -r requirements.txt
```

**2. v3 fast training environment (Python 3.12 + NablaEngine 1.0.5 + nvcc 12.8):**

```bash
. tools/fast_env.sh                          # builds once under ~/.xm_fast and exports PY_TRAIN
bash run_best.sh best4 runs/x4_warm 0 0.15   # warm up compilation caches once
bash run_best.sh best4 runs/x4_fast 0 0.30   # 4 GPUs fine-grid run + MuJoCo Warp evaluation
bash run_best.sh best1 runs/x1_fast 0 0.35   # 1 GPU (also best2, best3, best3r, sim2real1, sim2real4)
bash run_best.sh best4 runs/x4_15m 0 15      # full 15-minute run
```

**Original v1:** run `python train.py --layout AL --minutes 15 --log_dir runs/xsoma_4gpu` (or checkout tag `v1`).

<details>
<summary><b>Verification scripts and repository layout</b></summary>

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
train.py       entry point (--form best1..best4 / best3r / sim2real1 / sim2real4, or v1 --layout)
run_best.sh    end-to-end v3 launcher (FFI build, train, MuJoCo Warp eval)
native/        custom CUDA XLA FFI kernels (xtk.cpp, xmdev.cpp, build_xtk.sh)
xsoma/         task, NablaEngine & MuJoCo Warp sim, FFI kernels, sym.py, multi_gpu.py, train.py, evaluate.py
assets/        Holosoma G1 MJCF (meshes: tools/download_meshes.sh)
docs/          holosoma_task.md (line-by-line task specification)
results/       per-run evaluation files behind every number and figure
figures/       light & dark figures and the GIF
tools/         fast_env.sh, kernel checks, make_figures.py, eval_sim2real.py, rollout & GIF scripts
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

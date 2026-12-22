# Results

Every number and figure in the README comes from the files here (`python tools/make_figures.py`).

```
results/<method>/<run>/eval.jsonl        one record per checkpoint (xsoma/evaluate.py)
results/xsoma*/<run>/log.jsonl           XSoma's training log
results/xsoma*/<run>/config.json         the run's full configuration
results/<fast_sac|ppo>*/<run>/train_log.csv  the training time Holosoma logs ("Total time") per logged iteration
```

Time is training time, start-up and one-time compilation excluded, as in XMimic. XSoma compiles before its training clock
starts, and `log.jsonl` records both its clocks. Holosoma compiles inside its training loop, so each checkpoint's time is the
logged training time at its iteration, minus the extra time of the first logged interval, in which the compilation happens
(about 12 s for FastSAC, 0.3 s for PPO). `tools/make_figures.py` does both (`training_seconds`).

### v4, v3, v2, and matched fine-grid v1 results (NVIDIA H100 80 GB SXM)

- `xsoma_v4_1gpu`, `xsoma_v4_4gpu` (8 seeds each, seeds 10–17): fine-grid time-to-target runs of `--form best1` and
  `--form best4` evaluated in the untouched MuJoCo Warp evaluator (`xsoma/evaluate.py`).
- `xsoma_v4_4gpu_15m` (seed 10): full 15-minute run of `--form best4` on the 15-second checkpoint grid (`log.jsonl`
  subsampled at stride 20, keeping index 0 and the final line, preserving the exact `wall_s - train_s` startup offset).
- `xsoma_v4_4gpu_readme` (4 seeds, seeds 10–13): strict unprimed README-clock runs of `--form best4r` (`--first_calls parc`).
- `xsoma_v3_1gpu`, `xsoma_v3_4gpu` (8 seeds each, seeds 10–17): fine-grid time-to-target runs of XSoma v3.

- `xsoma_v2_1gpu` .. `xsoma_v2_4gpu` (4 seeds each): fine-grid time-to-target runs of `--form best1`..`best4` (default primed
  clock with `--track_dense 0.3`), with 100% of saved checkpoints evaluated in the pinned MuJoCo Warp evaluator
  (`xsoma/evaluate.py`) and zero post-hold dips over the following 15–30 s.
- `xsoma_v2_1gpu_readme` .. `xsoma_v2_4gpu_readme` (4 seeds each): strict README-clock fine-grid runs (first runtime calls
  inside the clock; `best1` with `--track_dense 0.3`, `best2`/`best3r`/`best4` with `--track_dense 0`).
- `xsoma_v2_1gpu_15m` .. `xsoma_v2_4gpu_15m` (2 seeds each): full 15-minute runs of `--form best1`..`best4` on the 15-second
  checkpoint grid (60 checkpoints evaluated per run; `log.jsonl` subsampled at stride 20 for repository size while preserving
  exact startup offset).
- `xsoma_v1_1gpu_fine`, `xsoma_v1_4gpu_fine` (2 seeds each): matched XSoma v1 controls (`1GPU` and `AL`) run on the exact
  same fine checkpoint grid and H100 80 GB SXM hardware as v2.

### Published v1 and Holosoma baselines (NVIDIA H100 95 GB)

Each trained for at least 15 minutes with a checkpoint about every 15 s: `xsoma` (v1 defaults on one GPU), `xsoma_2gpu`,
`xsoma_3gpu` and `xsoma_4gpu` (`python train.py --layout AL` on two to four GPUs), `fast_sac` and `ppo` (Holosoma `79ba714`,
presets `g1_29dof_fast_sac` and `g1_29dof` on its MJWarp backend at terrain scale 0.5, 4096 envs, unmodified, run as
`tools/run_holosoma.sh` does; checkpoints converted with `tools/holosoma_ckpt.py`). Longer runs: `fast_sac_full` (FastSAC's
whole 50,000-iteration schedule) and `ppo_full` (PPO's first hour: does not reach the target within it).

An evaluation record (`xsoma/evaluate.py`; 2048 robots, one 20-s episode each, the policy's mean action, training's
randomization with the soles' friction at 0.8, terrain scale 0.5, penalties at full weight, the same seed for every checkpoint):

| key | meaning |
|---|---|
| `wall_s` | the checkpoint's wall-clock time since the run's launch (s), start-up and compilation included (not used for the comparison) |
| `steps` | env steps (XSoma) or iterations (Holosoma) at the checkpoint |
| `rew_<term>` | Holosoma's `Episode/rew_<term>`: the episode's sum of the weighted term, divided by 20 s, averaged over episodes |
| `len` | mean episode length (policy steps, at most 1001) |
| `success` | share of episodes without a fall (a contact on the pelvis, hips or shoulders) |
| `err_v`, `err_w` | mean velocity-tracking errors while upright: ‖commanded − actual planar velocity‖ (m/s), |commanded − actual yaw rate| (rad/s) |

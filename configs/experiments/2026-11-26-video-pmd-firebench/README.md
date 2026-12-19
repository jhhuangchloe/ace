# Video PMD on FireBench (V3 baseline + per-channel OU)

This experiment runs the X-SHiELD two-block model (`../2026-10-15-video-pmd-two-block-v3-baseline/video_train_ou.yaml`: V3 learned baseline, per-channel endpoint-pinned OU r-kernel, V3 detail baseline, no vortex shift) on FireBench wildfire LES. The dataset choice is explained in `../2026-10-15-video-pmd-two-block-v3-baseline/blastnet_dataset_recommendation.md`.

## Task

| | Input | Output |
|---|---|---|
| Time | 2 frames, t and t + 8 s | 9 frames at 1 s spacing, endpoints included |
| Space | 4 m grid, patch 56 × 60 cells | 1 m grid, 224 × 240 cells (224 m streamwise × 240 m lateral) |
| Channels | `u_10m`, `v_10m`, `theta_10m`, `fire_temp_excess` (max(T_s − 283.15 K, 0) at the ground, log1p), `theta_1p5m` | the same 5 |

## Pipeline

| Step | What | Status |
|---|---|---|
| 1 | `../2026-10-15-…/download_firebench.py`: `gs://firebench/agl/v2024.04` → `/data/pmd/firebench/agl_v2024.04` (117 cases, ~525 GB) | running, tmux `firebench` windows 0–2 |
| 2 | `convert_firebench.py --stats`: `/data/pmd/firebench/pmd_v1/{train,val,test}_{fine,coarse}.zarr` plus `norm_stats.json` | runs automatically after step 1 (`after_download.sh`, window `convert`) |
| 3 | `make_config.py`: writes `video_train_firebench_v3_ou.yaml` | done, but with **placeholder** calibration |
| 4 | **Train V3 on FireBench**: `~/Projects/v3` (upstream https://github.com/prs-eth/v3, branch `firebench-adapt`, conda env `v3`), then export it → `/data/pmd/v3_baseline/v3_firebench.pt` | code ready; smoke-tested (20 steps; the PyTorch port matches JAX to 2e-5). Full run not started |
| 5 | `r_statistics.py` and `fit_r_kernel.py` → `calibration.json` | needs step 4 |
| 6 | `python -I make_config.py calibration.json` → final config, then train PMD | needs step 5 |

### Commands for steps 4–6 (run from the repo roots shown)

```bash
# 4a. Train V3. Run in ~/Projects/v3 with the v3 env. Defaults are the climate recipe:
#     100k iterations, 8 patches of 56x60 per GPU, 2048 targets each, lr 2e-4 cosine.
#     The climate run peaked at ~27 GiB per GPU, about 1.5 days on 2 GPUs. Resumable.
CUDA_VISIBLE_DEVICES=0,1 python -u train_firebench.py --out-dir /data/pmd/runs/v3-firebench
#     Or, on GPUs 0-3 reserved by hold_gpus.py: train_v3.sh stops the holder, trains,
#     restarts the holder (tmux window 0:1) however training ends, then runs 4b on CPU.
bash configs/experiments/2026-11-26-video-pmd-firebench/train_v3.sh   # from the ace root

# 4b. Export (v3 env, in ace), convert (fme env, in ace), and check the port against JAX
V3_DATA_MODULE=firebench_data python scripts/v3_baseline/export_params_npz.py \
    /data/pmd/runs/v3-firebench/best.pkl /data/pmd/v3_baseline/params_firebench.npz
python scripts/v3_baseline/convert_checkpoint.py \
    /data/pmd/v3_baseline/params_firebench.npz /data/pmd/v3_baseline/v3_firebench.pt
(cd ~/Projects/v3 && JAX_PLATFORMS=cpu python check_port.py \
    /data/pmd/runs/v3-firebench/best.pkl /data/pmd/v3_baseline/ref_firebench.npz)
python scripts/v3_baseline/check_against_jax.py \
    /data/pmd/v3_baseline/v3_firebench.pt /data/pmd/v3_baseline/ref_firebench.npz

# 5. Calibration. One command does all of step 5 plus step 6's make_config (one GPU,
#    CUDA_VISIBLE_DEVICES, default 0): writes calibration.json and the final config.
python -I configs/experiments/2026-11-26-video-pmd-firebench/calibrate.py
#    By hand (fme env, in ace). Uses the placeholder config, which already points
#    at v3_firebench.pt. Put the printed r/d sigma and OU lengths into calibration.json:
#    {"r_sigma_data_by_channel": {...}, "d_sigma_data_by_channel": {...},
#     "r_kernel_length_scale_by_channel": {...}}
python scripts/v3_baseline/r_statistics.py \
    configs/experiments/2026-11-26-video-pmd-firebench/video_train_firebench_v3_ou.yaml \
    /data/pmd/v3_baseline/r_cov_firebench.npz
python scripts/v3_baseline/fit_r_kernel.py /data/pmd/v3_baseline/r_cov_firebench.npz

# 6. Final config, then train PMD (fme env, from the ace repo root)
python -I configs/experiments/2026-11-26-video-pmd-firebench/make_config.py configs/experiments/2026-11-26-video-pmd-firebench/calibration.json
python -m fme.downscaling.video_train configs/experiments/2026-11-26-video-pmd-firebench/video_train_firebench_v3_ou.yaml
#    Or, on GPUs 0-3 reserved by hold_gpus.py (stops and restores the holders, resumable):
bash configs/experiments/2026-11-26-video-pmd-firebench/train_pmd.sh

# 7. Comparison run: V3 + flat (independent, endpoint-pinned r noise), same model,
#    calibration and data, 20 epochs, experiment_dir .../video-pmd-firebench-v3-flat.
python -I configs/experiments/2026-11-26-video-pmd-firebench/make_config.py configs/experiments/2026-11-26-video-pmd-firebench/calibration.json --flat
bash configs/experiments/2026-11-26-video-pmd-firebench/train_pmd_flat.sh          # GPUs free now
WAIT=1 bash configs/experiments/2026-11-26-video-pmd-firebench/train_pmd_flat.sh   # queue behind the OU run

# 8. RSTT-S baseline (deterministic space-time SR), two stages as for X-SHiELD
#    (../2026-10-30-stvsr-rstt-baseline): pseudo-temporal pretraining (14 epochs), then
#    fine-tuning on real clips (21 epochs) = the X-SHiELD runs' 2.6M + 3.9M training
#    patches. Same data, patches, GPUs and holder handling as the PMD runs. Both
#    stages use global batch 96 (24 per GPU, ~72 GB each; X-SHiELD: 64 / 32) with
#    lr scaled by sqrt(batch ratio): 2.45e-4 pretraining, 3.46e-4 fine-tuning.
#    Validation/test load in the main process: persistent eval loader workers ran
#    the host out of RAM at batch 128 (earlyoom kill, 2026-12-14).
python -I configs/experiments/2026-11-26-video-pmd-firebench/make_rstt_config.py
bash configs/experiments/2026-11-26-video-pmd-firebench/train_rstt.sh          # GPUs free now
WAIT=1 bash configs/experiments/2026-11-26-video-pmd-firebench/train_rstt.sh   # queue behind a PMD run

# 9. Small test inference for the PMD runs (V3 + OU, V3 + flat; best.ckpt, EMA): test
#    fires u18/ramp0 and u18/ramp15, clips at frames 72 and 80, 4 members, full domain
#    tiled into 56 x 60 patches, coarse block in fine units. One GPU (GPU=7 default),
#    one run per model and fire -> /data/pmd/runs/eval-firebench-v3-<model>/.
python -I configs/experiments/2026-11-26-video-pmd-firebench/make_inference_config.py
bash configs/experiments/2026-11-26-video-pmd-firebench/run_inference_small.sh
#    Full test set (all 13 u18 fires, 18 clips each = frames 0-144, 4 members): V3 + OU
#    on GPU 0 and V3 + flat on GPU 1 at once, fires one after another (PAIRS to change).
python -I configs/experiments/2026-11-26-video-pmd-firebench/make_inference_config.py --full
bash configs/experiments/2026-11-26-video-pmd-firebench/run_inference_full.sh
#    RSTT-S on the same full test set (1 member, deterministic; fine-tuned best.ckpt)
#    -> /data/pmd/runs/eval-firebench-rstt/:
PAIRS="0:rstt" bash configs/experiments/2026-11-26-video-pmd-firebench/run_inference_full.sh

# 10. Interp-baseline PMD runs: the same two-block PMD as steps 6-7 with the plain
#     interpolation baseline (linear in time, bicubic in space) in place of V3, with flat
#     and with OU r noise, 20 epochs each. Own calibration (no V3: larger, longer-
#     correlated residuals); CPU, ~30 min. Then both runs one after the other, queued
#     behind any training on GPUs 0-3 (e.g. RSTT), same holder handling.
python -I configs/experiments/2026-11-26-video-pmd-firebench/calibrate_interp.py
bash configs/experiments/2026-11-26-video-pmd-firebench/train_interp.sh
```

**V3 adaptation** (branch `firebench-adapt` of `~/Projects/v3`):
- `models/rvrt_jax/rvrt.py` skips optical flow for a single 2-frame clip and loads the deformable-attention CUDA extension lazily (not needed for 2 frames).
- `firebench_data.py` provides the windows and patches, plus the normalization that the export script stores in the checkpoint.
- `train_firebench.py` trains with the field decoded exactly as `fme.downscaling.v3_baseline` decodes it.
- `check_port.py` writes the JAX reference for `check_against_jax.py`.
- On these Blackwell GPUs, JAX 0.5.3 compiles PTX through the driver because the system `ptxas` (CUDA 11.8) is too old. That works but slows compilation.

Validation uses u10 (`--val-split val`), which is converted only after the download finishes.

## Data notes

- **Grid mapping:**
  - latitude ← streamwise x (1528 m, inflow/outflow);
  - longitude ← lateral y (252 m, periodic);
  - 0.001 pseudo-degrees per metre, centred on the equator;
  - time is the real 1 s spacing on 2000-01-01, so the calendar features are ~constant.
- **Coarse grid:** the exact 4×4 box mean of the fine grid (`twoblock.D`).
- **Store layout:** dims are `(time, case, latitude, longitude)`, because the async zarr reader slices axis 0 as time. The config has one `isel: {case: i}` entry per fire.
- **Long cases:** all cases are truncated to 151 frames (t = 250–400 s). The 7 cases that run to 551 frames keep frames 151–550 in the raw stores, unused for now.
- **Known caveats:**
  - `theta_1p5m` sits inside the flames (std 72 K, range ~230–1020 K, train sample of 10 cases), so it is heavy-tailed, and the < 283 K values look like immersed-boundary artefacts.
  - `fire_temp_excess` has a ~1 K background, not exact zeros.
- **Checked:** the repo's `PairedDataLoaderConfig.build_video` loads the converted stores (5 cases → 715 clips; fine `(9, 1528, 252)`, coarse `(9, 382, 63)`, factor 4, no NaNs). The env's installed `fme` package is stale, so run everything from the repo root, or with `PYTHONPATH` set to it.

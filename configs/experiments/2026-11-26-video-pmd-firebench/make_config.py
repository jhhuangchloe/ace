"""Write video_train_firebench_v3_ou.yaml: two-block video PMD with a learned V3
temporal baseline and a per-channel endpoint-pinned OU r-kernel, on FireBench; or,
with --flat, video_train_firebench_v3_flat.yaml: the same model with independent
("flat", per-frame white) r noise instead of OU, as the comparison run. With --interp,
the same two runs with the plain interpolation baseline instead of V3 (linear in time,
bicubic in space: two_block_spatial_upsample bicubic):
video_train_firebench_interp_ou.yaml and (with --flat too) ..._interp_flat.yaml.

Same model as ../2026-10-15-video-pmd-two-block-v3-baseline/video_train_ou.yaml
(V3 + OU, no vortex shift), with the data, channels, normalization and calibration
swapped for FireBench. The per-case data entries (one ``isel: {case: i}`` per fire, so
clips never span two fires) are generated here rather than written by hand.

Inputs:
- /data/pmd/firebench/pmd_v1/norm_stats.json  (convert_firebench.py --stats)
- calibration.json (optional, this folder): ``r_sigma_data_by_channel``,
  ``d_sigma_data_by_channel`` and ``r_kernel_length_scale_by_channel`` measured with
  the FireBench V3 baseline (scripts/v3_baseline/r_statistics.py and fit_r_kernel.py
  run on the placeholder config this script writes without it).

    python -I make_config.py                  # placeholders for the calibration
    python -I make_config.py calibration.json # final config
    python -I make_config.py calibration.json --flat  # the V3 + flat comparison run
    python -I make_config.py --interp                 # placeholder (calibrate_interp.py)
    python -I make_config.py calibration_interp.json --interp         # interp + OU
    python -I make_config.py calibration_interp.json --interp --flat  # interp + flat

The interp runs have their own calibration (calibration_interp.json,
calibrate_interp.py): without V3, r is the residual from linear interpolation and d the
detail beyond the bicubic base, both larger than after V3, with longer correlations.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pmd/firebench/pmd_v1"
# Per variant: output yaml, experiment_dir, max_epochs, run name.
VARIANTS = {
    "ou": dict(
        yaml="video_train_firebench_v3_ou.yaml",
        exp_dir="/data/pmd/runs/video-pmd-firebench-v3-ou",
        max_epochs=40,
        name="firebench-two-block-v3-ou",
    ),
    # V3 + flat: identical except r_kernel independent (and no OU lengths), 20 epochs.
    "flat": dict(
        yaml="video_train_firebench_v3_flat.yaml",
        exp_dir="/data/pmd/runs/video-pmd-firebench-v3-flat",
        max_epochs=20,
        name="firebench-two-block-v3-flat",
    ),
    # Interpolation baseline (linear in time, bicubic in space) instead of V3, with OU
    # or flat r noise; 20 epochs each, like the V3 + flat run.
    "interp_ou": dict(
        yaml="video_train_firebench_interp_ou.yaml",
        exp_dir="/data/pmd/runs/video-pmd-firebench-interp-ou",
        max_epochs=20,
        name="firebench-two-block-interp-ou",
    ),
    "interp_flat": dict(
        yaml="video_train_firebench_interp_flat.yaml",
        exp_dir="/data/pmd/runs/video-pmd-firebench-interp-flat",
        max_epochs=20,
        name="firebench-two-block-interp-flat",
    ),
}
V3_CKPT = "/data/pmd/v3_baseline/v3_firebench.pt"
NAMES = ["u_10m", "v_10m", "theta_10m", "fire_temp_excess", "theta_1p5m"]
N_CASES = {"train": 91, "val": 13, "test": 13}
# Placeholders until calibration.json exists: sigma 1.0 is the EDM default; 0.25 is
# within the range fitted for X-SHiELD (0.2-0.375). Do NOT train with these.
PLACEHOLDER = {
    "r_sigma_data_by_channel": {n: 1.0 for n in NAMES},
    "d_sigma_data_by_channel": {n: 1.0 for n in NAMES},
    "r_kernel_length_scale_by_channel": {n: 0.25 for n in NAMES},
}


def _entries(split: str, res: str) -> str:
    lines = []
    for i in range(N_CASES[split]):
        lines += [
            f"    - data_path: {DATA}",
            f"      file_pattern: {split}_{res}.zarr",
            "      engine: zarr",
            f"      isel: {{case: {i}}}",
        ]
    return "\n".join(lines)


def _data(split: str, time_stride: int, batch_size: int) -> str:
    return f"""  n_timesteps: 9
  time_stride: {time_stride}
  fine:
{_entries(split, "fine")}
  coarse:
{_entries(split, "coarse")}
  batch_size: {batch_size}
  # per rank. 4 per rank (16 in all) used ~48 GB of the host's 96 GB RAM, and starting
  # the test loader's workers after epoch 1 pushed it under earlyoom's 10% limit
  # (rank killed, 2026-11-30). 1 per rank, as in the X-SHiELD 4-GPU runs.
  num_data_workers: 1
  strict_ensemble: false
  lat_extent:
    start: -88
    stop: 88
  lon_extent:
    start: 0
    stop: 360"""


def _block(d: dict, indent: int = 4) -> str:
    return "\n".join(f"{' ' * indent}{k}: {v}" for k, v in d.items())


def main() -> int:
    stats = json.load(open(os.path.join(DATA, "norm_stats.json")))
    flags = {"--flat", "--interp"}
    args = [a for a in sys.argv[1:] if a not in flags]
    flat = "--flat" in sys.argv[1:]
    interp = "--interp" in sys.argv[1:]
    kernel = "flat" if flat else "ou"
    variant = f"interp_{kernel}" if interp else kernel
    v = VARIANTS[variant]
    calib_path = args[0] if args else None
    if flat and not calib_path:
        raise SystemExit("--flat needs a calibration file (no placeholder flat config)")
    calib = json.load(open(calib_path)) if calib_path else PLACEHOLDER
    missing = [k for k in PLACEHOLDER if k not in calib]
    if missing:
        raise SystemExit(f"{calib_path} lacks {missing}")
    status = (
        f"calibrated from {os.path.basename(calib_path)}"
        if calib_path
        else "PLACEHOLDER calibration (sigma 1.0, OU 0.25): only for running the "
        "calibration scripts, NOT for training"
    )
    # The baseline: the learned V3, or (--interp) the plain interpolation baseline,
    # linear in time and bicubic (mean-preserving) in space.
    baseline = (
        "  two_block_spatial_upsample: bicubic"
        if interp
        else f"  v3_baseline_checkpoint: {V3_CKPT}\n  v3_detail_baseline: true"
    )
    v3_note = (
        "Baseline: linear-in-time interpolation of the bicubic (mean-preserving) "
        "upsampled\n# coarse endpoints; no V3."
        if interp
        else f"V3: {V3_CKPT} must be a V3 trained on these 5 channels (see README.md)."
    )
    base_name = "interpolation baseline (linear in time, bicubic in space)"
    if variant == "ou":
        r_noise = f"""  r_kernel: ou
  r_kernel_length_scale_by_channel:
{_block(calib["r_kernel_length_scale_by_channel"])}"""
        what = "V3 learned baseline + per-channel OU r-kernel"
    elif variant == "interp_ou":
        r_noise = f"""  r_kernel: ou
  r_kernel_length_scale_by_channel:
{_block(calib["r_kernel_length_scale_by_channel"])}"""
        what = f"{base_name} + per-channel OU r-kernel"
    elif variant == "interp_flat":
        r_noise = "  r_kernel: independent"
        what = f"{base_name} + independent (flat) r-kernel"
    else:
        # Independent per-frame r noise, still pinned to 0 at the endpoints. The r/d
        # sigmas are per-frame marginal stds, so the same calibration applies.
        r_noise = "  r_kernel: independent"
        what = "V3 learned baseline + independent (flat) r-kernel; comparison run"
    yaml = f"""# GENERATED by make_config.py -- edit that script, not this file.
# Two-block video PMD ({what}) on FireBench.
# Calibration: {status}.
#
# Task: 2 coarse (4 m) endpoint frames 8 s apart in -> 9 fine (1 m) frames at 1 s out.
# Grid: latitude <- streamwise x (1528 fine / 382 coarse), longitude <- lateral y
# (252 / 63, periodic). Patches: 56 x 60 coarse = 224 m x 240 m.
# Data: /data/pmd/firebench/pmd_v1 (convert_firebench.py). Split by wind folder:
# train u6 u8 u12 u14 u16 u20 u22 (91 fires), val u10 (13), test u18 (13); every fire
# is its own dataset, so clips never span two fires. Train clips start every frame
# (time_stride 1): 91 x 143 = 13,013 clips, each tiled into 7 x 2 = 14 overlapping
# 56 x 60 patches, so one epoch = 182,182 patches = 22,778 steps at batch 8 (~8.2 h on
# 4 GPUs, measured 2026-11-29); val/test every 8 frames.
# Normalization: train split, {stats['fine']['n_cases']} cases, every
# {stats['frame_step']}th frame (norm_stats.json); fire_temp_excess in log1p(K) space.
# {v3_note}
experiment_dir: {v["exp_dir"]}
max_epochs: {v["max_epochs"]}
validate_using_ema: true
validate_interval: 2
test_interval: 10
max_val_batches: 8
max_test_batches: 8
generate_n_samples: 1
log_loss_vs_noise: true
logging:
  log_to_screen: true
  log_to_wandb: false
  log_to_file: true
  project: ace-temporal-interp
  name: {v["name"]}
  entity: ai2cm
optimization:
  lr: 0.0001
ema:
  decay: 0.9999
coarse_patch_extent_lat: 56
coarse_patch_extent_lon: 60
# batch_size is global across ranks: 4 GPUs x 2 clips (train_pmd.sh), as in the
# X-SHiELD 4-GPU run (video_train_ou_vortex_bs8_4gpus.yaml, ~75 GB/GPU at 44 x 72).
train_data:
{_data("train", 1, 8)}
validation_data:
{_data("val", 8, 8)}
test_data:
{_data("test", 8, 8)}
model:
  n_timesteps: 9
  model_channels: 128
  n_heads: 8
  num_freqs: 4
  backbone: simple
  noise_embedding_type: positional
  channel_mult: [1, 2, 2, 2, 2]
  num_blocks: 2
  attention_levels: [3, 4]
  sigma_min: 0.002
  sigma_max: 150.0
  churn: 0.0
  num_diffusion_generation_steps: 50
  endpoints_observed: false
  coarse_endpoints_only: true
  two_block: true
{r_noise}
  d_kernel: independent
{baseline}
  r_sigma_data_by_channel:
{_block(calib["r_sigma_data_by_channel"])}
  d_sigma_data_by_channel:
{_block(calib["d_sigma_data_by_channel"])}
  log_transform_channels:
    fire_temp_excess: {stats["log_scales"]["fire_temp_excess"]}
  out_names:
{chr(10).join(f"    - {n}" for n in NAMES)}
  normalization:
    means:
{_block(stats["fine"]["means"], 6)}
    stds:
{_block(stats["fine"]["stds"], 6)}
  coarse_normalization:
    means:
{_block(stats["coarse"]["means"], 6)}
    stds:
{_block(stats["coarse"]["stds"], 6)}
"""
    out_yaml = os.path.join(HERE, v["yaml"])
    with open(out_yaml, "w") as f:
        f.write(yaml)
    print(f"wrote {out_yaml} ({status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

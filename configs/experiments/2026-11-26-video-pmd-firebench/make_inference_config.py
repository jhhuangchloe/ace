"""Write test-set inference configs for the two finished PMD runs (V3 + OU, V3 + flat)
and, for the full test set, the RSTT-S baseline (fine-tuned, best.ckpt), one per model
and fire:
- small (default): test_inference_small_<model>_<case>.yaml, a first look;
- --full: inference_full/test_inference_full_<model>_<case>.yaml, the whole test set.

fme.downscaling.video_inference writes one zarr indexed by time, and every FireBench
fire has the same time axis, so each run covers one fire. The subset is small on
purpose (a first look, not the full test set): 2 test fires (u18, wind 18 m/s), clips
starting at frames 72 and 80 (2 tumbling 9-frame clips while the fire is spreading;
written frames 72-87, frame 88 is the second clip's end), 4 ensemble members,
the whole 1528 x 252 m domain tiled into the training patch size (56 x 60 coarse).

coarse_block_in_fine_units: the two-block output's coarse part (I + r_hat) is built in
coarse units; FireBench's coarse and fine stds differ (theta_1p5m 132.7 vs 135.0, so
about -11 K at 1000 K), and this converts it to fine units at generation time. No
retraining needed (scripts/video_pmd_eval/COARSE_BLOCK_UNITS.md).

Full test set: all 13 test fires (u18), every frame a clip can reach (tumbling clips
starting at frames 0, 8, ..., 136, i.e. 18 clips; output frames 0-144 of 0-150, since a
clip starting at 144 would need frames up to 152), 4 members generated together
(ensemble_chunk_size 4). RSTT-S is deterministic (every member would be identical),
so it gets one member; its output goes to /data/pmd/runs/eval-firebench-rstt/.

    python -I make_inference_config.py
    bash run_inference_small.sh      # GPU 7 by default
    python -I make_inference_config.py --full
    bash run_inference_full.sh       # GPUs 0 (V3 + OU) and 1 (V3 + flat)
    PAIRS="0:rstt" bash run_inference_full.sh   # RSTT-S on GPU 0
"""

import importlib.util
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("make_config", f"{HERE}/make_config.py")
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

RUNS = "/data/pmd/runs"
MODELS = {  # name -> training config (model block) and run dir (checkpoint)
    "ou": ("video_train_firebench_v3_ou.yaml", f"{RUNS}/video-pmd-firebench-v3-ou"),
    "flat": ("video_train_firebench_v3_flat.yaml", f"{RUNS}/video-pmd-firebench-v3-flat"),
    "rstt": ("rstt_finetune.yaml", f"{RUNS}/rstt-firebench-finetune"),
}
MODES_MODELS = {"small": ["ou", "flat"], "full": ["ou", "flat", "rstt"]}
# Test fires (index in test_*.zarr's case axis) and the frames to cover. The time axis
# starts at 00:04:10 with 1 s frames. The subset bounds both the output's time axis and
# the clip START times: stopping at frame 87 (00:05:37) gives clips starting at frames
# 72 and 80 (the second ends at 88) and an output of frames 72-87. Stopping at 88 would
# add a third clip starting at 88 that runs past the output's time axis.
CASES = {"ramp0": 0, "ramp15": 6}
START_TIME = "2000-01-01 00:05:22"
STOP_TIME = "2000-01-01 00:05:37"
N_ENSEMBLE = 4
# Full test set: every u18 fire (case axis order of test_*.zarr), frames 0-144
# (00:04:10-00:06:34): clips start at 0, 8, ..., 136 and the last one ends at 144.
FULL_CASES = {
    f"ramp{slope}": i
    for i, slope in enumerate(
        ["0", "2.5", "5", "7.5", "10", "12.5", "15", "17.5", "20", "22.5", "25",
         "27.5", "30"]
    )
}
FULL_START_TIME = "2000-01-01 00:04:10"
FULL_STOP_TIME = "2000-01-01 00:06:34"
MODES = {  # mode -> cases, time subset, members per forward pass
    "small": (CASES, START_TIME, STOP_TIME, 1),
    "full": (FULL_CASES, FULL_START_TIME, FULL_STOP_TIME, 4),
}


def _source(res: str, case: int, start: str, stop: str) -> dict:
    return {
        "data_path": mc.DATA,
        "file_pattern": f"test_{res}.zarr",
        "engine": "zarr",
        "isel": {"case": case},
        "subset": {"start_time": start, "stop_time": stop},
    }


def _config(model: str, case_name: str, mode: str = "small") -> dict:
    train_yaml, run_dir = MODELS[model]
    with open(f"{HERE}/{train_yaml}") as f:
        train = yaml.safe_load(f)
    cases, start, stop, chunk = MODES[mode]
    case = cases[case_name]
    if model == "rstt":
        # Deterministic: one member. The coarse-units fix is two-block only (RSTT uses
        # the fine statistics for its inputs too).
        out_dir, n_ens, chunk, tag = f"{RUNS}/eval-firebench-rstt", 1, 1, "rstt"
        model_block = train["model"]
    else:
        out_dir, n_ens, tag = f"{RUNS}/eval-firebench-v3-{model}", N_ENSEMBLE, f"v3-{model}"
        model_block = {**train["model"], "coarse_block_in_fine_units": True}
    return {
        "checkpoint_path": f"{run_dir}/checkpoints/best.ckpt",
        "experiment_dir": f"{out_dir}/logs-{mode}-{case_name}",
        "output_path": f"{out_dir}/test-{mode}-{case_name}-ens{n_ens}.zarr",
        "n_ensemble": n_ens,
        "ensemble_chunk_size": chunk,
        "use_ema": True,  # training validated with the EMA weights
        "resume": True,
        "divide_generation": True,
        "coarse_patch_extent": [
            train["coarse_patch_extent_lat"],
            train["coarse_patch_extent_lon"],
        ],
        "coarse_horizontal_overlap": 1,
        "logging": {
            "log_to_screen": True,
            "log_to_wandb": False,
            "log_to_file": True,
            "project": "ace-temporal-interp",
            "name": f"firebench-{tag}-test-{mode}-{case_name}",
            "entity": "ai2cm",
        },
        "data": {
            "n_timesteps": 9,
            "time_stride": 8,  # tumbling clips: one per 8 s, sharing endpoints
            "fine": [_source("fine", case, start, stop)],
            "coarse": [_source("coarse", case, start, stop)],
            "batch_size": 1,
            "num_data_workers": 0,
            "strict_ensemble": False,
            "lat_extent": {"start": -88, "stop": 88},
            "lon_extent": {"start": 0, "stop": 360},
        },
        "model": model_block,
    }


def main() -> int:
    mode = "full" if "--full" in sys.argv[1:] else "small"
    out_dir = f"{HERE}/inference_full" if mode == "full" else HERE
    os.makedirs(out_dir, exist_ok=True)
    for model in MODES_MODELS[mode]:
        for case_name in MODES[mode][0]:
            path = f"{out_dir}/test_inference_{mode}_{model}_{case_name}.yaml"
            if mode == "small":
                what = "clips at frames 72 and 80"
                run = "run_inference_small.sh"
            else:
                what = "clips at frames 0, 8, ..., 136 (18 clips, frames 0-144)"
                run = "run_inference_full.sh"
            header = (
                "# GENERATED by make_inference_config.py -- edit that script, not this"
                " file.\n"
                f"# {'RSTT-S' if model == 'rstt' else f'V3 + {model} PMD'}, test fire"
                f" u18/{case_name}, {what},"
                f" {'1 member' if model == 'rstt' else f'{N_ENSEMBLE} members'}."
                f" Run: bash {run}\n"
            )
            with open(path, "w") as f:
                f.write(header)
                yaml.safe_dump(_config(model, case_name, mode), f, sort_keys=False)
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

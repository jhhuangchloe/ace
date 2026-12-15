#!/usr/bin/env bash
# Train the V3 + flat comparison run: the same two-block PMD as train_pmd.sh's V3 + OU
# run, but with independent (per-frame white, endpoint-pinned) r noise, 20 epochs
# (video_train_firebench_v3_flat.yaml, from make_config.py calibration.json --flat;
# experiment_dir /data/pmd/runs/video-pmd-firebench-v3-flat). Same GPUs, holder
# handling and resume behaviour as train_pmd.sh.
#
#   cd /home/ubuntu/Projects/ace
#   bash configs/experiments/2026-11-26-video-pmd-firebench/train_pmd_flat.sh          # GPUs free now
#   WAIT=1 bash configs/experiments/2026-11-26-video-pmd-firebench/train_pmd_flat.sh   # start when the OU run ends
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONFIG=${CONFIG:-$HERE/video_train_firebench_v3_flat.yaml} exec bash "$HERE/train_pmd.sh" "$@"

#!/usr/bin/env bash
# Train the two interp-baseline PMD runs on FireBench, one after the other, on GPUs 0-3
# reserved by hold_gpus.py, with the same holder handling as the other runs
# (train_pmd.sh: stop the holders, train, restore them in their tmux panes however
# training ends):
#   1. interp + flat (video_train_firebench_interp_flat.yaml, 20 epochs)
#   2. interp + OU   (video_train_firebench_interp_ou.yaml, 20 epochs)
# "interp" = the plain interpolation baseline (linear in time, bicubic in space) in place
# of V3; otherwise identical to the V3 + flat / V3 + OU runs.
#
#   cd /home/ubuntu/Projects/ace
#   bash configs/experiments/2026-11-26-video-pmd-firebench/train_interp.sh
#   RUNS="ou flat" bash .../train_interp.sh     # other order, or just one: RUNS=ou
#
# Queues behind any PMD/RSTT training on these GPUs (WAIT=1 by default: starts as soon
# as e.g. the RSTT run finishes). A run whose latest.ckpt already has all its epochs is
# skipped; re-run after a crash or Ctrl-C and each run resumes from its latest.ckpt.
# Configs: python -I calibrate_interp.py (calibration + both configs). Overrides: RUNS,
# GPUS, WAIT (see train_pmd.sh).
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FMEPY=/home/ubuntu/miniconda3/envs/fme/bin/python
RUNS=${RUNS:-flat ou}
export WAIT=${WAIT:-1}
log() { echo "[$(date '+%F %T')] $*"; }

# Has the run of config $1 finished all its epochs?
run_done() {
    local exp max
    exp=$(sed -n 's/^experiment_dir: *//p' "$1")
    max=$(sed -n 's/^max_epochs: *//p' "$1")
    [ -f "$exp/checkpoints/latest.ckpt" ] || return 1
    "$FMEPY" -I -c "
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
sys.exit(0 if c['startEpoch'] >= int(sys.argv[2]) else 1)" "$exp/checkpoints/latest.ckpt" "$max"
}

for run in $RUNS; do
    cfg=$HERE/video_train_firebench_interp_$run.yaml
    if [ ! -f "$cfg" ] || grep -q "^# Calibration: PLACEHOLDER" "$cfg"; then
        log "$cfg is missing or uncalibrated: run python -I $HERE/calibrate_interp.py"
        exit 1
    fi
done

for run in $RUNS; do
    cfg=$HERE/video_train_firebench_interp_$run.yaml
    if run_done "$cfg"; then
        log "interp + $run already finished; skipping"
        continue
    fi
    if [ -n "${ran:-}" ]; then
        # The holders the previous train_pmd.sh call just restarted need a moment to
        # take their memory back; then the next call finds and stops them instead of
        # racing them.
        log "waiting 90 s for the GPU holders to come back"
        sleep 90
    fi
    log "interp + $run: $cfg"
    CONFIG=$cfg bash "$HERE/train_pmd.sh" || { log "interp + $run failed; re-run this script to resume"; exit 1; }
    ran=1
    export WAIT=0  # only the first run queues behind another training
done
log "interp runs finished: $RUNS"

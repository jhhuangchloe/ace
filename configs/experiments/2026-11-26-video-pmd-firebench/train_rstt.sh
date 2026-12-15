#!/usr/bin/env bash
# Train the RSTT-S baseline on FireBench, both stages, on GPUs 0-3 reserved by
# hold_gpus.py, with the same holder handling as the PMD runs (train_pmd.sh: stop the
# holders, train, restore them in their tmux panes however training ends).
#
#   cd /home/ubuntu/Projects/ace
#   bash configs/experiments/2026-11-26-video-pmd-firebench/train_rstt.sh
#   WAIT=1 bash configs/experiments/2026-11-26-video-pmd-firebench/train_rstt.sh  # queue behind a running PMD run
#
# 1. Pretraining (rstt_pretrain.yaml, pseudo-temporal pretext task, 14 epochs),
#    skipped once its latest.ckpt has all its epochs.
# 2. Fine-tuning (rstt_finetune.yaml, real clips, 21 epochs) from stage 1's weights.
# Each stage is one train_pmd.sh call, so the holders come back for ~1 min between the
# stages. Re-run after a crash or Ctrl-C: each stage resumes from its latest.ckpt.
# Configs: python -I make_rstt_config.py. Overrides: GPUS, WAIT (see train_pmd.sh).
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FMEPY=/home/ubuntu/miniconda3/envs/fme/bin/python
log() { echo "[$(date '+%F %T')] $*"; }

# Has the run of config $1 finished all its epochs?
stage_done() {
    local exp max
    exp=$(sed -n 's/^experiment_dir: *//p' "$1")
    max=$(sed -n 's/^max_epochs: *//p' "$1")
    [ -f "$exp/checkpoints/latest.ckpt" ] || return 1
    "$FMEPY" -I -c "
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
sys.exit(0 if c['startEpoch'] >= int(sys.argv[2]) else 1)" "$exp/checkpoints/latest.ckpt" "$max"
}

for stage in pretrain finetune; do
    cfg=$HERE/rstt_$stage.yaml
    if stage_done "$cfg"; then
        log "RSTT $stage already finished; skipping"
        continue
    fi
    if [ -n "${ran:-}" ]; then
        # The holders the previous train_pmd.sh call just restarted need a moment to
        # take their memory back; then the next call finds and stops them instead of
        # racing them.
        log "waiting 90 s for the GPU holders to come back before fine-tuning"
        sleep 90
    fi
    log "RSTT $stage: $cfg"
    CONFIG=$cfg bash "$HERE/train_pmd.sh" || { log "RSTT $stage failed; re-run this script to resume"; exit 1; }
    ran=1
    WAIT=0  # only the first stage queues behind another run
done
log "RSTT pretraining and fine-tuning finished"

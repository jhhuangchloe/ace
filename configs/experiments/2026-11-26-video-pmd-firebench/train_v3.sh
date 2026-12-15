#!/usr/bin/env bash
# Train V3 on FireBench (README step 4) on GPUs 0-3, which hold_gpus.py normally
# reserves, then hand the GPUs back to the holder.
#
#   tmux new -s v3train
#   bash configs/experiments/2026-11-26-video-pmd-firebench/train_v3.sh
#
# 1. Stops the running `hold_gpus.py --gpus 0,1,2,3` (SIGTERM, which frees its memory).
# 2. Trains ~/Projects/v3/train_firebench.py on those GPUs (log: $OUT/train.log).
#    JAX preallocates 75% of each GPU at start-up, so the GPUs stay reserved while it
#    trains. Resumable: re-running this script continues from $OUT/latest.pkl.
# 3. Whatever the outcome (finished, crashed or Ctrl-C), restarts the holder in tmux
#    window 0:1, retrying every 60 s until it gets the memory.
# 4. If training finished, exports best.pkl to /data/pmd/v3_baseline/v3_firebench.pt
#    and checks the PyTorch port against JAX (README step 4b), on CPU only.
#
# Overrides (environment variables): GPUS, HOLD_GIB, HOLD_WINDOW, OUT, TRAIN_ARGS
# (extra train_firebench.py arguments), TRAIN_CMD (replaces the training command; for
# testing), SKIP_EXPORT=1.
set -uo pipefail

GPUS=${GPUS:-0,1,2,3}
HOLD_GIB=${HOLD_GIB:-70}
HOLD_WINDOW=${HOLD_WINDOW:-0:1}
OUT=${OUT:-/data/pmd/runs/v3-firebench}
TRAIN_ARGS=${TRAIN_ARGS:-}
SKIP_EXPORT=${SKIP_EXPORT:-0}
ACE=/home/ubuntu/Projects/ace
V3=/home/ubuntu/Projects/v3
V3PY=/home/ubuntu/miniconda3/envs/v3/bin/python
FMEPY=/home/ubuntu/miniconda3/envs/fme/bin/python
CKPT_DIR=/data/pmd/v3_baseline
HOLDER=configs/experiments/2026-10-15-video-pmd-two-block-v3-baseline/hold_gpus.py
HOLD_PATTERN="hold_gpus.py --gpus $GPUS --gib"
TRAIN_CMD=${TRAIN_CMD:-$V3PY -u train_firebench.py --out-dir $OUT $TRAIN_ARGS}

log() { echo "[$(date '+%F %T')] $*"; }

# GPU indices in PCI bus order, as nvidia-smi and the original holder use them.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# The driver's user-space libraries were upgraded (580.178.04) without reloading the
# kernel module (580.95.05), so the system libnvidia-ml.so.1 fails nvmlInit with a
# version mismatch. CUDA itself works, but NCCL (JAX's multi-GPU all-reduce) needs NVML
# and fails. Point the training at the NVML library matching the running kernel module.
NVML_PIN=""
kver=$(sed -n 's/.*Kernel Module for x86_64 *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version 2>/dev/null)
kver=${kver:-$(sed -n 's/.*Kernel Module *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version 2>/dev/null)}
lib=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$kver
if [ -n "$kver" ] && [ -e "$lib" ] && [ "$(readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1)" != "$lib" ]; then
    NVML_PIN=/data/pmd/nvml-$kver
    mkdir -p "$NVML_PIN"
    ln -sfn "$lib" "$NVML_PIN/libnvidia-ml.so.1"
    ln -sfn libnvidia-ml.so.1 "$NVML_PIN/libnvidia-ml.so"
fi

# PIDs of python processes running the holder for these GPUs (python only, so a shell
# whose command line merely mentions hold_gpus.py is never matched).
holder_pids() {
    ps -eo pid=,comm=,args= | awk -v pat="$HOLD_PATTERN" '$2 ~ /^python/ && index($0, pat) {print $1}'
}

restart_holder() {
    [ -n "${HOLDER_RESTARTED:-}" ] && return
    HOLDER_RESTARTED=1
    local cmd="cd $ACE && until CUDA_DEVICE_ORDER=PCI_BUS_ID $FMEPY $HOLDER --gpus $GPUS --gib $HOLD_GIB; do"
    cmd+=" echo \"[\$(date '+%F %T')] could not hold GPUs $GPUS, retrying in 60 s\"; sleep 60; done"
    # Reuse the holder's old window if it sits at a shell prompt; otherwise open a new
    # window in its session; if that session is gone, start a session of its own.
    local cur
    cur=$(tmux display -p -t "$HOLD_WINDOW" '#{pane_current_command}' 2>/dev/null || true)
    if [ "$cur" = bash ] && tmux send-keys -t "$HOLD_WINDOW" "$cmd" Enter; then
        log "holder restarted in tmux window $HOLD_WINDOW"
    elif tmux new-window -d -t "${HOLD_WINDOW%%:*}:" -n hold_gpus "$cmd" 2>/dev/null; then
        log "holder restarted in new tmux window '${HOLD_WINDOW%%:*}:hold_gpus'"
    elif tmux new-session -d -s hold_gpus "$cmd"; then
        log "holder restarted in new tmux session 'hold_gpus'"
    else
        log "COULD NOT restart the holder; run: $cmd"
    fi
}

mkdir -p "$OUT"

# 1. Release the GPUs.
pids=$(holder_pids)
if [ -n "$pids" ]; then
    log "stopping holder (pid $(echo $pids)) on GPUs $GPUS"
    kill -TERM $pids
    for _ in $(seq 60); do [ -z "$(holder_pids)" ] && break; sleep 1; done
    if [ -n "$(holder_pids)" ]; then
        log "holder did not exit; aborting"
        exit 1
    fi
else
    log "no holder running on GPUs $GPUS"
fi
# From here on, the holder comes back however this script ends.
trap restart_holder EXIT
trap 'log "interrupted"; exit 130' INT TERM

# 2. Train.
log "training on GPUs $GPUS${NVML_PIN:+ (NVML pinned to $NVML_PIN)}: $TRAIN_CMD"
(cd "$V3" && export CUDA_VISIBLE_DEVICES=$GPUS \
    LD_LIBRARY_PATH=${NVML_PIN:+$NVML_PIN:}${LD_LIBRARY_PATH:-} && bash -c "$TRAIN_CMD") \
    2>&1 | tee -a "$OUT/train.log"
status=${PIPESTATUS[0]}
log "training exited with status $status"

# 3. Give the GPUs back before the CPU-only export.
restart_holder

# 4. Export and check the port (CPU only).
if [ "$status" -ne 0 ]; then
    log "training did not finish; re-run this script to resume from $OUT/latest.pkl"
    exit "$status"
fi
if [ "$SKIP_EXPORT" = 1 ]; then
    exit 0
fi
log "exporting $OUT/best.pkl -> $CKPT_DIR/v3_firebench.pt"
set -e
mkdir -p "$CKPT_DIR"
cd "$ACE"
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu V3_DIR=$V3 V3_DATA_MODULE=firebench_data \
    $V3PY scripts/v3_baseline/export_params_npz.py "$OUT/best.pkl" "$CKPT_DIR/params_firebench.npz"
CUDA_VISIBLE_DEVICES= PYTHONPATH=$ACE \
    $FMEPY scripts/v3_baseline/convert_checkpoint.py "$CKPT_DIR/params_firebench.npz" "$CKPT_DIR/v3_firebench.pt"
(cd "$V3" && CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu \
    $V3PY check_port.py "$OUT/best.pkl" "$CKPT_DIR/ref_firebench.npz")
CUDA_VISIBLE_DEVICES= PYTHONPATH=$ACE \
    $FMEPY scripts/v3_baseline/check_against_jax.py "$CKPT_DIR/v3_firebench.pt" "$CKPT_DIR/ref_firebench.npz"
log "done: $CKPT_DIR/v3_firebench.pt (next: README step 5, calibration)"

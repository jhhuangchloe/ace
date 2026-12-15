#!/usr/bin/env bash
# Small test-set inference for the finished PMD runs (V3 + OU, V3 + flat) on one GPU:
# 2 test fires x 2 clips x 4 members per model (make_inference_config.py), one
# fme.downscaling.video_inference run per model and fire, one after another.
#
#   cd /home/ubuntu/Projects/ace
#   bash configs/experiments/2026-11-26-video-pmd-firebench/run_inference_small.sh
#   MODELS=ou CASES=ramp0 bash .../run_inference_small.sh     # just one run
#
# Output: /data/pmd/runs/eval-firebench-v3-<model>/test-small-<case>-ens4.zarr (dims time,
# ensemble, latitude, longitude; 16 frames = 00:05:22-00:05:37, frames 72-87), log in inference.log
# next to it. Resumable: re-run after an interruption and finished clips are skipped.
# Waits until the GPU has MIN_FREE_GB free (it is shared), checking every minute.
#
# Overrides: GPU (7), MODELS ("ou flat"), CASES ("ramp0 ramp15"), MIN_FREE_GB (12).
set -uo pipefail

ACE=/home/ubuntu/Projects/ace
HERE=$ACE/configs/experiments/2026-11-26-video-pmd-firebench
TORCHRUN=/home/ubuntu/miniconda3/envs/fme/bin/torchrun
GPU=${GPU:-7}
MODELS=${MODELS:-ou flat}
CASES=${CASES:-ramp0 ramp15}
MIN_FREE_GB=${MIN_FREE_GB:-12}
log() { echo "[$(date '+%F %T')] $*"; }

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# The system NVML is newer than the loaded kernel module (version mismatch); use the
# library matching the module, as train_pmd.sh does. Also makes nvidia-smi work.
kver=$(awk '/NVRM version/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/) {print $i; exit}}' /proc/driver/nvidia/version 2>/dev/null)
lib=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$kver
if [ -n "$kver" ] && [ -e "$lib" ] && [ "$(readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1)" != "$lib" ]; then
    NVML_PIN=/data/pmd/nvml-$kver
    mkdir -p "$NVML_PIN"
    ln -sfn "$lib" "$NVML_PIN/libnvidia-ml.so.1"
    ln -sfn libnvidia-ml.so.1 "$NVML_PIN/libnvidia-ml.so"
    export LD_LIBRARY_PATH=$NVML_PIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi

free_gb() {
    nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits \
        | awk -F', *' '{print int(($2 - $1) / 1024)}'
}

failed=0
for model in $MODELS; do
    for case in $CASES; do
        cfg=$HERE/test_inference_small_${model}_${case}.yaml
        [ -f "$cfg" ] || { log "missing $cfg (run make_inference_config.py)"; exit 1; }
        out=$(sed -n 's/^output_path: *//p' "$cfg")
        mkdir -p "$(dirname "$out")"
        until [ "$(free_gb)" -ge "$MIN_FREE_GB" ]; do
            log "GPU $GPU has $(free_gb) GB free, waiting for $MIN_FREE_GB GB"
            sleep 60
        done
        log "V3 + $model, fire $case on GPU $GPU ($(free_gb) GB free): $out"
        echo "=== launch $(date) GPU $GPU $(basename "$cfg")" >> "$(dirname "$out")/inference.log"
        (cd "$ACE" && CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ACE PYTHONUNBUFFERED=1 \
            "$TORCHRUN" --standalone --nproc_per_node 1 -m fme.downscaling.video_inference "$cfg") \
            2>&1 | tee -a "$(dirname "$out")/inference.log"
        status=${PIPESTATUS[0]}
        if [ "$status" -eq 0 ]; then
            log "done: $out"
        else
            log "FAILED (status $status): $cfg; re-run to resume"
            failed=1
        fi
    done
done
exit "$failed"

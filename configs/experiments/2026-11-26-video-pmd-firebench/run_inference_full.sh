#!/usr/bin/env bash
# Full test-set inference for the two finished PMD runs, 4 ensemble members, one model
# per GPU, both GPUs at once: V3 + OU on GPU 0, V3 + flat on GPU 1. Each GPU runs its
# model on the 13 test fires (u18) one after another, one single-GPU
# fme.downscaling.video_inference run per fire (configs: inference_full/, written by
# make_inference_config.py --full): 18 clips per fire, output frames 0-144.
#
#   cd <ace checkout>
#   bash configs/experiments/2026-11-26-video-pmd-firebench/run_inference_full.sh
#   PAIRS="2:ou 3:flat" bash .../run_inference_full.sh      # other GPUs
#   PAIRS="0:ou" CASES="ramp0 ramp30" bash .../run_inference_full.sh   # a subset
#   PAIRS="0:rstt" bash .../run_inference_full.sh   # the RSTT-S baseline (1 member: it is
#                                                    # deterministic; ~2 min per fire)
#
# Output per model: /data/pmd/runs/eval-firebench-v3-<model>/test-full-<fire>-ens4.zarr
# (dims time 145, ensemble 4, latitude 1528, longitude 252; RSTT:
# eval-firebench-rstt/test-full-<fire>-ens1.zarr, ensemble 1), a <zarr>.done marker once a
# fire is complete, and the log inference-full.log in the same folder. Resumable: re-run
# after an interruption; finished fires are skipped and an interrupted fire continues
# from its last written clip. Ctrl-C stops both GPUs.
#
# Needs on this machine: the fme conda env (PYTHON), the checkpoints
# /data/pmd/runs/video-pmd-firebench-v3-{ou,flat}/checkpoints/best.ckpt (RSTT:
# /data/pmd/runs/rstt-firebench-finetune/checkpoints/best.ckpt), the V3 baseline
# /data/pmd/v3_baseline/v3_firebench.pt and /data/pmd/firebench/pmd_v1/test_*.zarr.
#
# Overrides: PAIRS ("0:ou 1:flat"), CASES (all 13), PYTHON (the fme env's python),
# MIN_FREE_GB (40: waits until the GPU has that much free, checking every minute).
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ACE=$(cd "$HERE/../../.." && pwd)
CFG_DIR=$HERE/inference_full
PAIRS=${PAIRS:-0:ou 1:flat}
CASES=${CASES:-ramp0 ramp2.5 ramp5 ramp7.5 ramp10 ramp12.5 ramp15 ramp17.5 ramp20 ramp22.5 ramp25 ramp27.5 ramp30}
MIN_FREE_GB=${MIN_FREE_GB:-40}
if [ -z "${PYTHON:-}" ]; then
    for p in "$HOME/miniconda3/envs/fme/bin/python" "$HOME/anaconda3/envs/fme/bin/python" \
             "${CONDA_PREFIX:-/nonexistent}/bin/python" "$(command -v python)"; do
        [ -x "$p" ] && { PYTHON=$p; break; }
    done
fi
log() { echo "[$(date '+%F %T')] $*"; }

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# If the system NVML is newer than the loaded kernel module (version mismatch, as on
# the training server), use the library matching the module. No-op otherwise.
kver=$(awk '/NVRM version/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/) {print $i; exit}}' /proc/driver/nvidia/version 2>/dev/null)
lib=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$kver
if [ -n "$kver" ] && [ -e "$lib" ] && [ "$(readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1)" != "$lib" ]; then
    NVML_PIN=${TMPDIR:-/tmp}/nvml-$kver
    mkdir -p "$NVML_PIN"
    ln -sfn "$lib" "$NVML_PIN/libnvidia-ml.so.1"
    ln -sfn libnvidia-ml.so.1 "$NVML_PIN/libnvidia-ml.so"
    export LD_LIBRARY_PATH=$NVML_PIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi

free_gb() {  # free memory on GPU $1 in GB, or nothing if nvidia-smi can't tell
    nvidia-smi -i "$1" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', *' 'NF == 2 {print int(($2 - $1) / 1024)}'
}

# Check everything up front, so a typo fails now rather than hours in.
[ -n "${PYTHON:-}" ] && [ -x "$PYTHON" ] || { log "no python found; set PYTHON=<fme env>/bin/python"; exit 1; }
"$PYTHON" -c "import fme" 2>/dev/null || (cd "$ACE" && PYTHONPATH=$ACE "$PYTHON" -c "import fme") \
    || { log "$PYTHON cannot import fme"; exit 1; }
for pair in $PAIRS; do
    model=${pair#*:}
    for case in $CASES; do
        cfg=$CFG_DIR/test_inference_full_${model}_${case}.yaml
        [ -f "$cfg" ] || { log "missing $cfg (python -I $HERE/make_inference_config.py --full)"; exit 1; }
    done
    ckpt=$(sed -n 's/^checkpoint_path: *//p' "$CFG_DIR/test_inference_full_${model}_ramp0.yaml")
    [ -f "$ckpt" ] || { log "missing checkpoint $ckpt"; exit 1; }
done

worker() {  # run model $2 on GPU $1 over all CASES
    local gpu=$1 model=$2 case cfg out logf free status
    for case in $CASES; do
        cfg=$CFG_DIR/test_inference_full_${model}_${case}.yaml
        out=$(sed -n 's/^output_path: *//p' "$cfg")
        logf=$(dirname "$out")/inference-full.log
        mkdir -p "$(dirname "$out")"
        if [ -e "$out.done" ]; then
            log "[GPU $gpu $model] $case already done; skipping"
            continue
        fi
        while free=$(free_gb "$gpu"); [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_GB" ]; do
            log "[GPU $gpu $model] $free GB free, waiting for $MIN_FREE_GB GB"
            sleep 60
        done
        log "[GPU $gpu $model] $case -> $out"
        echo "=== launch $(date) GPU $gpu $(basename "$cfg")" >> "$logf"
        (cd "$ACE" && CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$ACE PYTHONUNBUFFERED=1 \
            "$PYTHON" -m fme.downscaling.video_inference "$cfg") >> "$logf" 2>&1
        status=$?
        if [ "$status" -eq 0 ]; then
            touch "$out.done"
            log "[GPU $gpu $model] $case done"
        else
            log "[GPU $gpu $model] $case FAILED (status $status; see $logf); stopping this GPU, re-run to resume"
            return 1
        fi
    done
    log "[GPU $gpu $model] all fires done"
}

pids=()
# Stop both GPUs' runs (the whole process group) on Ctrl-C or kill.
trap 'log "interrupted; stopping"; trap - INT TERM; kill 0; exit 130' INT TERM
for pair in $PAIRS; do
    worker "${pair%%:*}" "${pair#*:}" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ "$failed" -eq 0 ] && log "full inference finished: $PAIRS" || log "some runs failed; re-run to resume"
exit "$failed"

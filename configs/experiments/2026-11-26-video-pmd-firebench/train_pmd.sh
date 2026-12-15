#!/usr/bin/env bash
# Train the two-block video PMD (V3 baseline + per-channel OU r-kernel) on FireBench
# (README step 6) on GPUs 0-3, which hold_gpus.py normally reserves, then give the
# GPUs back to the holders.
#
#   cd /home/ubuntu/Projects/ace
#   bash configs/experiments/2026-11-26-video-pmd-firebench/train_pmd.sh
#
# 1. Finds every running hold_gpus.py whose --gpus overlap GPUS, records its GPUs, its
#    --gib and its tmux pane, and stops it (SIGTERM frees the memory).
# 2. Trains with torchrun, one rank per GPU (fme.downscaling.video_train; the config's
#    batch_size 8 is global = 2 clips per GPU). Logs go to the experiment_dir in the
#    config (out.log from fme, plus this script's console copy in launcher.log).
#    Resumable: fme continues from the experiment_dir's checkpoint on a re-run.
# 3. However training ends (finished, crashed or Ctrl-C), restarts each holder with the
#    same GPUs and size, in its old pane if that sits at a shell prompt, retrying every
#    60 s until it gets the memory.
#
# Refuses to start while another PMD training uses any of these GPUs; WAIT=1 instead
# waits for it to finish and then starts (how to queue one run behind another).
#
# Overrides (environment variables): GPUS, CONFIG (default: the V3 + OU run;
# train_pmd_flat.sh sets the V3 + flat one), WAIT, TRAIN_CMD (replaces the training
# command; for testing), HOLD_MATCH (regex picking which holders count; for testing).
set -uo pipefail

ACE=/home/ubuntu/Projects/ace
HERE=$ACE/configs/experiments/2026-11-26-video-pmd-firebench
FMEPY=/home/ubuntu/miniconda3/envs/fme/bin/python
TORCHRUN=/home/ubuntu/miniconda3/envs/fme/bin/torchrun
HOLDER=configs/experiments/2026-10-15-video-pmd-two-block-v3-baseline/hold_gpus.py
GPUS=${GPUS:-0,1,2,3}
CONFIG=${CONFIG:-$HERE/video_train_firebench_v3_ou.yaml}
HOLD_MATCH=${HOLD_MATCH:-hold_gpus\.py}
N_GPUS=$(awk -F, '{print NF}' <<<"$GPUS")
# run_video_train.py = fme.downscaling.video_train with torch's file_system tensor
# sharing (the per-fire dataset entries exceed forkserver's file-descriptor limit).
TRAIN_CMD=${TRAIN_CMD:-$TORCHRUN --standalone --nproc_per_node $N_GPUS $HERE/run_video_train.py $CONFIG}
EXP_DIR=$(sed -n 's/^experiment_dir: *//p' "$CONFIG")
EXP_DIR=${EXP_DIR:-/tmp/train_pmd}

log() { echo "[$(date '+%F %T')] $*"; }

# GPU indices in PCI bus order, as nvidia-smi and the holders use them.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# The driver's user-space libraries (580.178.04) are newer than the loaded kernel
# module (580.95.05), so the system NVML fails with a version mismatch and NCCL (the
# multi-GPU all-reduce) fails with it. Point the training at the NVML library that
# matches the running kernel module (the same fix as train_v3.sh and the X-SHiELD
# launchers).
NVML_PIN=""
kver=$(awk '/NVRM version/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/) {print $i; exit}}' /proc/driver/nvidia/version 2>/dev/null)
lib=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$kver
if [ -n "$kver" ] && [ -e "$lib" ] && [ "$(readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1)" != "$lib" ]; then
    NVML_PIN=/data/pmd/nvml-$kver
    mkdir -p "$NVML_PIN"
    ln -sfn "$lib" "$NVML_PIN/libnvidia-ml.so.1"
    ln -sfn libnvidia-ml.so.1 "$NVML_PIN/libnvidia-ml.so"
fi

if grep -q "^# Calibration: PLACEHOLDER" "$CONFIG"; then
    echo "$CONFIG has PLACEHOLDER calibration; run calibrate.py first" >&2
    exit 1
fi

# tmux pane ("session:window.pane") whose process tree contains pid $1, if any.
pane_of() {
    local pid=$1 panes p
    panes=$(tmux list-panes -a -F '#{pane_pid} #{session_name}:#{window_index}.#{pane_index}' 2>/dev/null)
    while [ -n "$pid" ] && [ "$pid" -gt 1 ]; do
        p=$(awk -v pid="$pid" '$1 == pid {print $2}' <<<"$panes")
        if [ -n "$p" ]; then echo "$p"; return; fi
        pid=$(awk '/^PPid:/ {print $2}' "/proc/$pid/status" 2>/dev/null)
    done
}

overlaps() {  # do the comma lists $1 and $2 share a GPU?
    local a
    for a in ${1//,/ }; do [[ ",$2," == *",$a,"* ]] && return 0; done
    return 1
}

# 0. Another PMD training (run_video_train.py) on any of these GPUs? Refuse, or with
#    WAIT=1 wait for it to end (e.g. queue the flat run behind the OU run). Its own
#    train_pmd.sh then restarts its holders; give them time to come up so step 1
#    finds and stops them instead of racing them for the memory.
busy_gpus() {  # GPU lists of running PMD trainings that overlap GPUS
    local pid cvd
    for pid in $(ps -eo pid=,comm=,args= | awk '$2 ~ /^python/ && /run_video_train\.py/ {print $1}'); do
        cvd=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
        [ -n "$cvd" ] && overlaps "$cvd" "$GPUS" && echo "$cvd"
    done | sort -u
}
busy=$(busy_gpus)
if [ -n "$busy" ]; then
    if [ "${WAIT:-0}" != 1 ]; then
        log "another PMD training is using GPUs: $busy; stop it first or re-run with WAIT=1 to queue behind it" >&2
        exit 1
    fi
    log "waiting for the PMD training on GPUs $(head -1 <<<"$busy") to finish (checking every 5 min)"
    while [ -n "$(busy_gpus)" ]; do sleep 300; done
    log "it finished; waiting 120 s for its holders to restart"
    sleep 120
fi

# 1. Find and stop the holders on these GPUs.
H_PID=(); H_GPUS=(); H_GIB=(); H_PANE=()
for pid in $(ps -eo pid=,comm=,args= | awk -v m="$HOLD_MATCH" '$2 ~ /^python/ && $0 ~ m {print $1}'); do
    args=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || continue
    g=$(sed -n 's/.*--gpus[ =]\([0-9,]*\).*/\1/p' <<<"$args"); g=${g:-0,1,2,3}
    gib=$(sed -n 's/.*--gib[ =]\([0-9.]*\).*/\1/p' <<<"$args"); gib=${gib:-70}
    overlaps "$g" "$GPUS" || continue
    H_PID+=("$pid"); H_GPUS+=("$g"); H_GIB+=("$gib"); H_PANE+=("$(pane_of "$pid")")
done
for i in "${!H_PID[@]}"; do
    log "stopping holder pid ${H_PID[$i]} (GPUs ${H_GPUS[$i]}, ${H_GIB[$i]} GiB, pane ${H_PANE[$i]:-none})"
    kill -TERM "${H_PID[$i]}"
done
for i in "${!H_PID[@]}"; do
    for _ in $(seq 60); do [ -d "/proc/${H_PID[$i]}" ] || break; sleep 1; done
    if [ -d "/proc/${H_PID[$i]}" ]; then log "holder ${H_PID[$i]} did not exit; aborting"; exit 1; fi
done
[ "${#H_PID[@]}" -eq 0 ] && log "no holder running on GPUs $GPUS"

restore_holders() {
    [ -n "${RESTORED:-}" ] && return
    RESTORED=1
    local i cmd pane cur session
    for i in "${!H_PID[@]}"; do
        cmd="cd $ACE && until CUDA_DEVICE_ORDER=PCI_BUS_ID $FMEPY $HOLDER --gpus ${H_GPUS[$i]} --gib ${H_GIB[$i]}; do"
        cmd+=" echo \"[\$(date '+%F %T')] could not hold GPUs ${H_GPUS[$i]}, retrying in 60 s\"; sleep 60; done"
        pane=${H_PANE[$i]}
        session=${pane%%:*}; session=${session:-0}
        cur=$([ -n "$pane" ] && tmux display -p -t "$pane" '#{pane_current_command}' 2>/dev/null || true)
        if [ "$cur" = bash ] && tmux send-keys -t "$pane" "$cmd" Enter; then
            log "holder for GPUs ${H_GPUS[$i]} restarted in pane $pane"
        elif tmux new-window -d -t "$session:" -n "hold_${H_GPUS[$i]//,/}" "$cmd" 2>/dev/null; then
            log "holder for GPUs ${H_GPUS[$i]} restarted in new window $session:hold_${H_GPUS[$i]//,/}"
        elif tmux new-session -d -s "hold_${H_GPUS[$i]//,/}" "$cmd"; then
            log "holder for GPUs ${H_GPUS[$i]} restarted in new session hold_${H_GPUS[$i]//,/}"
        else
            log "COULD NOT restart the holder for GPUs ${H_GPUS[$i]}; run: $cmd"
        fi
    done
}
trap restore_holders EXIT
trap 'log "interrupted"; exit 130' INT TERM

# 2. Train.
mkdir -p "$EXP_DIR"
log "training on GPUs $GPUS${NVML_PIN:+ (NVML pinned to $NVML_PIN)}: $TRAIN_CMD"
(cd "$ACE" && export CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=$ACE PYTHONUNBUFFERED=1 \
    NCCL_SHM_DISABLE=1 LD_LIBRARY_PATH=${NVML_PIN:+$NVML_PIN:}${LD_LIBRARY_PATH:-} \
    && bash -c "$TRAIN_CMD") 2>&1 | tee -a "$EXP_DIR/launcher.log"
status=${PIPESTATUS[0]}
log "training exited with status $status" | tee -a "$EXP_DIR/launcher.log"

# 3. Give the GPUs back.
restore_holders
[ "$status" -ne 0 ] && log "re-run this script to resume from $EXP_DIR"
exit "$status"

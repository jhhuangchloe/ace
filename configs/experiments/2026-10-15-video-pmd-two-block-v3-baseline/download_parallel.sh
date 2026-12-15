#!/usr/bin/env bash
# Run the FireBench download as many processes at once, in separate windows of a
# single tmux session. The cases that are not yet downloaded are dealt round-robin to
# NPROC processes. A final "convert" window waits for all of them, then runs the
# conversion (convert_firebench.py --stats) and make_config.py, but only if every
# download exited cleanly.
#
#   bash download_parallel.sh              # starts tmux session "firebench"
#   tmux attach -t firebench               # Ctrl-b w lists the windows
#
# Why many processes: each download process tops out near 3 MB/s from GCS however
# many --workers it has (measured: 1 worker ~2.5 MB/s, 8 workers ~2.8 MB/s), while
# GCS gives ~47 MB/s to 48 parallel requests. So throughput scales with processes.
#
# Finished cases (<case>.zarr) are skipped, and half-done <case>.zarr.partial stores
# are redone, so re-running this script resumes. Each process writes its own log,
# /data/pmd/firebench/download_pNN.log, plus its exit code in dl_pNN.status.
# Overrides (environment variables): NPROC (default 16), WORKERS per process
# (default 4), SESSION.
set -euo pipefail

PY=${PY:-/home/ubuntu/miniconda3/envs/fme/bin/python}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONV=$(cd "$HERE/../2026-11-26-video-pmd-firebench" && pwd)
LOGS=${LOGS:-/data/pmd/firebench}
DEST=${DEST:-/data/pmd/firebench/agl_v2024.04}
SESSION=${SESSION:-firebench}
NPROC=${NPROC:-16}
WORKERS=${WORKERS:-4}

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists; attach with: tmux attach -t $SESSION" >&2
    echo "(to restart: tmux kill-session -t $SESSION, then re-run this script)" >&2
    exit 1
fi
if pgrep -f "download_firebench.py" >/dev/null; then
    echo "a download_firebench.py process is already running:" >&2
    pgrep -af "download_firebench.py" >&2
    exit 1
fi

# Cases still to download: every listed case without a finished <case>.zarr.
mapfile -t ALL < <(cd "$HERE" && "$PY" -I download_firebench.py --list | grep '/')
TODO=()
for c in "${ALL[@]}"; do
    [ -d "$DEST/${c%%/*}/${c#*/}.zarr" ] || TODO+=("$c")
done
echo "${#ALL[@]} cases listed, ${#TODO[@]} still to download"
if [ "${#TODO[@]}" -eq 0 ]; then
    echo "nothing to download; run convert_firebench.py --stats and make_config.py" >&2
    exit 0
fi
[ "$NPROC" -gt "${#TODO[@]}" ] && NPROC=${#TODO[@]}

GROUPS_=()
for i in "${!TODO[@]}"; do
    g=$((i % NPROC))
    GROUPS_[$g]="${GROUPS_[$g]:-} ${TODO[$i]}"
done

mkdir -p "$LOGS"
rm -f "$LOGS"/dl_*.status  # stale exit codes would release the convert window early

for g in "${!GROUPS_[@]}"; do
    name=$(printf 'p%02d' $((g + 1)))
    cmd="cd $HERE && $PY -I download_firebench.py --dest $DEST --only${GROUPS_[$g]} --workers $WORKERS"
    cmd+=" 2>&1 | tee -a $LOGS/download_$name.log; echo \${PIPESTATUS[0]} > $LOGS/dl_$name.status"
    if [ "$g" -eq 0 ]; then
        tmux new-session -d -s "$SESSION" -n "$name" -c "$HERE"
    else
        tmux new-window -t "$SESSION" -n "$name" -c "$HERE"
    fi
    tmux send-keys -t "$SESSION:$name" "$cmd" Enter
done

n=${#GROUPS_[@]}
cmd="echo 'waiting for $n downloads...'; until [ \$(ls $LOGS/dl_*.status 2>/dev/null | wc -l) -ge $n ]; do sleep 60; done;"
cmd+=" if grep -qvx 0 $LOGS/dl_*.status; then echo 'a download failed:'; grep -H . $LOGS/dl_*.status; echo 're-run download_parallel.sh'; else"
cmd+=" cd $CONV && $PY -I convert_firebench.py --stats 2>&1 | tee -a $LOGS/convert.log;"
cmd+=" [ \${PIPESTATUS[0]} -eq 0 ] && $PY -I make_config.py; fi"  # tee hides convert's exit code
tmux new-window -t "$SESSION" -n convert -c "$CONV"
tmux send-keys -t "$SESSION:convert" "$cmd" Enter

echo "started tmux session '$SESSION': $n download windows (p01..), $WORKERS workers each, plus 'convert'"
echo "attach with: tmux attach -t $SESSION"

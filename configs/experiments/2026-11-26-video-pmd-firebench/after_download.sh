#!/bin/bash
# Wait until all three download workers (tmux session `firebench`, windows 0-2) have
# finished, then convert every case, recompute train normalization and regenerate the
# training config. Runs in window `convert` of the same tmux session.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/ubuntu/miniconda3/envs/fme/bin/python
LOGS=(/data/pmd/firebench/download_u6-u10.log /data/pmd/firebench/download_u12-u16.log /data/pmd/firebench/download_u18-u22.log)
echo "$(date) waiting for downloads..."
all_finished() {
    for l in "${LOGS[@]}"; do
        tail -n 3 "$l" | grep -qE "^(DONE|FINISHED WITH)" || return 1
    done
}
until all_finished; do sleep 60; done
grep -h "FINISHED WITH" "${LOGS[@]}" && echo "WARNING: some cases failed to download; rerun the download, then this script"
echo "$(date) downloads finished; converting"
"$PY" -I "$HERE/convert_firebench.py" --stats 2>&1 | tee -a /data/pmd/firebench/convert.log
"$PY" -I "$HERE/make_config.py" ${CALIB:-} 2>&1 | tee -a /data/pmd/firebench/convert.log
echo "$(date) all done"

#!/usr/bin/env bash
set -euo pipefail
root=${1:-/mnt/data1/temp/dinov3_eomt_full_v3_rf_comparison}
here=$(cd "$(dirname "$0")" && pwd)
py=/home/zfei/anaconda3/envs/py310/bin/python
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$root"
exec >> "$root/queue.log" 2>&1
exec 9>"$root/.lock"
flock -n 9
for stage in prepare sweep fit select final; do
    [[ ! -f "$root/$stage.done" ]] || continue
    echo "$(date -Iseconds) START $stage"
    if [[ $stage == final ]]; then
        "$py" "$here/final_eval.py" "$root"
    else
        "$py" "$here/experiment.py" "$stage" "$root"
    fi
    touch "$root/$stage.done"
    echo "$(date -Iseconds) DONE $stage"
done

#!/bin/bash
# Part 5a watcher for a resumed Run 3C run: evaluates only checkpoints strictly after RESUME_STEP,
# using BASE0 (default run3c_v33_main_26nov) as the step-0 baseline.
#
# Usage:
#   setsid nohup bash part5a/watch_resume.sh <NEW_RUN_NAME> <RESUME_STEP> [BASE0] > part5a/logs/watch_resume.log 2>&1 < /dev/null &
set -euo pipefail

RUN=${1:?Usage: $0 <NEW_RUN_NAME> <RESUME_STEP> [BASE0]}
RESUME_STEP=${2:?Usage: $0 <NEW_RUN_NAME> <RESUME_STEP> [BASE0]}
BASE0=${3:-run3c_v33_main_26nov}

cd {runs}/run3c/part5a
PY={runs}/mmcv-sm120/.venv/bin/python
RUNS={data.paddock_data}/run3c/runs
RD=$RUNS/$RUN
OD={data.paddock_data}/run3c/part5a/$RUN
STEPS="2000 3358 6716 10074 13432 16790 20148 23506"

echo "=== watch_resume $RUN (after step $RESUME_STEP, baseline $BASE0) $(date '+%F %T')"

wait_file() {
    while [ ! -e "$1" ]; do
        if [ -e "$RD/STOPPED" ] || [ -e "$RD/SMOKE_DONE" ]; then return 1; fi
        sleep 60
    done
    local s1=-1 s2
    s2=$(stat -c %s "$1")
    while [ "$s1" != "$s2" ]; do s1=$s2; sleep 60; s2=$(stat -c %s "$1"); done
    return 0
}

for S in $STEPS; do
    if [ "$S" -le "$RESUME_STEP" ]; then continue; fi
    W=$(printf "%s/weights_step%05d.pt" "$RD" "$S")
    O=$(printf "%s/step%05d" "$OD" "$S")
    if [ -e "$O" ]; then echo "skip $S: $O exists"; continue; fi
    if ! wait_file "$W"; then echo "run ended before step $S $(date '+%F %T')"; break; fi
    echo "--- step $S weights ready $(date '+%F %T'), size $(stat -c %s "$W")"
    $PY eval_5a.py "$RUN" "$S" --step0-from "$BASE0" > "logs/eval_${RUN}_step$(printf %05d "$S").log" 2>&1
    echo "--- step $S eval exit $? $(date '+%F %T')"
done
echo WATCH_RESUME_DONE

#!/bin/bash
# Run 3C Part 5a watcher: waits for each report checkpoint of RUN (step 2,000 and every pass: 3,358 x k up to 23,506 = the final)
# and runs eval_5a.py on it as it appears (one at a time; a step whose output dir exists is skipped, never overwritten).
# Step-0 baseline (item 7): if RUN's weights_step00000.pt holds the same tensors as BASE0's (same_weights.py), BASE0's step-0 eval is used;
# otherwise RUN's own step 0 is evaluated first.
# nohup-safe:  setsid nohup bash part5a/watch.sh [RUN] [BASE0] > part5a/logs/watch.log 2>&1 < /dev/null &
RUN=${1:-run3c_v33_main_mb32_26nov}
BASE0=${2:-run3c_v33_main_26nov}
cd {runs}/run3c/part5a
PY={runs}/mmcv-sm120/.venv/bin/python
RUNS={data.paddock_data}/run3c/runs
RD=$RUNS/$RUN
OD={data.paddock_data}/run3c/part5a/$RUN
STEPS="2000 3358 6716 10074 13432 16790 20148 23506"
echo "=== watch $RUN $(date '+%F %T') steps $STEPS (step-0 baseline candidate $BASE0)"

wait_file() {  # wait until $1 exists and its size holds for 60 s; returns 1 if the run ended first
    while [ ! -e "$1" ]; do
        if [ -e "$RD/STOPPED" ] || [ -e "$RD/SMOKE_DONE" ]; then return 1; fi
        sleep 60
    done
    local s1=-1 s2
    s2=$(stat -c %s "$1")
    while [ "$s1" != "$s2" ]; do s1=$s2; sleep 60; s2=$(stat -c %s "$1"); done
    return 0
}

S0FROM=""
if wait_file "$RD/weights_step00000.pt"; then
    # sha256 differs whenever the stored args differ (run name, --micro): compare the tensors themselves
    $PY same_weights.py "$RD/weights_step00000.pt" "$RUNS/$BASE0/weights_step00000.pt"
    same=$?
    if [ $same -eq 0 ] && [ -e "{data.paddock_data}/run3c/part5a/$BASE0/step00000/results.json" ]; then
        S0FROM=$BASE0
        echo "step 0 identical: baseline = $BASE0 step00000"
    elif [ ! -e "$OD/step00000" ]; then
        echo "--- step 0 of $RUN (not identical to $BASE0) $(date '+%F %T')"
        $PY eval_5a.py "$RUN" 0 > "logs/eval_${RUN}_step00000.log" 2>&1
        echo "--- step 0 eval exit $? $(date '+%F %T')"
    fi
fi
for S in $STEPS; do
    W=$(printf "%s/weights_step%05d.pt" "$RD" "$S")
    O=$(printf "%s/step%05d" "$OD" "$S")
    if [ -e "$O" ]; then echo "skip $S: $O exists"; continue; fi
    if ! wait_file "$W"; then echo "run ended before step $S $(date '+%F %T')"; break; fi
    echo "--- step $S weights ready $(date '+%F %T'), size $(stat -c %s "$W")"
    $PY eval_5a.py "$RUN" "$S" ${S0FROM:+--step0-from $S0FROM} > "logs/eval_${RUN}_step$(printf %05d "$S").log" 2>&1
    echo "--- step $S eval exit $? $(date '+%F %T')"
done
echo WATCH_DONE

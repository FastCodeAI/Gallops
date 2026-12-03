#!/bin/bash
# Resume Run 3C v3.3 Part 4 with the optimized trainer (train_opt.py) from any saved pass checkpoint
# (same weights, Adam state, LR schedule, data order, micro-batch 32 x 2 = batch 64, S_4s 32, 7 heights).
#
# Usage:
#   bash run4/run_part4_mb32_opt_resume.sh <RESUME_STEP> [NEW_RUN_NAME] [SRC_RUN_DIR]
# Example (resume from pass 4 = step 13432, or pass 3 = step 10074):
#   setsid nohup bash run4/run_part4_mb32_opt_resume.sh 13432 > run4/logs/part4_opt_wrapper.log 2>&1 < /dev/null &
set -euo pipefail

RESUME_STEP=${1:?Usage: $0 <RESUME_STEP> [NEW_RUN_NAME] [SRC_RUN_DIR]}
NEW_NAME=${2:-run3c_v33_main_mb32_opt_from${RESUME_STEP}}
SRC_DIR=${3:-{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_26nov}

WF=$(printf "%s/weights_step%05d.pt" "$SRC_DIR" "$RESUME_STEP")
RF=$(printf "%s/resume_step%05d.pt" "$SRC_DIR" "$RESUME_STEP")
if [ ! -f "$WF" ] || [ ! -f "$RF" ]; then
    echo "ERROR: Missing checkpoint files for step $RESUME_STEP:" >&2
    echo "  $WF" >&2
    echo "  $RF" >&2
    exit 1
fi

cd {runs}/run3c
mkdir -p run4/logs
echo "=== $NEW_NAME (resume from $SRC_DIR @ step $RESUME_STEP) $(date '+%F %T') gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
CAP_GB=60 RUN_CWD={runs}/run3c {runs}/run3b/capped_pss.sh \
    train_opt.py --name "$NEW_NAME" --steps 23506 --s4 32 \
    --micro 32 --gpu-mem-gb 40 --sync-timing 0 --save-every 3358 \
    --compile-blocks 1 --compile-looks 1 --fused-adam 1 \
    --resume-dir "$SRC_DIR" --resume-step "$RESUME_STEP" \
    > "run4/logs/${NEW_NAME}.log" 2>&1
echo "EXIT $? $NEW_NAME $(date '+%F %T')"
echo PART4_OPT_DONE

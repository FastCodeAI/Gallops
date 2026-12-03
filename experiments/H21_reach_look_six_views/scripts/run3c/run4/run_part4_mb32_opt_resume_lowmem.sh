#!/bin/bash
# Same as run_part4_mb32_opt_resume.sh (train_opt.py, same model/data/loss settings), with less host RAM (02 Dec, after the
# box ran out of memory and our 16,790 resume was killed at step 20,161):
#   --workers 4 (was 8; loader wait was 0.0 s; data randomness is seeded per pair id, so the batches do not change)
#   TORCHINDUCTOR_COMPILE_THREADS=1 (no pool of inductor compile worker processes)
# Usage: setsid nohup bash run4/run_part4_mb32_opt_resume_lowmem.sh <RESUME_STEP> <NEW_RUN_NAME> <SRC_RUN_DIR> > run4/logs/<wrapper>.log 2>&1 < /dev/null &
set -euo pipefail
RESUME_STEP=${1:?}
NEW_NAME=${2:?}
SRC_DIR=${3:?}
WF=$(printf "%s/weights_step%05d.pt" "$SRC_DIR" "$RESUME_STEP")
RF=$(printf "%s/resume_step%05d.pt" "$SRC_DIR" "$RESUME_STEP")
[ -f "$WF" ] && [ -f "$RF" ] || { echo "ERROR: missing $WF or $RF" >&2; exit 1; }
cd {runs}/run3c
echo "=== $NEW_NAME (resume from $SRC_DIR @ step $RESUME_STEP, low-mem) $(date '+%F %T') gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
TORCHINDUCTOR_COMPILE_THREADS=1 CAP_GB=60 RUN_CWD={runs}/run3c {runs}/run3b/capped_pss.sh \
    train_opt.py --name "$NEW_NAME" --steps 23506 --s4 32 \
    --micro 32 --gpu-mem-gb 40 --sync-timing 0 --save-every 3358 \
    --compile-blocks 1 --compile-looks 1 --fused-adam 1 --workers 4 \
    --resume-dir "$SRC_DIR" --resume-step "$RESUME_STEP" \
    > "run4/logs/${NEW_NAME}.log" 2>&1
echo "EXIT $? $NEW_NAME $(date '+%F %T')"
echo PART4_OPT_DONE

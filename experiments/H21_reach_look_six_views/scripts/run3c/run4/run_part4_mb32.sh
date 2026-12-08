#!/bin/bash
# Run 3C v3.3 Part 4 (micro-batch 32 x 2 accumulation, Navvrat 26 Nov 20:10; batch 64 unchanged): ~7 passes = 23,506 steps (3,358 per pass = 214,900 training samples / 64), S_4s 32, 7 heights, micro 16.
# Weights at step 0, step 2,000 (Part 5a report) and every pass (+ optimiser state for a resume), new files each time.
cd {runs}/run3c
N=run3c_v33_main_mb32_26nov
echo "=== $N $(date '+%F %T') gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
CAP_GB=60 RUN_CWD={runs}/run3c {runs}/run3b/capped_pss.sh train.py --name $N --steps 23506 --s4 32 \
    --micro 32 --gpu-mem-gb 40 --sync-timing 0 --save-steps 0,2000 --save-every 3358 > run4/logs/$N.log 2>&1
echo "EXIT $? $N $(date '+%F %T')"
echo PART4_DONE

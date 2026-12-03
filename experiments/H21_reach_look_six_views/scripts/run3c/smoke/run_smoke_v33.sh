#!/bin/bash
# 26 Nov v3.3 short smoke run: 200 steps, S_4s 32, 7 heights, micro 16.
cd {runs}/run3c
echo "=== run3c_smoke_v33_26nov $(date +%T) gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
CAP_GB=60 RUN_CWD={runs}/run3c {runs}/run3b/capped_pss.sh train.py --name run3c_smoke_v33_26nov --steps 200 --s4 32 \
    --micro 16 --gpu-mem-gb 40 --sync-timing 0 --save-steps 0,200 > smoke/logs/run3c_smoke_v33_26nov.log 2>&1
echo "EXIT $? run3c_smoke_v33_26nov $(date +%T)"
echo SMOKE_V33_DONE

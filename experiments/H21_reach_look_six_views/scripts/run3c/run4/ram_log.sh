#!/bin/bash
# every 5 min: PSS (GB) of each of our process groups (training, evals) + box free memory -> run4/logs/ram_log.tsv
while true; do
  for pg in $(ps -u navrant -o pgid=,args= | grep -E "train_opt.py|eval_5a.py" | grep -v grep | awk '{print $1}' | sort -u); do
    kb=0; for p in $(ps -o pid= -g $pg); do v=$(awk '/^Pss:/ {print $2}' /proc/$p/smaps_rollup 2>/dev/null); kb=$((kb + ${v:-0})); done
    what=$(ps -o args= -g $pg | grep -oE "train_opt.py --name [^ ]+|eval_5a.py [^ ]+ [0-9]+" | head -1)
    echo -e "$(date '+%F %T')\t$pg\t$((kb / 1048576))\t$what\tavail_gb $(free -g | awk '/Mem:/ {print $7}')"
  done >> {runs}/run3c/run4/logs/ram_log.tsv
  sleep 300
done

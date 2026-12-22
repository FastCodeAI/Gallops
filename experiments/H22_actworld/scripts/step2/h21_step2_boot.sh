#!/bin/bash
# H21 step 2: (re)start run_step2.sh after a reboot or if it died. Run by siddesh's crontab
# (@reboot and every 15 min). Does nothing once the driver wrote DONE or STOPPED, or while it
# holds its lock (flock in the driver). Lives on the root disk because {data8t} mounts late.
S={data.data8t}/actworld/step2
for i in $(seq 1 60); do mountpoint -q {data8t} && [ -x $S/run_step2.sh ] && break; sleep 30; done
[ -x $S/run_step2.sh ] || exit 0
tail -1 $S/status 2>/dev/null | grep -qE ' (DONE|STOPPED)' && exit 0
flock -n $S/run_step2.lock true || exit 0          # running
cd $S && setsid nohup ./run_step2.sh >/dev/null 2>&1 < /dev/null &

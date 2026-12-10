#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# H23.r2: start frozen training only if the GPU and RAM have room; stop it if free RAM falls under 20 GB.
cd ${DAWAM_DIR}
G=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print int(($1-$2)/1024)}')
R=$(free -g | awk '/Mem:/{print $7}')
echo "free now: GPU ${G} GB, RAM ${R} GB"
[ "$G" -ge 30 ] || { echo "GPU has under 30 GB free: not starting"; exit 1; }
[ "$R" -ge 40 ] || { echo "RAM has under 40 GB free: not starting"; exit 1; }
pgrep -u "$USER" -f "run_training|cache_navsim|paddock.cli" >/dev/null && { echo "another job of ours is running: not starting"; exit 1; }
nohup bash -c '
  echo "$(date) training start"
  setsid taskset -c 8-15 nice -n 10 bash train_frozen_full.sh > train_frozen_full.log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do
    A=$(free -g | awk "/Mem:/{print \$7}")
    if [ "$A" -lt 20 ]; then echo "$(date) RAM low ($A GB): stopping training"; kill -- -$P; sleep 10; kill -9 -- -$P 2>/dev/null; break; fi
    sleep 30
  done
  wait $P; echo "$(date) training exit=$?"
' > train_guard.log 2>&1 &
echo "started. Watch: tail -f ${DAWAM_DIR}/frozen_full.log"

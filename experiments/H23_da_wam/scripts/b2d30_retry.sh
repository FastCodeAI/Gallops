#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), DRIVEJEPA_CACHE, H22_STEP2_RESULTS (H22 step 2's results store).
# H23 P9, second pass: released DA-WAM's run resumed for its one unfinished route (24258: the evaluator exited 1
# after 65.5 min), then released Drive-JEPA fresh on all 30 (its first run, 20261210T211617-8d2206, drove no
# route: CUDA out of memory at load, when other jobs filled the shared GPU). One at a time; stops a model if free
# RAM falls under 20 GB.
# A third pass (b2d30_retry2.sh, not kept: the same run() with --resume 20261211T042406-8d2206) finished Drive-JEPA's
# last two routes: 17655 (evaluator exited 1) and 26458 (hit the 240 min per-route limit).
cd ${PADDOCK_DAWAM}
R=14194,17598,17655,18356,1956,2373,24211,24258,24294,24785,2539,26406,26458,2668,26944,27506,27529,28111,2844,2847,2989,3074,3255,3482,3520,3676,3712,3717,3800,4183
run() {  # $1 model, $2 log, rest: extra args
  m=$1; log=$2; shift 2
  echo "$(date) $m: start $*"
  PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 \
    PADDOCK_CONFIG=${PADDOCK_RUNS}/gate/smoke/dawam-released-fix/paddock.toml \
    setsid taskset -c 4-7 nice ../Paddock/.venv/bin/python -m paddock.cli run --bench bench2drive --model $m --scene $R "$@" \
    > $log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do
    A=$(free -g | awk '/Mem:/{print $7}')
    if [ "$A" -lt 20 ]; then echo "$(date) RAM low ($A GB): stopping $m"; kill -- -$P; sleep 10; kill -9 -- -$P 2>/dev/null; exit 1; fi
    sleep 30
  done
  wait $P; echo "$(date) $m: done, exit=$?"
}
run dawam ${DAWAM_DIR}/bench/b2d30_dawam_resume.log --resume 20261210T180515-f73570
run drivejepa ${DAWAM_DIR}/bench/b2d30_drivejepa2.log

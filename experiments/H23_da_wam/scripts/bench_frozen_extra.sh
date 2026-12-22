#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), DRIVEJEPA_CACHE, H22_STEP2_RESULTS (H22 step 2's results store).
# H23.r2's two larger closed-loop sets (P10, P11), after bench_frozen.sh has ended: neuroNCAP's 20 official pairs, once each
# then P9's 30 Bench2Drive routes. One at a time; stops if the server's free RAM falls under 20 GB.
D=${DAWAM_DIR}; W=${PADDOCK_DAWAM}
CFG=${PADDOCK_RUNS}/gate/smoke/dawam-frozen/paddock.toml
H22=${H22_STEP2_RESULTS}
PY=$W/../Paddock/.venv/bin/python
NCAP=0099,0101,0103,0106,0108,0110,0278,0331,0346,0783,0796,0921,0923,0966
B2D=14194,17598,17655,18356,1956,2373,24211,24258,24294,24785,2539,26406,26458,2668,26944,27506,27529,28111,2844,2847,2989,3074,3255,3482,3520,3676,3712,3717,3800,4183
until grep -q 'benchmarks ended\|RAM low' $D/bench_guard.log; do sleep 60; done
grep -q 'RAM low' $D/bench_guard.log && { echo "$(date) the first benchmarks were stopped for RAM: not starting"; exit 1; }
cd $W
run() {  # $1 bench, $2 log, rest: arguments; resumes failed units up to twice; sets RUN
  local b=$1 log=$2 pass extra=(); shift 2; RUN=
  for pass in 0 1 2; do
    [ $pass -gt 0 ] && log=${log%.log}_resume$pass.log
    echo "$(date) $b: pass $pass ${extra[*]}"
    PADDOCK_NCAP_MANAGE_RENDERER=true PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 PADDOCK_CONFIG=$CFG \
      setsid taskset -c 4-7 nice $PY -m paddock.cli run --bench $b --model dawam "$@" "${extra[@]}" > $log 2>&1 &
    P=$!
    while kill -0 $P 2>/dev/null; do
      A=$(free -g | awk '/Mem:/{print $7}')
      if [ "$A" -lt 20 ]; then
        echo "$(date) RAM low ($A GB): stopping $b"
        K=$(pstree -pT $P | grep -o '([0-9]*)' | tr -d '()'); kill $K 2>/dev/null; sleep 15; kill -9 $K 2>/dev/null; exit 1
      fi
      sleep 30
    done
    wait $P; echo "$(date) $b: exit=$?, $(grep -c FAILED $log) failed"
    RUN=$(grep -oE "results/$b/dawam/[0-9]{8}T[0-9]{6}-[0-9a-f]+" $log | tail -1 | xargs -r basename)
    [ -n "$RUN" ] && grep -q FAILED $log || break
    extra=(--resume $RUN)
  done
}
cmp() { PYTHONPATH=src PADDOCK_CONFIG=$CFG $PY -m tools.gate compare --results results "$@"; }
run neuroncap $D/bench/frozen_ncap20.log --scene $NCAP --runs 1
[ -n "$RUN" ] && cmp --bench neuroncap --baseline drivejepa:20261207T064622-a9117d --baseline-results $H22 \
  --candidate dawam:$RUN --allow-config runs --json $D/bench/frozen_ncap20_compare.json
run bench2drive $D/bench/frozen_b2d30.log --scene $B2D
[ -n "$RUN" ] && cmp --bench bench2drive --baseline drivejepa:20261211T042406-8d2206 --baseline-results results \
  --candidate dawam:$RUN --json $D/bench/frozen_b2d30_compare.json
echo "$(date) extra benchmarks ended"

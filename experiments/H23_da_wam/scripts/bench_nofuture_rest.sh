#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS and DAWAM_NAS_WORK (NAS folders),
# PADDOCK_DAWAM (paddock checkout), PADDOCK_RUNS, PADDOCK_SITE, PADDOCK_REPOS, DRIVEJEPA_CACHE, H22_STEP2_RESULTS, MODEL_ENV, LOCAL_RUNS.
# H23.r4 (future off, anchor loss off): Bench2Drive 30 and AlpaSim 30 (neuroNCAP 20 later: its renderer reads the NAS),
# then the open-loop gate tier. Each run is paired with r2's Drive-JEPA baseline.
# Drive-JEPA baseline. Stops a run if free RAM drops under 20 GB; resumes failed units up to twice.
D=${DAWAM_DIR}; W=${PADDOCK_DAWAM}
CFG=${PADDOCK_RUNS}/gate/smoke/dawam-nofuture/paddock.toml
CFG30=$D/bench/paddock_nofuture_alpasim30.toml
H22=${H22_STEP2_RESULTS}
PY=$W/../Paddock/.venv/bin/python
CK=${DAWAM_DIR}/ckpt_local/h23_nofuture_last.ckpt
PT=${DRIVEJEPA_CACHE}/vitl_merge_3dataset_e50.pt
NCAP=0099,0101,0103,0106,0108,0110,0278,0331,0346,0783,0796,0921,0923,0966
B2D=14194,17598,17655,18356,1956,2373,24211,24258,24294,24785,2539,26406,26458,2668,26944,27506,27529,28111,2844,2847,2989,3074,3255,3482,3520,3676,3712,3717,3800,4183
cd $W
run() {  # $1 bench, $2 config, $3 log, rest: arguments; sets RUN
  local b=$1 cfg=$2 log=$3 pass extra=(); shift 3; RUN=
  for pass in 0 1 2; do
    [ $pass -gt 0 ] && log=${log%.log}_resume$pass.log
    echo "$(date) $b: pass $pass ${extra[*]}, log $log"
    PADDOCK_NCAP_MANAGE_RENDERER=true PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 PADDOCK_CONFIG=$cfg \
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
    if grep -q "node failed" $log || [ -z "$RUN" ]; then echo "$(date) $b: NO RUN MADE (see $log): stopping"; exit 1; fi
    [ -n "$RUN" ] && grep -q FAILED $log || break
    extra=(--resume $RUN)
  done
}
cmp() { PYTHONPATH=src PADDOCK_CONFIG=$CFG $PY -m tools.gate compare --results results "$@"; }
run bench2drive $CFG $D/bench/nofuture_b2d30.log --scene $B2D
[ -n "$RUN" ] && cmp --bench bench2drive --baseline drivejepa:20261211T042406-8d2206 --baseline-results results \
  --candidate dawam:$RUN --json $D/bench/nofuture_b2d30_compare.json
run alpasim $CFG30 $D/bench/nofuture_alpasim30.log
[ -n "$RUN" ] && cmp --bench alpasim --baseline drivejepa:20261206T180744-538ed6 --baseline-results $H22 \
  --candidate dawam:$RUN --allow-config driver_profile --json $D/bench/nofuture_alpasim30_compare.json
echo "$(date) r4 B2D 30 and AlpaSim 30 ended"
# then r3's gate quick tier without neuroncap_quick: the NAS-light ones first, kitscenes and nuscenes (images on the NAS) last.
PYTHONPATH=src $PY -m tools.gate smoke --model dawam --baseline ${PADDOCK_SITE}/queue/baselines/drivejepa.toml --tier quick \
  --bench navsim --bench bench2drive_quick --bench alpasim_quick --bench kitscenes --bench nuscenes \
  --env DAWAM_CHECKPOINT=$CK --env DAWAM_ENCODER=2.0 --env DAWAM_FUTURE=off --env DAWAM_PRETRAIN=$PT \
  --label dawam-nofuture-gate --keep-going --execute --json $D/bench/nofuture_gate.json
echo "$(date) r4 gate quick tier ended, exit=$?"

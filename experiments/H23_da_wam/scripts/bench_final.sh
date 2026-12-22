#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO, H22_STEP2_RESULTS (H22 step 2's results store).
# After AlpaSim 30 ends: re-run its failed scenes (resume keeps finished ones; up to 2 passes, bridge imports
# warmed first, as H22-actworld's step-2 script does), then pair with Drive-JEPA's 30-scene run and write SUMMARY.txt.
D=${DAWAM_DIR}; W=${PADDOCK_DAWAM}
CFG=$D/bench/paddock_alpasim30.toml
ALPY=${ALPASIM_REPO}/.venv/bin/python

RUN=20261208T081016-5fcf43

LOG=$D/bench/alpasim30_released_v2.log
cd $W
for pass in 1 2; do
  grep -q 'FAILED' $LOG || break
  echo "$(date) pass $pass: $(grep -c FAILED $LOG) failed in last log, resuming $RUN"
  (cd /tmp && PYTHONPATH=$W/src $ALPY -c "import paddock.adapters.benchmarks.alpasim.bridge") >/dev/null 2>&1
  LOG=$D/bench/alpasim30_resume$pass.log
  PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 PADDOCK_CONFIG=$CFG taskset -c 4-7 nice \
    ../Paddock/.venv/bin/python -m paddock.cli run --bench alpasim --model dawam --resume $RUN > $LOG 2>&1
done
N=$(python3 -c "import json;print(len({json.loads(l).get('sample_id') for l in open('${PADDOCK_RUNS}/alpasim/dawam/$RUN/samples.jsonl')}))" 2>/dev/null)
{
  echo "AlpaSim 30: released DA-WAM run $RUN, ${N:-?} scenes with records; failed in last pass: $(grep -c FAILED $LOG)"
  PYTHONPATH=src ../Paddock/.venv/bin/python -m tools.gate compare --bench alpasim \
    --baseline drivejepa:20261206T180744-538ed6 --baseline-results ${H22_STEP2_RESULTS} \
    --candidate dawam:$RUN --allow-config driver_profile --json $D/bench/alpasim30_compare.json
  echo; echo "Our small model (A3), NAVSIM gate set:"; grep -A1 '^navsim  ' $D/bench_queue2.log | tail -2
} > $D/bench/SUMMARY.txt 2>&1
echo "$(date) summary written"

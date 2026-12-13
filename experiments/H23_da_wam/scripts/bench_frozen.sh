#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), DRIVEJEPA_CACHE, H22_STEP2_RESULTS (H22 step 2's results store).
# H23.r2, the frozen model's benchmarks, strictly one after another: the gate (--tier all), then AlpaSim's 30 scenes
# (P7, the decider) with up to 2 resumes of failed scenes, paired with H22 step 2's Drive-JEPA run.
D=${DAWAM_DIR}; W=${PADDOCK_DAWAM}
CK=${DAWAM_NAS}/exp/ke/h23_frozen/12.12_00.00/checkpoints/last.ckpt
PT=${DRIVEJEPA_CACHE}/vitl_merge_3dataset_e50.pt
PY=$W/../Paddock/.venv/bin/python
cd $W
echo "$(date) 1/2 frozen, all gate benchmarks"
PYTHONPATH=src $PY -m tools.gate smoke --model dawam --baseline ${PADDOCK_SITE}/queue/baselines/drivejepa.toml --tier all \
  --env DAWAM_CHECKPOINT=$CK --env DAWAM_ENCODER=2.0 --env DAWAM_PRETRAIN=$PT \
  --label dawam-frozen --keep-going --execute --json $D/bench/frozen_all.json
echo "$(date) 1/2 done, exit=$?"

echo "$(date) 2/2 frozen, AlpaSim 30 scenes"
CFG=$D/bench/paddock_frozen_alpasim30.toml; LOG=$D/bench/frozen_alpasim30.log
run30() { PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 PADDOCK_CONFIG=$CFG taskset -c 4-7 nice \
  $PY -m paddock.cli run --bench alpasim --model dawam "$@"; }
run30 > $LOG 2>&1; echo "$(date) first pass exit=$?"
RUN=$(grep -oE 'results/alpasim/dawam/[0-9]{8}T[0-9]{6}-[0-9a-f]+' $LOG | tail -1 | xargs -r basename)
for pass in 1 2; do
  [ -n "$RUN" ] && grep -q 'FAILED' $LOG || break
  echo "$(date) resume $pass: $(grep -c FAILED $LOG) failed, run $RUN"
  LOG=$D/bench/frozen_alpasim30_resume$pass.log; run30 --resume $RUN > $LOG 2>&1
done
echo "$(date) AlpaSim 30 run: ${RUN:-none}"
[ -n "$RUN" ] && PYTHONPATH=src $PY -m tools.gate compare --bench alpasim \
  --baseline drivejepa:20261206T180744-538ed6 --baseline-results ${H22_STEP2_RESULTS} \
  --candidate dawam:$RUN --results results --allow-config driver_profile --json $D/bench/frozen_alpasim30_compare.json
echo "$(date) 2/2 done"

#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# Re-run after the lateral-input fix (Paddock df5dba3). Strictly one after another; the gate runs one
# benchmark at a time, niced, on 4 cores, waiting for free GPU memory.
#   1. released DA-WAM, every gate benchmark
#   2. released DA-WAM, AlpaSim's 30 scenes (the decider; Drive-JEPA's is H22-actworld's 20261206T180744-538ed6)
#   3. our small DA-WAM (A3), NAVSIM gate set
cd ${PADDOCK_DAWAM}
PY=../Paddock/.venv/bin/python
BASE=${PADDOCK_SITE}/queue/baselines/drivejepa.toml
OUT=${DAWAM_DIR}/bench; mkdir -p $OUT
OURS=${DAWAM_DIR}/exp/ke/h22_small_a3/12.07_23.34/checkpoints/last.ckpt

echo "$(date) 1/3 released, all gate benchmarks"
PYTHONPATH=src $PY -m tools.gate smoke --model dawam --baseline $BASE --tier all \
  --label dawam-released-fix --keep-going --execute --json $OUT/released_all_fix.json
echo "$(date) 1/3 done, exit=$?"

echo "$(date) 2/3 released, AlpaSim 30 scenes"
PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 \
  PADDOCK_CONFIG=${PADDOCK_RUNS}/gate/smoke/dawam-released-fix/paddock.toml \
  taskset -c 4-7 nice $PY -m paddock.cli run --bench alpasim --model dawam > $OUT/alpasim30_released.log 2>&1
echo "$(date) 2/3 done, exit=$?"

echo "$(date) 3/3 ours (A3) on navsim"
PYTHONPATH=src $PY -m tools.gate smoke --model dawam --baseline $BASE --bench navsim \
  --env DAWAM_CHECKPOINT=$OURS --label dawam-ours-small-fix --keep-going --execute --json $OUT/ours_navsim_fix.json
echo "$(date) 3/3 done, exit=$?"

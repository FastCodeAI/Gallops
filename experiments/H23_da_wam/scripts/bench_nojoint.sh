#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS and DAWAM_NAS_WORK (NAS folders),
# PADDOCK_DAWAM (paddock checkout), PADDOCK_RUNS, PADDOCK_SITE, PADDOCK_REPOS, DRIVEJEPA_CACHE, H22_STEP2_RESULTS, MODEL_ENV, LOCAL_RUNS.
# H23.r3 (future on, anchor loss off) benchmarks: r2's gate set, every tier, one after another.
D=${DAWAM_DIR}; W=${PADDOCK_DAWAM}
CK=${DAWAM_NAS}/exp/ke/h23_nojoint/12.23_17.56/checkpoints/last.ckpt
PT=${DRIVEJEPA_CACHE}/vitl_merge_3dataset_e50.pt
PY=$W/../Paddock/.venv/bin/python
cd $W
echo "$(date) r3 nojoint, all gate benchmarks"
PYTHONPATH=src $PY -m tools.gate smoke --model dawam --baseline ${PADDOCK_SITE}/queue/baselines/drivejepa.toml --tier all \
  --env DAWAM_CHECKPOINT=$CK --env DAWAM_ENCODER=2.0 --env DAWAM_PRETRAIN=$PT \
  --label dawam-nojoint --keep-going --execute --json $D/bench/nojoint_all.json
echo "$(date) done, exit=$?"

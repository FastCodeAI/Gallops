#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# Our small DA-WAM (A3, 10% of navtrain) on every other gate benchmark, the same plan the released weights ran
# (quick tier, then neuroNCAP 15 / Bench2Drive 7 / AlpaSim 10). Starts after the AlpaSim 30 retry (bench_final2).
D=${DAWAM_DIR}
until grep -q 'summary written' $D/bench_final2.log; do sleep 60; done
cd ${PADDOCK_DAWAM}
OURS=$D/exp/ke/h22_small_a3/12.07_23.34/checkpoints/last.ckpt
echo "$(date) small model, other benchmarks: start"
PYTHONPATH=src ../Paddock/.venv/bin/python -m tools.gate smoke --model dawam --baseline ${PADDOCK_SITE}/queue/baselines/drivejepa.toml \
  --tier all --bench kitscenes --bench nuscenes --bench neuroncap --bench bench2drive --bench alpasim \
  --env DAWAM_CHECKPOINT=$OURS --label dawam-ours-small-rest --keep-going --execute --json $D/bench/ours_rest.json
echo "$(date) small model, other benchmarks: done, exit=$?"

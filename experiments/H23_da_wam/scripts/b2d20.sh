#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# Bench2Drive, 13 more routes (the gate's own seeded draw at n=20, minus its 7), one model at a time:
# released DA-WAM, then released Drive-JEPA. Same config the gate's 7-route run used.
cd ${PADDOCK_DAWAM}
R=14194,17655,24294,2539,26406,26458,2668,26944,27529,3520,3676,3712,3800
for m in dawam drivejepa; do
  echo "$(date) $m: start"
  PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 \
    PADDOCK_CONFIG=${PADDOCK_RUNS}/gate/smoke/dawam-released-fix/paddock.toml \
    taskset -c 4-7 nice ../Paddock/.venv/bin/python -m paddock.cli run --bench bench2drive --model $m --scene $R \
    > ${DAWAM_DIR}/bench/b2d13_$m.log 2>&1
  echo "$(date) $m: done, exit=$?"
done

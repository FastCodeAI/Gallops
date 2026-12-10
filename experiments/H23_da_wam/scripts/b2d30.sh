#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# H23 P9: Bench2Drive, the gate's seeded 30 routes, released DA-WAM then released Drive-JEPA, one at a time.
# Stops the running model if free RAM falls under 20 GB.
cd ${PADDOCK_DAWAM}
R=14194,17598,17655,18356,1956,2373,24211,24258,24294,24785,2539,26406,26458,2668,26944,27506,27529,28111,2844,2847,2989,3074,3255,3482,3520,3676,3712,3717,3800,4183
for m in dawam drivejepa; do
  echo "$(date) $m: start"
  PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 \
    PADDOCK_CONFIG=${PADDOCK_RUNS}/gate/smoke/dawam-released-fix/paddock.toml \
    setsid taskset -c 4-7 nice ../Paddock/.venv/bin/python -m paddock.cli run --bench bench2drive --model $m --scene $R \
    > ${DAWAM_DIR}/bench/b2d30_$m.log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do
    A=$(free -g | awk '/Mem:/{print $7}')
    if [ "$A" -lt 20 ]; then echo "$(date) RAM low ($A GB): stopping $m"; kill -- -$P; sleep 10; kill -9 -- -$P 2>/dev/null; exit 1; fi
    sleep 30
  done
  wait $P; echo "$(date) $m: done, exit=$?"
done

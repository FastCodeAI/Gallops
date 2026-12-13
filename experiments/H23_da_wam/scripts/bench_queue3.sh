#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# After bench_queue2 ends: released DA-WAM on AlpaSim's 30 scenes. bench_queue2's step 2 used the gate's
# config, whose scene_set is the 10-scene gate set; this config differs from it in scene_set alone, and
# matches Siddesh's step-2 config (the Drive-JEPA 30-scene baseline) in [benchmarks.alpasim].
cd ${DAWAM_DIR}
until grep -q '3/3 done' bench_queue2.log; do sleep 60; done
cd ${PADDOCK_DAWAM}
echo "$(date) AlpaSim 30 start"
PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 PADDOCK_CONFIG=${DAWAM_DIR}/bench/paddock_alpasim30.toml \
  taskset -c 4-7 nice ../Paddock/.venv/bin/python -m paddock.cli run --bench alpasim --model dawam \
  > ${DAWAM_DIR}/bench/alpasim30_released_v2.log 2>&1
echo "$(date) AlpaSim 30 done, exit=$?"

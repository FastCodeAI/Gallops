cd ${PADDOCK_DAWAM}
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
R=14194,17655,24294,2539,26406,26458,2668,26944,27529,3520,3676,3712,3800
echo "$(date) drivejepa: start"
PYTHONUNBUFFERED=1 PYTHONPATH=src PADDOCK_BASE_PORT=9700 \
  PADDOCK_CONFIG=${PADDOCK_RUNS}/gate/smoke/dawam-released-fix/paddock.toml \
  taskset -c 4-7 nice ../Paddock/.venv/bin/python -m paddock.cli run --bench bench2drive --model drivejepa --scene $R \
  > ${DAWAM_DIR}/bench/b2d13_drivejepa.log 2>&1
echo "$(date) drivejepa: done, exit=$?"

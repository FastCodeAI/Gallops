#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# H23.r2: DA-WAM feature/target cache (images + the 0.5 s future frame) for all of navtrain, on the NAS.
# Same builder as r1's 10% cache (scripts/cache_navsim_v1.sh as released, default split navtrain).
cd ${DAWAM_DIR}
export MODEL_ENV=${MODEL_ENV} OPENSCENE_DATA_ROOT=$PWD/openscene_full \
  NAVSIM_EXP_ROOT=${DAWAM_NAS}/exp CACHE_PATH=${DAWAM_NAS}/cache_full CACHE_WORKERS=8
mkdir -p $NAVSIM_EXP_ROOT
nice bash code_frozen/scripts/cache_navsim_v1.sh

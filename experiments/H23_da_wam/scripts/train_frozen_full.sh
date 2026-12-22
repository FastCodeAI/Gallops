#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# H23.r2 full run: start only after cache_full.sh has finished.
# Pipeline test already passed on 2026-12-08 (1 epoch on the 10% cache, val 0.868).
# As run, this held 22 GB of the shared card for the whole run (DAWAM_GPU_RESERVE_GB below). small.sh now also needs
# DAWAM_GPU_RESERVE_AGREED=1 for that, so rerunning this file as it stands reserves nothing.
cd ${DAWAM_DIR}
N=$(find ${DAWAM_NAS}/cache_full -name da_wam_target.gz | wc -l)
echo "$(date) cache: $N scenes with targets"
[ "$N" -gt 75000 ] || { echo "too few cached scenes, full run not started"; exit 1; }
X=${DRIVEJEPA_CACHE}
export DAWAM_TREE=$PWD/code_frozen DAWAM_OUT=${DAWAM_NAS} MODEL_ENV=${MODEL_ENV} \
  OPENSCENE_DATA_ROOT=$PWD/openscene_full CACHE_PATH=${DAWAM_NAS}/cache_full \
  PRETRAIN_PT_PATH=$X/vitl_merge_3dataset_e50.pt DRIVEJEPA_CKPT=$X/drive_jepa_perception_based_agent_vitl_v2.ckpt \
  DA_WAM_METRIC_CACHE_ROOT=$PWD/da_wam_cache VJEPA2_CODE=$PWD/vjepa2_official EXPERIMENT_NAME=h23_frozen \
  DAWAM_GPU_RESERVE_GB=22 CHECKPOINT_SAVE_TOP_K=-1  # hold 22 GB of the shared card from start-up; keep every epoch
echo "$(date) H23.r2 full run: start"
bash ${GALLOPS}/experiments/H23_da_wam/scripts/small.sh frozen > frozen_full.log 2>&1
echo "$(date) H23.r2 full run: exit=$?"

#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# H23.r2 pipeline test: 1 epoch on r1's 10% cache, anchor loss on from the start. Scores not used.
cd ${DAWAM_DIR}
X=${DRIVEJEPA_CACHE}
export DAWAM_TREE=$PWD/code_frozen DAWAM_OUT=$PWD MODEL_ENV=${MODEL_ENV} OPENSCENE_DATA_ROOT=$PWD/openscene \
  PRETRAIN_PT_PATH=$X/vitl_merge_3dataset_e50.pt DRIVEJEPA_CKPT=$X/drive_jepa_perception_based_agent_vitl_v2.ckpt \
  DA_WAM_METRIC_CACHE_ROOT=$PWD/da_wam_cache VJEPA2_CODE=$PWD/vjepa2_official \
  MAX_EPOCHS=1 POSTTRAJ_JOINT_WARMUP_EPOCHS=0 POSTTRAJ_JOINT_RAMP_EPOCHS=0 EXPERIMENT_NAME=h23_frozen_test
bash ${GALLOPS}/experiments/H23_da_wam/scripts/small.sh frozen

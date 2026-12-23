#!/usr/bin/env bash
# H23.r3 / H23.r4: the frozen model (r2) with its parts switched off, to see where r2's gain comes from.
#   nojoint  (r3)  future on, anchor loss off      r2 vs r3 = what the anchor loss adds
#   nofuture (r4)  future off, anchor loss off     r3 vs r4 = what the future adds
# Everything else is r2's: frozen released Drive-JEPA, all of navtrain, 10 epochs, seed 0, one GPU, every epoch kept.
# "test" first: 1 epoch on r1's 10% cache, to see that it starts, trains the right parts and saves. Run ONE at a time.
# With machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV.
# No GPU memory is reserved (r2 held 22 GB for its whole run; see small.sh).
set -euo pipefail
ARM="${1:?usage: train_ablation.sh nojoint|nofuture test|full}" MODE="${2:?usage: train_ablation.sh nojoint|nofuture test|full}"
case "$ARM" in
  nojoint) export FUTURE=true JOINT=false ;;
  nofuture) export FUTURE=false JOINT=false ;;
  *) echo "arm must be nojoint or nofuture" >&2; exit 2 ;;
esac
cd "${DAWAM_DIR}"
X="${DRIVEJEPA_CACHE}"
export DAWAM_TREE=$PWD/code_frozen DAWAM_OUT="${DAWAM_NAS}" MODEL_ENV="${MODEL_ENV}" \
  PRETRAIN_PT_PATH=$X/vitl_merge_3dataset_e50.pt DRIVEJEPA_CKPT=$X/drive_jepa_perception_based_agent_vitl_v2.ckpt \
  DA_WAM_METRIC_CACHE_ROOT=$PWD/da_wam_cache VJEPA2_CODE=$PWD/vjepa2_official
case "$MODE" in
  test) export OPENSCENE_DATA_ROOT=$PWD/openscene CACHE_PATH=$PWD/cache_small MAX_EPOCHS=1 \
          EXPERIMENT_NAME=h23_${ARM}_test ;;
  full)
    N=$(find "${DAWAM_NAS}/cache_full" -name da_wam_target.gz | wc -l)
    [ "$N" -gt 75000 ] || { echo "only $N cached scenes, not started" >&2; exit 1; }
    export OPENSCENE_DATA_ROOT=$PWD/openscene_full CACHE_PATH="${DAWAM_NAS}/cache_full" \
      EXPERIMENT_NAME=h23_${ARM} CHECKPOINT_SAVE_TOP_K=-1 ;;
  *) echo "mode must be test or full" >&2; exit 2 ;;
esac
LOG="${DAWAM_NAS}/${EXPERIMENT_NAME}.log"
# RESUME_CKPT=<run>/checkpoints/last.ckpt continues a stopped run (H23.r3 stopped in epoch 7 on a NAS read error,
# 2026-12-23); it writes its own log so the first part's stays, and its epochs land in a new dated folder.
if [[ -n "${RESUME_CKPT:-}" ]]; then
  [[ -f "${RESUME_CKPT}" ]] || { echo "RESUME_CKPT not found: ${RESUME_CKPT}" >&2; exit 1; }
  export RESUME_CKPT; LOG="${DAWAM_NAS}/${EXPERIMENT_NAME}_resume_$(date +%m%d_%H%M).log"
fi
echo "$(date) ${EXPERIMENT_NAME} (FUTURE=$FUTURE JOINT=$JOINT): start, log ${LOG}"
set +e
bash "${GALLOPS}/experiments/H23_da_wam/scripts/small.sh" frozen > "${LOG}" 2>&1
echo "$(date) ${EXPERIMENT_NAME}: exit=$?"

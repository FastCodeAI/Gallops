#!/usr/bin/env bash
# H23 small scale: DA-WAM's released code (LeapWM/da-wam 2a97caf) + overlay recipes/dawam_paper/overlay/small,
# on a seeded 10% of navtrain (98 train + 21 val logs), one GPU. Every path comes from the environment, so this
# file names no machine root (tests/test_portability.py):
#
#   DAWAM_TREE     the built tree: python -m gallops.drivejepa_wajepa.code --drivejepa <da-wam checkout>
#                  --overlay recipes/dawam_paper/overlay/small --out $DAWAM_TREE
#                  then python scripts/navtrain_small.py $DAWAM_TREE (the 10% split's scene list)
#   DAWAM_OUT      where caches, checkpoints and logs go (needs ~40 GB for the small cache)
#   MODEL_ENV      the Python 3.9 environment (torch for this GPU, mmcv-full 1.7.2, navsim's requirements)
#   OPENSCENE_DATA_ROOT  navsim_logs/trainval, sensor_blobs/trainval, maps
#   PRETRAIN_PT_PATH     V-JEPA 2.1 ViT-L (DA-WAM's checkpoints/vjepa2_1_vitl.pt)
#   DA_WAM_METRIC_CACHE_ROOT  train_metric_cache/ (Drive-JEPA's, v1) and anchors_scores_v1_full_fp16/ (DA-WAM's)
#   VJEPA2_CODE    facebookresearch/vjepa2 at 204698b: DA-WAM's release vendors only src/, and V-JEPA 2.1's model
#                  (app/vjepa_2_1) is imported from here; it goes after the vendored copy, so src/ stays DA-WAM's
#
#   small.sh cache          the feature/target cache (images + the 0.5 s future frame), CPU
#   small.sh c|a2           stage 1, 10 epochs: c = future off (the paper's "no future prediction"), a2 = on
#   small.sh a3 <a2 ckpt>   stage 2 (safety refinement) from a2's last checkpoint
#   small.sh frozen         H23.r2: released Drive-JEPA loaded and frozen, only the future predictor and scorer
#                           train (needs the tree built with overlay frozen too). Extra environment:
#                           DRIVEJEPA_CKPT (released Drive-JEPA weights); PRETRAIN_PT_PATH is then Drive-JEPA's
#                           V-JEPA 2.0 encoder (vitl_merge_3dataset_e50.pt); CACHE_PATH may name another cache
#
# Every arm: batch 8 x 8 accumulated (the paper's 8 GPUs x 8), bf16, seed 0, the same cache and epochs.
set -euo pipefail
: "${DAWAM_TREE:?}" "${DAWAM_OUT:?}" "${MODEL_ENV:?}" "${OPENSCENE_DATA_ROOT:?}"
export MODEL_ENV OPENSCENE_DATA_ROOT
export NAVSIM_EXP_ROOT="$DAWAM_OUT/exp"
export CACHE_PATH="${CACHE_PATH:-$DAWAM_OUT/cache_small}"
mkdir -p "$NAVSIM_EXP_ROOT"

common_train_env() {
  : "${PRETRAIN_PT_PATH:?}" "${DA_WAM_METRIC_CACHE_ROOT:?}" "${VJEPA2_CODE:?}"
  export PYTHONPATH="$VJEPA2_CODE"  # the launcher prepends the tree and its vendored vjepa2
  # Off unless asked for twice. DAWAM_GPU_RESERVE_GB holds that much of the shared card from start-up to the end
  # (scripts/gpu_reserve/sitecustomize.py), so the out-of-memory error lands on whichever colleague's job grows next,
  # not on this one. H23.r2 held 22 GB for all 32.7 GPU hours. Reserving is a box-wide decision, not a launcher's:
  # set DAWAM_GPU_RESERVE_AGREED=1 only when the team has agreed it for this run.
  if [[ -n "${DAWAM_GPU_RESERVE_GB:-}" && "${DAWAM_GPU_RESERVE_AGREED:-}" != 1 ]]; then
    echo "DAWAM_GPU_RESERVE_GB is set but not agreed (DAWAM_GPU_RESERVE_AGREED=1): not reserving" >&2
    unset DAWAM_GPU_RESERVE_GB
  fi
  [[ -n "${DAWAM_GPU_RESERVE_GB:-}" ]] && export DAWAM_GPU_RESERVE_GB PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_reserve:$PYTHONPATH"
  export PRETRAIN_PT_PATH DA_WAM_METRIC_CACHE_ROOT
  export NUM_GPUS=1 BATCH_SIZE=8 MAX_EPOCHS="${MAX_EPOCHS:-10}" DATALOADER_NUM_WORKERS=8
  export TRAINER_STRATEGY=auto CHECKPOINT_SAVE_LAST=true CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
}

case "${1:-}" in
  cache)
    # scripts/cache_navsim_v1.sh as released, restricted to the 10% split; images missing on disk fail that scene
    exec bash "$DAWAM_TREE/scripts/cache_navsim_v1.sh" train_test_split=navtrain_small
    ;;
  c|a2)
    common_train_env
    [[ "$1" == c ]] && export POSTTRAJ_FUTURE_ENABLED=False || export POSTTRAJ_FUTURE_ENABLED=True
    # JOINT=false drops the counterfactual anchor loss. The released code scores anchors only through the
    # future predictor (score_external_trajectories raises with the future off), so c cannot train with it:
    # its first run died at epoch 2, when the loss switched on. c vs a2 is therefore run with JOINT=false.
    JOINT="${JOINT:-true}"
    export EXPERIMENT_NAME="h22_small_$1$([[ "$JOINT" == true ]] || echo _nojoint)"
    # Joint30 as released (scripts/training/run_posttraj_future_joint30.sh): counterfactual joint training on
    export POSTTRAJ_STAGE2_ENABLED=false POSTTRAJ_JOINT_ENABLED="$JOINT"
    export POSTTRAJ_JOINT_WARMUP_EPOCHS=2 POSTTRAJ_JOINT_RAMP_EPOCHS=2  # 5 + 5 of 30 epochs, scaled to 10
    export POSTTRAJ_STAGE2_ANCHOR_CACHE_ROOT="$DA_WAM_METRIC_CACHE_ROOT/anchors_scores_v1_full_fp16"
    exec bash "$DAWAM_TREE/navsim_v1/scripts/training/run_posttraj_future_stageA.sh" \
      "trainer.params.accumulate_grad_batches=8" "seed=0"
    ;;
  a3)
    common_train_env
    : "${2:?a3 needs the a2 checkpoint}"
    export CHECKPOINT_PATH="$2" EXPERIMENT_NAME=h22_small_a3 MAX_EPOCHS="${MAX_EPOCHS_A3:-2}"
    export POSTTRAJ_STAGE2_ANCHOR_CACHE_ROOT="$DA_WAM_METRIC_CACHE_ROOT/anchors_scores_v1_full_fp16"
    exec bash "$DAWAM_TREE/navsim_v1/scripts/training/run_posttraj_joint_e15_safety_final.sh" \
      "trainer.params.accumulate_grad_batches=8" "seed=0"
    ;;
  frozen)
    common_train_env
    : "${DRIVEJEPA_CKPT:?}"
    # Drive-JEPA's encoder: V-JEPA 2.0 ViT-L, full fine-tune (no LoRA), as released Drive-JEPA was trained
    export VJEPA_VERSION=2.0 IMAGE_ARCHITECTURE=vit_large USE_LORA=False
    # FUTURE and JOINT default to r2 (both on). The ablations (r3, r4) turn them off: JOINT=false drops the anchor
    # loss; FUTURE=false also needs JOINT=false, because the released code scores anchors only through the future
    # (r1's control C died at epoch 2 for this). With the future off the model is Drive-JEPA's own scorer, all of
    # whose tensors load, so r4 is released Drive-JEPA with its scorer trained 10 more epochs.
    FUTURE="${FUTURE:-true}" JOINT="${JOINT:-true}"
    if [[ "$FUTURE" == false && "$JOINT" == true ]]; then
      echo "FUTURE=false needs JOINT=false: the anchor loss runs only through the future" >&2; exit 2
    fi
    export POSTTRAJ_FUTURE_ENABLED="$([[ "$FUTURE" == true ]] && echo True || echo False)"
    export POSTTRAJ_STAGE2_ENABLED=false POSTTRAJ_JOINT_ENABLED="$JOINT"
    # 2 + 2 of 10 epochs, as r1; a 1-epoch pipeline test sets both to 0 so the anchor loss runs at least once
    export POSTTRAJ_JOINT_WARMUP_EPOCHS="${POSTTRAJ_JOINT_WARMUP_EPOCHS:-2}" POSTTRAJ_JOINT_RAMP_EPOCHS="${POSTTRAJ_JOINT_RAMP_EPOCHS:-2}"
    export POSTTRAJ_STAGE2_ANCHOR_CACHE_ROOT="$DA_WAM_METRIC_CACHE_ROOT/anchors_scores_v1_full_fp16"
    export EXPERIMENT_NAME="${EXPERIMENT_NAME:-h23_frozen}"
    exec bash "$DAWAM_TREE/navsim_v1/scripts/training/run_posttraj_future_stageA.sh" \
      "trainer.params.accumulate_grad_batches=8" "seed=0" \
      "+agent.config.posttraj_base_checkpoint=$DRIVEJEPA_CKPT" "+agent.config.posttraj_freeze_base=True"
    ;;
  *) echo "usage: small.sh cache | c | a2 | a3 <a2 checkpoint> | frozen" >&2; exit 2 ;;
esac

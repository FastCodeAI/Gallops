#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS and DAWAM_NAS_WORK (NAS folders),
# PADDOCK_DAWAM (paddock checkout), PADDOCK_RUNS, PADDOCK_SITE, PADDOCK_REPOS, DRIVEJEPA_CACHE, H22_STEP2_RESULTS, MODEL_ENV, LOCAL_RUNS.
# H23.r4 smoke: build the future-off network and load its checkpoint strictly, on the CPU.
cd ${PADDOCK_REPOS}/da-wam/navsim_v1
DAWAM_CHECKPOINT=${DAWAM_DIR}/ckpt_local/h23_nofuture_last.ckpt DAWAM_ENCODER=2.0 DAWAM_FUTURE=off DRIVEJEPA_MOMENTUM=off \
DAWAM_PRETRAIN=${DRIVEJEPA_CACHE}/vitl_merge_3dataset_e50.pt \
NAVSIM_DEVKIT_ROOT=${PADDOCK_REPOS}/da-wam/navsim_v1 PYTHONNOUSERSITE=1 \
PYTHONPATH=${PADDOCK_REPOS}/da-wam/navsim_v1:${PADDOCK_REPOS}/da-wam/navsim_v1/vjepa2:${PADDOCK_REPOS}/vjepa2:${PADDOCK_DAWAM}/src \
CUDA_VISIBLE_DEVICES= taskset -c 4-7 nice ${MODEL_ENV}/bin/python -c "
from paddock.adapters.models.dawam.policy import POLICY
p = POLICY(device='cpu'); p.load()
s = type(p.agent._transfuser_model.scorer if hasattr(p.agent, '_transfuser_model') else p.agent).__name__
print('LOAD OK, future', p.future, 'scorer', s)
"

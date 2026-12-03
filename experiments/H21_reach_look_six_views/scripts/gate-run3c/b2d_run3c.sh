#!/bin/bash
# Run 3C Bench2Drive gate (02 Dec 2026): bench2drive_quick (route 3717) then bench2drive (7 routes: 3717 24258 18356 17598
# 28111 3482 3255), model run3c from worktree gate-oct27, site config gate-oct27/paddock.toml (carla_port 5630, tm 11630:
# change the config if another CARLA sweep holds them), against the queue's released Drive-JEPA run. Settings for CARLA,
# each as LEAD samples were in training:
#   RUN3C_SCORE_DOMAIN=lead      comfort term = 1 (comfort is not labelled on CARLA)
#   RUN3C_FOLLOW=straight        FOLLOW_REFERENCE -> 'straight' (LEAD's lane-follow encoding; Run 3B's command fix)
#   RUN3C_JPEG_Q=0               no JPEG re-encode (LEAD views were resized from the decoded strip, not re-encoded)
#   RUN3C_EGO_X_OFFSET=1.3886    paddock's Bench2Drive ego origin is the CARLA actor origin; Run 3C's is the rear axle
#                                (LEAD rig: cameras 1.3886 m ahead of the actor origin's rear axle) -> cameras moved into the
#                                rear-axle frame, the plan returned as the actor origin's path
set -u
C={runs}/gate-oct27
G={runs}/gate-run3c
cd {runs}/worktrees/gate-oct27
export PADDOCK_CONFIG=$C/paddock.toml PYTHONPATH={runs}/worktrees/gate-oct27/src PADDOCK_INFER_TIMEOUT_S=600
echo "=== run3c b2d start $(date '+%F %T')"
nice -n 10 {data.paddock}/.venv/bin/python -u -m tools.gate smoke \
  --model run3c --env RUN3C_SCORE_DOMAIN=lead --env RUN3C_FOLLOW=straight --env RUN3C_JPEG_Q=0 --env RUN3C_EGO_X_OFFSET=1.3886 \
  --baseline $C/baselines_queue_drivejepa.toml --tier all --bench bench2drive_quick --bench bench2drive --keep-going --execute \
  --cores 24-27 --base-port 10700 --renderer-port 8960 --label run3c-b2d \
  --json $G/verdict_run3c_b2d.json > $G/logs/gate_run3c_b2d.log 2>&1
echo "=== run3c b2d exit $? $(date '+%F %T')"

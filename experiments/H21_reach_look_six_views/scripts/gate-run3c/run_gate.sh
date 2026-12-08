#!/bin/bash
# Run 3C regression gate (02 Dec 2026; Navvrat: "can you do the regression gate on this model"): tools.gate smoke --tier all
# --keep-going for run3c_v33_main_mb32_opt_from20148 step 23,506 (sha256 5b44d9b0...) against the queue's released Drive-JEPA
# baselines (gate-oct27/baselines_queue_drivejepa.toml), from worktree gate-oct27 (+ ops adapters run3c / run3c_nav,
# uncommitted), site config gate-oct27/paddock.toml -- the setup Run 3A's and Run 3B's gates ran under.
# This script: kitscenes, nuscenes, neuroncap_quick, neuroncap (model run3c, six cameras) and navsim (model run3c_nav: the
# gate's NAVSIM copy has only b0 f0 l0 r0, L1/R1 masked). Bench2Drive: b2d_run3c.sh. AlpaSim: alp_run3c.sh (under sg docker).
# Pick: v3.3 default formula; comfort = NAVSIM history comfort (RUN3C_SCORE_DOMAIN=navsim), JPEG q95, follow -> unknown.
set -u
C={runs}/gate-oct27
G={runs}/gate-run3c
cd {runs}/worktrees/gate-oct27
export PADDOCK_CONFIG=$C/paddock.toml PYTHONPATH={runs}/worktrees/gate-oct27/src PADDOCK_INFER_TIMEOUT_S=600
PY={data.paddock}/.venv/bin/python
echo "=== run3c start $(date '+%F %T')"
$PY -u -m tools.gate smoke --model run3c --baseline $C/baselines_queue_drivejepa.toml --tier all \
  --bench kitscenes --bench nuscenes --bench neuroncap_quick --bench neuroncap --keep-going --execute \
  --cores 20-23 --cores 24-27 --cores 28-31 --base-port 10600 --renderer-port 8950 --label run3c \
  --json $G/verdict_run3c.json > $G/logs/gate_run3c.log 2>&1
echo "=== run3c exit $? $(date '+%F %T')"
echo "=== run3c_nav start $(date '+%F %T')"
$PY -u -m tools.gate smoke --model run3c_nav --baseline $C/baselines_queue_drivejepa.toml --tier all \
  --bench navsim --keep-going --execute \
  --cores 20-23 --base-port 10650 --renderer-port 8950 --label run3c_nav \
  --json $G/verdict_run3c_nav.json > $G/logs/gate_run3c_nav.log 2>&1
echo "=== run3c_nav exit $? $(date '+%F %T')"
echo GATE_DONE

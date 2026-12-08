#!/bin/bash
# Run 3C AlpaSim gate (02 Dec 2026): alpasim_quick (clip 04749bb9) then alpasim (10 scenes), model run3c from worktree
# gate-oct27-alp (+ ops adapters run3c / run3c_nav and harness.py's DRIVER_PROFILES["run3c"]: autoe2e's six-camera pinhole
# render, all six renamed, replan every 0.5 s, 600 s plan allowance), site config gate-oct27/paddock.toml, against the queue's
# drivejepa AlpaSim baseline. Comfort = NAVSIM history comfort (real-world domain), JPEG q95. Run under `sg docker`:
#   sg docker -c "bash {runs}/gate-run3c/alp_run3c.sh"
set -u
C={runs}/gate-oct27
G={runs}/gate-run3c
cd {runs}/worktrees/gate-oct27-alp
export PADDOCK_CONFIG=$C/paddock.toml PYTHONPATH={runs}/worktrees/gate-oct27-alp/src PADDOCK_INFER_TIMEOUT_S=600
echo "=== run3c alpasim start $(date '+%F %T')"
nice -n 10 {data.paddock}/.venv/bin/python -u -m tools.gate smoke \
  --model run3c --baseline $C/baselines_queue_drivejepa.toml --tier all --bench alpasim_quick --bench alpasim --keep-going --execute \
  --cores 28-31 --base-port 10800 --renderer-port 8970 --label run3c-alpasim \
  --json $G/verdict_run3c_alpasim.json > $G/logs/gate_run3c_alpasim.log 2>&1
echo "=== run3c alpasim exit $? $(date '+%F %T')"

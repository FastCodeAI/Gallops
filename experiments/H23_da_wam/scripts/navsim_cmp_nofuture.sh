#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS and DAWAM_NAS_WORK (NAS folders),
# PADDOCK_DAWAM (paddock checkout), PADDOCK_RUNS, PADDOCK_SITE, PADDOCK_REPOS, DRIVEJEPA_CACHE, H22_STEP2_RESULTS, MODEL_ENV, LOCAL_RUNS.
# H23.r4: the gate queue was stopped after nuscenes (B2D and AlpaSim quick skipped: their 30-unit runs are done);
# wait for the NAVSIM run it had launched, then pair it with the gate's baseline.
D=${DAWAM_DIR}; W=${PADDOCK_DAWAM}; S=${PADDOCK_RUNS}/gate/smoke/dawam-nofuture-gate
while kill -0 2966603 2>/dev/null; do sleep 60; done
RUN=$(grep -oE "results/navsim/dawam/[0-9]{8}T[0-9]{6}-[0-9a-f]+" $S/navsim.log | tail -1 | xargs -r basename)
echo "$(date) navsim ended, run ${RUN:-NONE}"; [ -n "$RUN" ] || exit 1
cd $W; PYTHONPATH=src PADDOCK_CONFIG=$S/paddock.toml ../Paddock/.venv/bin/python -m tools.gate compare --results results --bench navsim \
  --baseline drivejepa:20261222T073332-f1e39f --baseline-results ${PADDOCK_SITE}/queue/checkouts/1427e73ec3aaee67dc8f45156aa412a10515e9c7/results \
  --candidate dawam:$RUN --json $D/bench/nofuture_navsim_compare.json

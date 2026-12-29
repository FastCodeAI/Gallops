#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS and DAWAM_NAS_WORK (NAS folders),
# PADDOCK_DAWAM (paddock checkout), PADDOCK_RUNS, PADDOCK_SITE, PADDOCK_REPOS, DRIVEJEPA_CACHE, H22_STEP2_RESULTS, MODEL_ENV, LOCAL_RUNS.
# H23.r4: wait for the local checkpoint copy, a strict CPU load of the future-off network, then the main sets.
D=${DAWAM_DIR}; W=${PADDOCK_DAWAM}
NAS=${DAWAM_NAS}/exp/ke/h23_nofuture/12.24_13.51/checkpoints/last.ckpt
while kill -0 666384 2>/dev/null; do sleep 60; done
S=$(stat -c %s $D/ckpt_local/h23_nofuture_last.ckpt); N=$(stat -c %s $NAS)
echo "$(date) copy done: $S vs $N"; [ "$S" = "$N" ] || { echo "SIZE MISMATCH: stopping"; exit 1; }
# Smoke: kitscenes needs its NAS tier, where a stat hung twice on 2026-12-26, so the smoke is a strict CPU load.
bash $D/load_test_nofuture.sh > $D/bench/nofuture_smoke.log 2>&1
grep -q "LOAD OK" $D/bench/nofuture_smoke.log || { echo "SMOKE FAILED: stopping"; exit 1; }
echo "$(date) smoke ok: starting main sets"
bash $D/bench_nofuture_main.sh 2>&1 | tee $D/bench/nofuture_main.log

#!/usr/bin/env bash
# As run on 2026-12-29, with machine roots written as variables (see bench_nojoint.sh), after every r3 and r4 run had finished.
# Re-pairs r3's and r4's open-loop runs with the gate manifest's Drive-JEPA baselines (the gate's own pairing of r3 was
# cut short, and r4's gate queue was stopped after nuScenes), and pairs r4's neuroNCAP 20 with H22's run.
# tools.gate compare reads each run's per-sample records from [roots] runs, and these sat in three runs folders, so
# CMP_RUNS is a folder of links to them (baseline and candidate under <bench>/<model>/<run id>) and CMP_CONFIG is the
# site config with runs = CMP_RUNS. r4's neuroNCAP results file was written by --resume from a clone of PADDOCK_DAWAM at
# the same commit (746b5c9), because the checkout's disk was full; its records are in LOCAL_RUNS.
W=${PADDOCK_DAWAM}; O=${DAWAM_NAS}/bench; Q=${PADDOCK_SITE}/queue/checkouts; PY=$W/../Paddock/.venv/bin/python
cd $W
c() { PYTHONPATH=src PADDOCK_CONFIG=${CMP_CONFIG} $PY -m tools.gate compare --results results "$@"; }
for arm in "nojoint 20261224T055243-9619aa 20261224T053749-3dc4c6 20261224T054408-79ddd8" \
           "nofuture 20261228T032749-61232b 20261227T204610-a88e9c 20261227T214735-7d185b"; do
  set -- $arm
  c --bench navsim --baseline drivejepa:20261222T073332-f1e39f --baseline-results $Q/1427e73ec3aaee67dc8f45156aa412a10515e9c7/results \
    --candidate dawam:$2 --json $O/$1_navsim_compare.json
  c --bench kitscenes --baseline drivejepa:20261201T004858-d4e371 --baseline-results $Q/9ace6b507a2bb4ccb72e3808de86e3400b90400f/results \
    --candidate dawam:$3 --json $O/$1_kitscenes_compare.json
  c --bench nuscenes --baseline drivejepa:20261130T211213-46948f --baseline-results $Q/9ace6b507a2bb4ccb72e3808de86e3400b90400f/results \
    --candidate dawam:$4 --json $O/$1_nuscenes_compare.json
done
c --bench neuroncap --baseline drivejepa:20261207T064622-a9117d --baseline-results ${H22_STEP2_RESULTS} \
  --candidate dawam:20261228T183152-f1a3b3 --allow-config runs --json $O/nofuture_ncap20_compare.json
# r4 paired with r2 directly on the three closed-loop sets (pr-review of #47, finding 1). r2's NAVSIM is not paired with
# r3's or r4's: r2's run predates paddock #258 (the NAVSIM human-filter fix), which theirs include, and the run config
# does not show the difference, so tools.gate compare would pair them without warning.
c --bench alpasim --baseline dawam:20261213T072701-6703a2 --candidate dawam:20261227T171514-9019ea --allow-config driver_profile \
  --json $O/r4_vs_r2_alpasim30_compare.json
c --bench bench2drive --baseline dawam:20261213T091044-531b0b --candidate dawam:20261227T095714-82e946 --json $O/r4_vs_r2_b2d30_compare.json
c --bench neuroncap --baseline dawam:20261213T083228-565f90 --candidate dawam:20261228T183152-f1a3b3 --allow-config runs \
  --json $O/r4_vs_r2_ncap20_compare.json

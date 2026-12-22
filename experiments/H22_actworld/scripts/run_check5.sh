#!/usr/bin/env bash
# H21 check 5 / H21.r1: full navtest. (1) paddock, actworld released settings; (2) upstream
# run_navtest.sh via the in-memory wrapper, 2 workers; (3) upstream's plans re-scored by
# paddock's scorer (Drive-JEPA devkit, paddock_replay). Sequential; gate before each GPU step.
set -uo pipefail
B={data.data8t}/actworld; W={paddock_checkout}; P=$W/.venv/bin/paddock
gate() { local l a; l=$(awk '{print $2}' /proc/loadavg); a=$(free -g | awk '/Mem:/{print $7}')
  echo "gate: load5=$l avail_gb=$a $(date -Is)"
  until awk -v l="$(awk '{print $2}' /proc/loadavg)" 'BEGIN{exit !(l<32)}' && [ "$(free -g | awk '/Mem:/{print $7}')" -gt 40 ]; do sleep 60; done; }
cd "$W"; export PADDOCK_BASE_PORT=9840
echo "start $(date -Is) commit=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
rm -f $B/check5/picks_rerank_on_full.jsonl

gate; echo "== paddock actworld full navtest $(date -Is)"
PADDOCK_CONFIG=$B/paddock.check5.toml "$P" run --model actworld --bench navsim > $B/check5/paddock_actworld_full.log 2>&1
echo "paddock rc=$? $(date -Is)"

gate; echo "== upstream run_navtest.sh $(date -Is)"
bash $B/run_upstream_navtest.sh > $B/check5/upstream.out 2>&1
echo "upstream rc=$? $(date -Is)"

echo "== paddock scorer on upstream plans $(date -Is)"
DK={repos}/Drive-JEPA/navsim_v2
OUT=$B/check5/replay_upstream_plans; mkdir -p $OUT
(
  cd $DK
  export NAVSIM_DEVKIT_ROOT=$DK NAVSIM_EXP_ROOT={data.navsim_full}/exp
  export OPENSCENE_DATA_ROOT={data.navsim_full}/dataset
  export NUPLAN_MAPS_ROOT=$OPENSCENE_DATA_ROOT/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
  export PYTHONPATH=$DK:$W/src PYTHONNOUSERSITE=1
  {drivejepa_env}/bin/python -u navsim/planning/script/run_pdm_score_sequential.py \
    "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$W/src/paddock/adapters/benchmarks/navsim/conf]" \
    train_test_split=navtest agent=paddock_replay agent.plans_dir=$B/upstream_navtest/plans \
    worker=single_machine_thread_pool worker.max_workers=4 worker.use_process_pool=true \
    metric_cache_path={data.navsim_full}/exp/Drive-JEPA-cache/metric_cache_v2 \
    experiment_name=h21_replay_upstream output_dir=$OUT
) > $OUT/scorer.log 2>&1
echo "replay rc=$? $(date -Is)"
echo "== done $(date -Is)"

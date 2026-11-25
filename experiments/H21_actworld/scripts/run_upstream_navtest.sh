#!/usr/bin/env bash
# H21.r1, upstream half: ActWorld's own navsim_v2/run_navtest.sh, full navtest, on shakaal.
# Unchanged script and code except: the in-memory wrapper (upstream_wrapper/sitecustomize.py:
# supplies the two checkpoint fields the published file lacks, and dumps each plan);
# the checkout carries paddock's patch 0001 (pure-PyTorch
# deformable attention; mmcv's compiled kernel cannot run on sm_120), and the worker is
# passed through run_navtest.sh's own "$@" (upstream's default Ray worker starts one model
# per CPU thread on the GPU). One shot; refuses to start outside the memory gate.
set -uo pipefail
REPO={repos}/ActWorld-JEPA
OUT={data.data8t}/actworld/upstream_navtest
mkdir -p "$OUT"

load5=$(awk '{print $2}' /proc/loadavg); avail=$(free -g | awk '/Mem:/{print $7}')
echo "preflight: load5=$load5 avail_gb=$avail $(date -Is) sha=$(git -C $REPO rev-parse HEAD)"
git -C "$REPO" diff --stat
awk -v l="$load5" 'BEGIN{exit !(l<32)}' && [ "$avail" -gt 40 ] || { echo "GATE CLOSED"; exit 3; }

export PATH={drivejepa_env}/bin:$PATH
export PYTHONNOUSERSITE=1
export ACTWORLD_WEIGHTS={data.data8t}/actworld/weights
export OPENSCENE_DATA_ROOT={data.navsim_full}/dataset
export NAVSIM_EXP_ROOT={data.data8t}/actworld/navsim-exp
export NUPLAN_MAPS_ROOT=$OPENSCENE_DATA_ROOT/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export METRIC_CACHE_PATH={data.navsim_full}/exp/Drive-JEPA-cache/metric_cache_v2
export NAVSIM_DEVKIT_ROOT=$REPO/navsim_v2
export DRIVE_JEPA_MSDA=auto
export OMP_NUM_THREADS=2
export H21_ACTWORLD_WRAP=1
export H21_ACTWORLD_CHECKPOINT=$ACTWORLD_WEIGHTS/actworld_navsim_v2.ckpt
export H21_PLAN_DUMP=$OUT/plans/trajectories.jsonl
mkdir -p "$OUT/plans"; rm -f "$H21_PLAN_DUMP"
export PYTHONPATH={data.data8t}/actworld/upstream_wrapper
sha256sum "$H21_ACTWORLD_CHECKPOINT"
python -c "import torch,sklearn;print('torch',torch.__version__,'sklearn',sklearn.__version__)"

cd "$REPO/navsim_v2"
echo "== run_navtest.sh $(date -Is)"
bash run_navtest.sh worker=single_machine_thread_pool worker.max_workers=2 worker.use_process_pool=true \
  > "$OUT/run_navtest.log" 2>&1
echo "run_navtest rc=$? $(date -Is)"

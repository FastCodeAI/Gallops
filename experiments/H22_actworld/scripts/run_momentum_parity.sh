#!/usr/bin/env bash
# H21 item 4: momentum-ON parity, actworld reranker off vs drivejepa. Streamed navtest on 3 logs,
# then 1 neuroNCAP episode (frontal, scene 0103). Sequential; gate before each GPU step.
set -uo pipefail
B={data.data8t}/actworld; W={paddock_checkout}; P=$W/.venv/bin/paddock
gate() { until awk -v l="$(awk '{print $2}' /proc/loadavg)" 'BEGIN{exit !(l<32)}' && [ "$(free -g | awk '/Mem:/{print $7}')" -gt 40 ]; do sleep 60; done
  echo "gate open: load5=$(awk '{print $2}' /proc/loadavg) avail_gb=$(free -g | awk '/Mem:/{print $7}') $(date -Is)"; }
cd "$W"; export PADDOCK_BASE_PORT=9860 PADDOCK_CONFIG=$B/paddock.momentum_parity.toml
echo "start $(date -Is) commit=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
rm -f $B/momentum_parity/picks_actworld_off.jsonl
LOGS="[2021.05.25.14.16.10_veh-35_00083_00485,2021.05.25.14.16.10_veh-35_01100_01664,2021.05.25.14.16.10_veh-35_01690_02183]"
for m in drivejepa actworld; do
  gate; echo "== streamed navtest $m $(date -Is)"
  PADDOCK_NAVSIM_STREAMED=1 PADDOCK_NAVSIM_OVERRIDES="train_test_split.scene_filter.log_names=$LOGS" \
    "$P" run --model $m --bench navsim --limit 1000 > $B/momentum_parity/streamed_$m.log 2>&1
  echo "streamed $m rc=$?"
done
for m in drivejepa actworld; do
  gate; echo "== neuroncap $m $(date -Is)"
  "$P" run --model $m --bench neuroncap --scene 0103 --scenarios frontal --runs 1 > $B/momentum_parity/neuroncap_$m.log 2>&1
  echo "neuroncap $m rc=$?"
done
echo "== done $(date -Is)"

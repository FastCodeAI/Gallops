#!/usr/bin/env bash
# H21 check 4: verify, then actworld rerank off and on (momentum off), 50 navtest tokens.
set -uo pipefail
B={data.data8t}/actworld; W={paddock_checkout}; P=$W/.venv/bin/paddock
cd "$W"; export PADDOCK_BASE_PORT=9840
load5=$(awk '{print $2}' /proc/loadavg); avail=$(free -g | awk '/Mem:/{print $7}')
echo "preflight: load5=$load5 avail_gb=$avail $(date -Is) commit=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
awk -v l="$load5" 'BEGIN{exit !(l<32)}' && [ "$avail" -gt 40 ] || { echo "GATE CLOSED"; exit 3; }
rm -f $B/step0/picks_rerank_off.jsonl $B/step0/picks_rerank_on.jsonl
echo "== verify $(date -Is)"; "$P" verify --model actworld > $B/step0/verify2.log 2>&1; echo "verify rc=$?"
for arm in off on; do
  echo "== actworld rerank $arm $(date -Is)"
  PADDOCK_CONFIG=$B/paddock.check4_$arm.toml "$P" run --model actworld --bench navsim --limit 50 > $B/step0/check4_actworld_$arm.log 2>&1
  echo "actworld $arm rc=$?"
done
echo "== done $(date -Is)"

#!/bin/bash
# H21 step 3 driver (written 2026-12-07): neuroNCAP, the add-on (actworld, A+m) against the base
# (drivejepa, D+m), both at their model.yaml defaults (momentum on), unattended. The rule it applies
# was committed to H21's experiment.toml before any run (gallops-actworld 33400ab):
#     mean(A+m - D+m) on ncap_score >= +0.15 AND t >= 1.5 (pair clusters as compare, and scene clusters)
#
#   r6  H21.r6 = D+m, neuroNCAP full official set: --scene <its 14 scenes> --runs 10 (20 pairs x 10 = 200)
#   r7  H21.r7 = A+m, the same, actworld's pick log on
#   then analyze3.py (tools.gate compare, scene-clustered t, collision rates, per scenario type, sorted
#   per-scene and per-pair differences, pick-change rate, the rule), then record3.py (H21.r6, H21.r7 and
#   the verdict into experiment.toml, render, make check, commit; never pushes), then this driver's
#   crontab lines are removed.
#
# The setup is step 2's (run_step2.sh): every run as paddock from its own clone of 9ace6b50
# (step2/paddock, not the queue's checkout), under step3/paddock_neuroncap.toml (step 2's neuroNCAP
# config with the runs root and pick log moved to step3/); cores 24-27, ports 10300+, renderer 8812;
# one run at a time, waiting while a queue job runs and for the gate's GPU need; up to 2 retries
# with `paddock run --resume`; state.json makes it resumable; one instance (flock); restarted by
# siddesh's crontab (@reboot and every 15 min, {bin}/h21_step3_boot.sh). An arm that does not finish
# makes the result INCOMPLETE (still recorded). The queue's config, jobs and checkout are only read.
set -uo pipefail
umask 002
S={data.data8t}/actworld/step3
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
exec 9>"$S/run_step3.lock"
flock -n 9 || { echo "another run_step3.sh holds $S/run_step3.lock"; exit 1; }
[ $DRY = 1 ] || exec >>"$S/driver.log" 2>&1

CLONE={data.data8t}/actworld/step2/paddock; RUNS=$S/runs; ST=$S/status; RES=$S/results.md; STATE=$S/state.json
CONF=$S/paddock_neuroncap.toml
PY={paddock_site}/venv/bin/python
COMMIT=9ace6b507a2bb4ccb72e3808de86e3400b90400f
GREPO={gallops_checkout}; GPY=$GREPO/.venv/bin/python; GBRANCH=H21-actworld
CORES=24-27; BASE_PORT=10300
QJOBS={paddock_site}/queue/jobs
MOUNTS="{data8t} {hdd} {nas_p3} {nas_p4}"
POLL=300; MAX_ATTEMPTS=3; EXPECTED=200
NCAP_SCENES=0099,0101,0103,0106,0108,0110,0278,0331,0346,0783,0796,0921,0923,0966

say() { echo "$(date -u +%FT%TZ) $*"; }
status() { echo "$(date -u +%FT%TZ) $*" >> "$ST"; say "STATUS $*"; }
result() { printf '%s\n' "$@" >> "$RES"; }
asp() { sudo -n -u paddock "$@"; }   # as paddock

sget() { python3 - "$STATE" "$1" "$2" <<'PY'
import json, os, sys
p, step, key = sys.argv[1:]
d = json.load(open(p)) if os.path.isfile(p) else {}
v = d.get(step, {}).get(key)
print("" if v is None else v)
PY
}
sset() { python3 - "$STATE" "$1" "$2" "$3" <<'PY'
import json, os, sys
p, step, key, val = sys.argv[1:]
d = json.load(open(p)) if os.path.isfile(p) else {}
d.setdefault(step, {})[key] = int(val) if val.isdigit() else val
tmp = p + ".tmp"; json.dump(d, open(tmp, "w"), indent=1); os.replace(tmp, p)
PY
}

queue_busy() {
  local d
  for d in "$QJOBS"/*/; do
    [ -f "$d/started.json" ] && [ ! -f "$d/result.json" ] && [ ! -f "$d/cancel" ] && { basename "$d"; return 0; }
  done
  return 1
}
gpu_free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1/1024}'; }
need_gb() {  # $1 model: the gate's own figure (model vram_gb + neuroNCAP's simulator share + margin)
  (cd $CLONE && asp env PYTHONPATH=$CLONE:$CLONE/src PADDOCK_CONFIG=$CONF $PY -c "
from tools.gate import smoke_need_gb
from paddock.registry import load_models
print(smoke_need_gb('neuroncap', load_models()['$1'].vram_gb))") 2>/dev/null || echo 40
}
wait_turn() {  # $1 model $2 step
  local j last="" need free
  while j=$(queue_busy); do
    [ "$j" != "$last" ] && status "$2: waiting for queue job $j to finish (checked every ${POLL}s)"; last=$j; sleep $POLL
  done
  need=$(need_gb $1); last=""
  while :; do
    free=$(gpu_free_gb)
    awk -v f="$free" -v n="$need" 'BEGIN{exit !(f>=n)}' && break
    [ -z "$last" ] && status "$2: waiting for $need GB of free GPU memory ($free GB free now; checked every ${POLL}s)"; last=1
    sleep $POLL
    j=$(queue_busy) && { status "$2: queue job $j started while waiting; waiting for it"; wait_turn "$@"; return; }
  done
}
new_run_id() { comm -13 "$2" <(ls -1 "$RUNS/neuroncap/$1" 2>/dev/null | sort) | tail -1; }
finished_ok() {  # $1 model $2 run_id: run.json written and all 200 (scenario, scene, run) samples present
  [ -n "$2" ] && [ -f "$CLONE/results/neuroncap/$1/$2/run.json" ] || return 1
  local n
  n=$(python3 - "$RUNS/neuroncap/$1/$2/samples.jsonl" <<'PY'
import json, sys
units = set()
try:
    for line in open(sys.argv[1]):
        if line.strip():
            n = json.loads(line)["native_id"]
            units.add((n.get("scenario"), n.get("scene"), n.get("run")))
except FileNotFoundError:
    pass
print(len(units))
PY
)
  [ "$n" -ge $EXPECTED ]
}

# run_one STEP LABEL MODEL
run_one() {
  local step=$1 label=$2 model=$3
  local rid attempts state before log rc
  state=$(sget $step state); rid=$(sget $step run_id); attempts=$(sget $step attempts); attempts=${attempts:-0}
  if [ "$state" = done ]; then say "$step: done earlier ($model:$rid), skipped"; return 0; fi
  if [ "$state" = failed ]; then say "$step: failed earlier, skipped"; return 1; fi
  if [ -n "$rid" ] && finished_ok $model $rid; then
    sset $step state done; sset $step ended "$(date -u +%FT%TZ)"
    status "$step ($label): found finished on restart: $model:$rid"; return 0
  fi
  while [ "$attempts" -lt $MAX_ATTEMPTS ]; do
    attempts=$((attempts + 1)); sset $step attempts $attempts
    wait_turn $model "$step"
    [ -z "$(sget $step started)" ] && sset $step started "$(date -u +%FT%TZ)"
    before=$(mktemp); ls -1 "$RUNS/neuroncap/$model" 2>/dev/null | sort > "$before"
    log=$S/logs/${step}_attempt${attempts}.log
    local resume=(); [ -n "$rid" ] && resume=(--resume "$rid")
    status "$step ($label): attempt $attempts of $MAX_ATTEMPTS started: neuroncap $model${rid:+ (resuming $rid)}; log $log"
    # sudo resets the environment, so everything the run needs goes through `env` after it.
    asp env PYTHONUNBUFFERED=1 PYTHONPATH=$CLONE/src PADDOCK_BASE_PORT=$BASE_PORT PADDOCK_CONFIG=$CONF \
        PADDOCK_NCAP_MANAGE_RENDERER=true \
        bash -c 'cd "$1" && shift && exec taskset -c '"$CORES"' nice "$@"' _ "$CLONE" \
        $PY -m paddock.cli run --bench neuroncap --model $model --scene $NCAP_SCENES --runs 10 "${resume[@]}" > "$log" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
      [ -z "$rid" ] && { rid=$(new_run_id $model "$before"); [ -n "$rid" ] && sset $step run_id "$rid"; }
      sleep 30
    done
    wait $pid; rc=$?
    [ -z "$rid" ] && { rid=$(new_run_id $model "$before"); [ -n "$rid" ] && sset $step run_id "$rid"; }
    rm -f "$before"
    if [ $rc -eq 0 ] && finished_ok $model "$rid"; then
      sset $step state done; sset $step ended "$(date -u +%FT%TZ)"
      status "$step ($label): DONE $model:$rid (attempt $attempts)"
      result "- $step ($label): neuroncap $model:$rid finished on attempt $attempts"
      return 0
    fi
    status "$step ($label): attempt $attempts FAILED (exit $rc, run ${rid:-none}); tail: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"
    sleep 60
  done
  sset $step state failed; sset $step ended "$(date -u +%FT%TZ)"
  status "$step ($label): FAILED after $MAX_ATTEMPTS attempts; recorded and skipped"
  result "- $step ($label): neuroncap $model FAILED after $MAX_ATTEMPTS attempts (last run ${rid:-none}); see $S/logs/${step}_attempt*.log"
  return 1
}

remove_cron() { crontab -l 2>/dev/null | grep -v -e h21_step3_boot -e 'H21 step 3 driver' | crontab -; }

preflight() {
  local ok=0 m f
  for m in $MOUNTS; do mountpoint -q $m || { echo "FAIL not mounted: $m"; ok=1; }; done
  for f in $CLONE/src/paddock/cli.py $CONF $S/analyze3.py $PY; do
    asp test -r $f || { echo "FAIL paddock cannot read $f"; ok=1; }
  done
  for f in $RUNS $S/picks $S/logs $CLONE/results; do asp test -w $f || { echo "FAIL paddock cannot write $f"; ok=1; }; done
  [ "$(asp git -C $CLONE rev-parse HEAD)" = $COMMIT ] || { echo "FAIL clone not at $COMMIT"; ok=1; }
  sudo -n -u paddock true || { echo "FAIL sudo -u paddock"; ok=1; }
  grep -q "^runs = \"$RUNS\"" $CONF || { echo "FAIL $CONF runs root is not $RUNS"; ok=1; }
  grep -q "ACTWORLD_PICK_LOG = \"$S/picks/actworld_neuroncap.jsonl\"" $CONF || { echo "FAIL pick log not under $S/picks"; ok=1; }
  local n; n=$(cd $CLONE && asp env PYTHONPATH=$CLONE/src $PY -c "
from paddock.adapters.benchmarks.neuroncap.harness import OFFICIAL_SET
pairs = [(k, s) for k, v in OFFICIAL_SET.items() for s in v]
scenes = sorted({s for _, s in pairs})
print(len(pairs), ','.join(scenes))" 2>&1)
  [ "$n" = "20 $NCAP_SCENES" ] && echo "ok official set: 20 pairs over the 14 scenes passed to --scene" || { echo "FAIL official set: $n"; ok=1; }
  [ "$(git -C $GREPO rev-parse --abbrev-ref HEAD)" = $GBRANCH ] || { echo "FAIL gallops-actworld not on $GBRANCH"; ok=1; }
  [ -n "$(git -C $GREPO log --format=%s --grep="^H21 step 3: write the neuroNCAP rule")" ] || { echo "FAIL rule commit not in gallops-actworld"; ok=1; }
  [ -x $GPY ] && command -v make >/dev/null || { echo "FAIL gallops python or make missing"; ok=1; }
  [ -w $GREPO/experiments/H21_actworld/experiment.toml ] || { echo "FAIL cannot write experiment.toml"; ok=1; }
  return $ok
}

# ---------------------------------------------------------------------------------------------
for i in $(seq 1 60); do
  missing=""; for m in $MOUNTS; do mountpoint -q $m || missing="$missing $m"; done
  [ -z "$missing" ] && break; say "waiting for mounts:$missing"; sleep 30
done
if ! preflight; then [ $DRY = 1 ] && { echo "dry run: preflight FAILED"; exit 1; }; status "STOPPED: preflight failed (see driver.log)"; exit 1; fi
if [ $DRY = 1 ]; then
  echo "dry run: preflight passed"
  for m in drivejepa actworld; do echo "  need for neuroncap $m: $(need_gb $m) GB; free now $(gpu_free_gb) GB"; done
  echo "  queue job running: $(queue_busy || echo none)"
  echo "  state: $(cat $STATE 2>/dev/null || echo none)"
  rc=0
  for m in drivejepa actworld; do
    out=$(cd $CLONE && asp env PYTHONPATH=$CLONE/src PADDOCK_BASE_PORT=$BASE_PORT PADDOCK_CONFIG=$CONF PADDOCK_NCAP_MANAGE_RENDERER=true \
          $PY -m paddock.cli run --bench neuroncap --model $m --scene $NCAP_SCENES --runs 10 --dry-run 2>&1); r=$?
    echo "  paddock run --dry-run neuroncap $m: exit $r"; echo "$out" | tail -8 | sed 's/^/      /'
    [ $r -eq 0 ] || rc=1
  done
  exit $rc
fi

[ -f "$RES" ] || result "# H21 step 3: neuroNCAP, add-on (actworld, A+m) against base (drivejepa, D+m), momentum on" "" \
  "Driver run_step3.sh; paddock 9ace6b50 (clone step2/paddock); rule from gallops-actworld 33400ab." ""
status "ARMED: run_step3.sh (pid $$); state: $(tr -d '\n ' < $STATE 2>/dev/null || echo none)"

if [ "$(sget result state)" = "" ]; then
  ok=0
  run_one r6 H21.r6 drivejepa || ok=1
  run_one r7 H21.r7 actworld || ok=1
  result "" "## neuroNCAP, full official set (20 pairs x 10 runs)" ""
  out=$(cd $CLONE && asp env PYTHONPATH=$CLONE:$CLONE/src PADDOCK_CONFIG=$CONF \
        $PY $S/analyze3.py "$(sget r6 run_id)" "$(sget r7 run_id)" $S/picks/actworld_neuroncap.jsonl $S/logs $EXPECTED 2>&1)
  result "$out" ""
  rule=$(echo "$out" | awk '/^RULE: /{print $2}' | tail -1)
  [ $ok = 1 ] && rule=INCOMPLETE
  [ -z "$rule" ] && rule=INCOMPLETE
  sset result state "$rule"; status "RESULT: rule $rule (details in results.md)"
fi

if [ "$(sget record state)" != done ]; then
  out=$(python3 $S/record3.py --repo $GREPO --python $GPY --step3 $S 2>&1); rc=$?
  result "## Recorded in experiment.toml" "" '```' "$out" '```' ""
  if [ $rc = 0 ]; then
    sset record state done; status "RECORDED: $(echo "$out" | tail -1) (gallops-actworld, not pushed)"
  else
    sset record state failed; status "RECORD FAILED: experiment.toml left as it was; the attempted entries are in logs/record3_failed_experiment.toml"
  fi
fi
remove_cron && status "crontab lines for the step-3 driver removed"
status "DONE"

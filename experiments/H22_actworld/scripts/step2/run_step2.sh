#!/bin/bash
# H21 step 2 driver (written 2026-12-06): closed loop, the add-on (actworld, A+m) against the base
# (drivejepa, D+m), both at their model.yaml defaults (momentum on), unattended. The rule it applies
# was committed to H21's experiment.toml before any run (gallops-actworld 03b9a1f).
#
#   Stage A  AlpaSim, 30 scenes (public_2601_30scenes): H21.r4 = D+m, then H21.r5 = A+m;
#            analyze.py: tools.gate compare, sorted per-scene differences, the 20 non-gate scenes,
#            actworld's pick-change rate, and the rule.
#   Stage B  only if the rule PASSes: neuroNCAP, the full official set (20 pairs x 10 runs = 200, --scene
#            listing its 14 scenes):
#            H21.r6 = D+m, then H21.r7 = A+m; compared the same way (no rule).
#
# How it runs, and why:
# - Every run as the paddock account, from paddock's own clone of 9ace6b50 in step2/paddock (not
#   the queue's checkout: a run landing there could be taken by a queue smoke for its own), under
#   step2/paddock_<stage>.toml, made from the queue's live config by tools.gate.smoke_config with
#   the runs root moved to step2/runs, AlpaSim's scene set and actworld's pick log set. The queue's
#   config, jobs and checkout are only read.
# - One run at a time, on cores 24-27 and ports 10300+ / renderer 8812 (outside the queue's lanes
#   12-23 / 9800-10099 / 8811). Before each attempt: wait while a queue job is running (checked
#   every 5 min), then for the free GPU memory the gate itself asks for (smoke_need_gb).
# - AlpaSim's bridge has a 60 s start limit in paddock's code that a cold start off the HDD misses
#   under load (QUEUE_MOVE.md, 4 Dec): its import is pre-loaded before each attempt and kept warm
#   every 3 min while the run goes.
# - A failed run is retried up to 2 times with `paddock run --resume <id>` (completed episodes are
#   kept), then recorded as failed and skipped. A stage with a failed arm is INCOMPLETE; stage B
#   never starts after an incomplete stage A.
# - Resumable: state.json records each run's id as soon as it appears and whether it finished; on
#   start, finished runs are skipped and a run left half-way is resumed. One instance at a time
#   (flock). Restarted after a reboot by siddesh's crontab (@reboot step2_boot.sh).
# - Status lines to step2/status; every result to step2/results.md; detail to step2/driver.log.
set -uo pipefail
umask 002
S={data.data8t}/actworld/step2
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
exec 9>"$S/run_step2.lock"
flock -n 9 || { echo "another run_step2.sh holds $S/run_step2.lock"; exit 1; }
[ $DRY = 1 ] || exec >>"$S/driver.log" 2>&1

CLONE=$S/paddock; RUNS=$S/runs; ST=$S/status; RES=$S/results.md; STATE=$S/state.json
PY={paddock_site}/venv/bin/python
COMMIT=9ace6b507a2bb4ccb72e3808de86e3400b90400f
ALPY={alpasim_venv}/bin/python
CORES=24-27; BASE_PORT=10300
QJOBS={paddock_site}/queue/jobs
MOUNTS="{data8t} {hdd} {nas_p3} {nas_p4}"
POLL=300; MAX_ATTEMPTS=3
# neuroNCAP's official set: 20 scenario-scene pairs over these 14 scenes (OFFICIAL_SET in its harness).
# With no --scene, `paddock run` drives only scene 0103's three pairs, so the list is given.
NCAP_SCENES=0099,0101,0103,0106,0108,0110,0278,0331,0346,0783,0796,0921,0923,0966

say() { echo "$(date -u +%FT%TZ) $*"; }
status() { echo "$(date -u +%FT%TZ) $*" >> "$ST"; say "STATUS $*"; }
result() { printf '%s\n' "$@" >> "$RES"; }
asp() { sudo -n -u paddock "$@"; }   # as paddock

# state.json helpers: one entry per step (r4..r7): run_id, attempts, state (running/done/failed).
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

queue_busy() {  # a queue job started and not finished (and not cancelled)
  local d
  for d in "$QJOBS"/*/; do
    [ -f "$d/started.json" ] && [ ! -f "$d/result.json" ] && [ ! -f "$d/cancel" ] && { basename "$d"; return 0; }
  done
  return 1
}
gpu_free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1/1024}'; }
need_gb() {  # the gate's own figure: model vram_gb + simulator share + margin
  (cd $CLONE && asp env PYTHONPATH=$CLONE:$CLONE/src PADDOCK_CONFIG=$S/paddock_$1.toml $PY -c "
from tools.gate import smoke_need_gb
from paddock.registry import load_models
print(smoke_need_gb('$1', load_models()['$2'].vram_gb))") 2>/dev/null || echo 40
}
wait_turn() {  # $1 bench $2 model $3 step
  local j last="" need free
  while j=$(queue_busy); do
    [ "$j" != "$last" ] && status "$3: waiting for queue job $j to finish (checked every ${POLL}s)"; last=$j; sleep $POLL
  done
  need=$(need_gb $1 $2); last=""
  while :; do
    free=$(gpu_free_gb)
    awk -v f="$free" -v n="$need" 'BEGIN{exit !(f>=n)}' && break
    [ -z "$last" ] && status "$3: waiting for $need GB of free GPU memory ($free GB free now; checked every ${POLL}s)"; last=1
    sleep $POLL
    j=$(queue_busy) && { status "$3: queue job $j started while waiting; waiting for it"; wait_turn "$@"; return; }
  done
}
preload() {  # the AlpaSim bridge's own import, as paddock, timed
  local t0=$(date +%s.%N)
  (cd /tmp && asp env PYTHONPATH=$CLONE/src $ALPY -c "import paddock.adapters.benchmarks.alpasim.bridge") >/dev/null 2>&1
  python3 -c "print(f'{$(date +%s.%N)-$t0:.1f}')"
}
keep_warm() { while :; do sleep 180; t=$(preload); awk -v t=$t 'BEGIN{exit !(t>20)}' && say "keep-warm: slow import $t s"; done; }

new_run_id() {  # $1 bench $2 model $3 file listing the run dirs before the launch
  comm -13 "$3" <(ls -1 "$RUNS/$1/$2" 2>/dev/null | sort) | tail -1
}
finished_ok() {  # $1 bench $2 model $3 run_id $4 expected units: run.json written and every unit scored
  [ -n "$3" ] && [ -f "$CLONE/results/$1/$2/$3/run.json" ] || return 1
  local n
  n=$(python3 - "$RUNS/$1/$2/$3/samples.jsonl" "$1" <<'PY'
import json, sys
p, bench = sys.argv[1:]
units = set()
try:
    for line in open(p):
        if line.strip():
            n = json.loads(line)["native_id"]
            units.add(n.get("scene") if bench == "alpasim" else (n.get("scenario"), n.get("scene"), n.get("run")))
except FileNotFoundError:
    pass
print(len(units))
PY
)
  [ "$n" -ge "$4" ]
}

# run_one STEP LABEL BENCH MODEL EXPECTED EXTRA_ARGS...
run_one() {
  local step=$1 label=$2 bench=$3 model=$4 expected=$5; shift 5
  local rid attempts state before log rc kw
  state=$(sget $step state); rid=$(sget $step run_id); attempts=$(sget $step attempts); attempts=${attempts:-0}
  if [ "$state" = done ]; then say "$step: done earlier ($model:$rid), skipped"; return 0; fi
  if [ "$state" = failed ]; then say "$step: failed earlier, skipped"; return 1; fi
  if [ -n "$rid" ] && finished_ok $bench $model $rid $expected; then
    sset $step state done; status "$step ($label): found finished on restart: $model:$rid"; return 0
  fi
  while [ "$attempts" -lt $MAX_ATTEMPTS ]; do
    attempts=$((attempts + 1)); sset $step attempts $attempts
    wait_turn $bench $model "$step"
    [ $bench = alpasim ] && status "$step: bridge pre-load $(preload) s"
    before=$(mktemp); ls -1 "$RUNS/$bench/$model" 2>/dev/null | sort > "$before"
    log=$S/logs/${step}_attempt${attempts}.log
    local resume=(); [ -n "$rid" ] && resume=(--resume "$rid")
    status "$step ($label): attempt $attempts of $MAX_ATTEMPTS started: $bench $model${rid:+ (resuming $rid)}; log $log"
    kw=""; [ $bench = alpasim ] && { keep_warm & kw=$!; }
    local envs=(PYTHONUNBUFFERED=1 PYTHONPATH=$CLONE/src PADDOCK_BASE_PORT=$BASE_PORT PADDOCK_CONFIG=$S/paddock_$bench.toml)
    [ $bench = neuroncap ] && envs+=(PADDOCK_NCAP_MANAGE_RENDERER=true)
    # sudo resets the environment, so everything the run needs goes through `env` after it.
    asp env "${envs[@]}" bash -c 'cd "$1" && shift && exec taskset -c '"$CORES"' nice "$@"' _ "$CLONE" \
        $PY -m paddock.cli run --bench $bench --model $model "$@" "${resume[@]}" > "$log" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do  # record the run id as soon as it exists, so a restart can resume it
      [ -z "$rid" ] && { rid=$(new_run_id $bench $model "$before"); [ -n "$rid" ] && sset $step run_id "$rid"; }
      sleep 30
    done
    wait $pid; rc=$?
    [ -n "$kw" ] && kill $kw 2>/dev/null
    [ -z "$rid" ] && { rid=$(new_run_id $bench $model "$before"); [ -n "$rid" ] && sset $step run_id "$rid"; }
    rm -f "$before"
    if [ $rc -eq 0 ] && finished_ok $bench $model "$rid" $expected; then
      sset $step state done; status "$step ($label): DONE $model:$rid (attempt $attempts)"
      result "- $step ($label): $bench $model:$rid finished on attempt $attempts"
      return 0
    fi
    status "$step ($label): attempt $attempts FAILED (exit $rc, run ${rid:-none}); tail: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"
    sleep 60
  done
  sset $step state failed
  status "$step ($label): FAILED after $MAX_ATTEMPTS attempts; recorded and skipped"
  result "- $step ($label): $bench $model FAILED after $MAX_ATTEMPTS attempts (last run ${rid:-none}); see $S/logs/${step}_attempt*.log"
  return 1
}

analyze() {  # $1 bench $2 expected units -> prints the rule
  local out; out=$(cd $CLONE && asp env PYTHONPATH=$CLONE:$CLONE/src PADDOCK_CONFIG=$S/paddock_$1.toml \
      $PY $S/analyze.py $1 "$(sget ${3} run_id)" "$(sget ${4} run_id)" $S/picks/actworld_$1.jsonl $S/logs $2 2>&1)
  result "" "$out" ""
  echo "$out" | awk '/^RULE: /{print $2}' | tail -1
}

preflight() {  # every path, the scene list and the permissions; starts no simulation
  local ok=0 m f
  for m in $MOUNTS; do mountpoint -q $m || { echo "FAIL not mounted: $m"; ok=1; }; done
  for f in $CLONE/src/paddock/cli.py $S/paddock_alpasim.toml $S/paddock_neuroncap.toml $S/analyze.py $PY $ALPY; do
    asp test -r $f || { echo "FAIL paddock cannot read $f"; ok=1; }
  done
  for f in $RUNS $S/picks $S/logs $CLONE/results; do asp test -w $f || { echo "FAIL paddock cannot write $f"; ok=1; }; done
  [ "$(asp git -C $CLONE rev-parse HEAD)" = $COMMIT ] || { echo "FAIL clone not at $COMMIT"; ok=1; }
  sudo -n -u paddock true || { echo "FAIL sudo -u paddock"; ok=1; }
  local n; n=$(cd $CLONE && asp env PYTHONPATH=$CLONE/src PADDOCK_CONFIG=$S/paddock_alpasim.toml $PY -c "
from paddock.adapters.benchmarks.alpasim.harness import load_scene_set
s = load_scene_set('public_2601_30scenes'); g = set(load_scene_set('public_2601_gate10'))
print(len(s), len(set(s) & g))" 2>&1)
  [ "$n" = "30 10" ] && echo "ok scene list: 30 scenes, 10 shared with the gate's ten" || { echo "FAIL scene list: $n"; ok=1; }
  return $ok
}

# ---------------------------------------------------------------------------------------------
for i in $(seq 1 60); do  # after a reboot the HDDs mount late (QUEUE_MOVE.md, 1 Dec)
  missing=""; for m in $MOUNTS; do mountpoint -q $m || missing="$missing $m"; done
  [ -z "$missing" ] && break; say "waiting for mounts:$missing"; sleep 30
done
if ! preflight; then status "STOPPED: preflight failed (see driver.log)"; exit 1; fi
if [ $DRY = 1 ]; then
  echo "dry run: preflight passed"
  for b in alpasim:drivejepa alpasim:actworld neuroncap:drivejepa neuroncap:actworld; do
    echo "  need for ${b%%:*} ${b#*:}: $(need_gb ${b%%:*} ${b#*:}) GB; free now $(gpu_free_gb) GB"
  done
  echo "  queue job running: $(queue_busy || echo none)"
  echo "  bridge pre-load: $(preload) s"
  echo "  state: $(cat $STATE 2>/dev/null || echo none)"
  rc=0
  for b in alpasim:drivejepa alpasim:actworld neuroncap:drivejepa neuroncap:actworld; do
    bench=${b%%:*}; model=${b#*:}; extra=(); ncap=(); [ $bench = neuroncap ] && { extra=(--scene $NCAP_SCENES --runs 10); ncap=(PADDOCK_NCAP_MANAGE_RENDERER=true); }
    out=$(cd $CLONE && asp env PYTHONPATH=$CLONE/src PADDOCK_BASE_PORT=$BASE_PORT PADDOCK_CONFIG=$S/paddock_$bench.toml "${ncap[@]}" \
          $PY -m paddock.cli run --bench $bench --model $model "${extra[@]}" --dry-run 2>&1); r=$?
    echo "  paddock run --dry-run $bench $model: exit $r"; echo "$out" | tail -6 | sed 's/^/      /'
    [ $r -eq 0 ] || rc=1
  done
  exit $rc
fi

[ -f "$RES" ] || result "# H21 step 2: add-on (actworld, A+m) against base (drivejepa, D+m), closed loop" "" \
  "Driver run_step2.sh; paddock 9ace6b50 (clone step2/paddock); rule from gallops-actworld 03b9a1f." ""
status "ARMED: run_step2.sh (pid $$); state: $(tr -d '\n ' < $STATE 2>/dev/null || echo none)"

# Stage A
if [ "$(sget stageA state)" = "" ]; then
  okA=0
  run_one r4 H21.r4 alpasim drivejepa 30 || okA=1
  run_one r5 H21.r5 alpasim actworld 30 || okA=1
  if [ $okA = 0 ]; then
    result "## Stage A: AlpaSim, 30 scenes (public_2601_30scenes)" ""
    rule=$(analyze alpasim 30 r4 r5)
  else
    rule=INCOMPLETE; result "## Stage A: INCOMPLETE (an arm failed); the rule is not applied" ""
  fi
  sset stageA state "$rule"; status "STAGE A: rule $rule (details in results.md)"
fi
ruleA=$(sget stageA state)

# Stage B, only after a passing stage A
if [ "$ruleA" != PASS ]; then
  status "STAGE B: not started (stage A rule $ruleA)"; result "## Stage B: not run (stage A: $ruleA)"
  status "DONE"; exit 0
fi
if [ "$(sget stageB state)" = "" ]; then
  okB=0
  run_one r6 H21.r6 neuroncap drivejepa 200 --scene $NCAP_SCENES --runs 10 || okB=1
  run_one r7 H21.r7 neuroncap actworld 200 --scene $NCAP_SCENES --runs 10 || okB=1
  if [ $okB = 0 ]; then
    result "## Stage B: neuroNCAP, full official set (20 pairs x 10 runs)" ""
    analyze neuroncap 20 r6 r7 >/dev/null; sset stageB state done
  else
    sset stageB state INCOMPLETE; result "## Stage B: INCOMPLETE (an arm failed)"
  fi
  status "STAGE B: $(sget stageB state) (details in results.md)"
fi
status "DONE"

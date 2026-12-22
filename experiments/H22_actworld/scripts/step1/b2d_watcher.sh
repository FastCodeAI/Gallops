#!/bin/bash
# H21 step 1 watcher, version 2 (4 Dec 2026; version 1 is b2d_watcher.sh.bak-20261201).
# After the 1 Dec reboot, D+m, A+m and A were retried in that order (D finished all 9 benchmarks
# and is not re-run). This script:
#   1. waits for D+m's retry, then compares D against the completed D+m (tools.gate check on a
#      manifest) for the subsets D's own verdict could not pair (no D+m run then);
#   2. waits for A+m and A, then fills gate.toml, runs the gate check and interaction.py;
#   3. once the queue is idle, makes the repos switch (same guards as version 1).
# Resumable: on start it reads each job's state from the queue's files (result.json exists only
# for a finished attempt; `retry` moves it aside), and skips any stage whose "done" line is
# already in b2d_watcher.status. Runs as siddesh, detached (setsid). Status lines go to $ST.
set -uo pipefail
umask 002
OUT={data.data8t}/actworld/step1; LOG=$OUT/b2d_watcher.log; ST=$OUT/b2d_watcher.status
exec >>"$LOG" 2>&1
P={paddock_checkout}
G={gallops_checkout}/experiments/H21_actworld
Q={paddock_site}/queue; CONF={paddock_site}/paddock.toml
PY=$P/.venv/bin/python
COMMIT=9ace6b507a2bb4ccb72e3808de86e3400b90400f
CK=$Q/checkouts/$COMMIT; RES=$CK/results
DM=20261130T202918-siddesh-b4f0; D=20261130T202921-siddesh-c6b6
AM=20261130T232252-siddesh-9f42; A=20261130T232254-siddesh-4ea5
# 6 Dec: D's alpasim comes from this alpasim-only job (D's own run lost a scene to the bridge limit).
DA=20261206T051223-siddesh-55ac
POLL=600
say() { echo "$(date -u +%FT%TZ) $*"; }
status() { echo "$(date -u +%FT%TZ) $*" >> "$ST"; say "STATUS $*"; }
stage_done() { [ -f "$ST" ] && grep -q " $1" "$ST"; }
queue() { (cd $P && PADDOCK_CONFIG=$CONF $PY -m tools.gate_queue "$@"); }
gate() { (cd $CK && PYTHONPATH=$CK/src PADDOCK_CONFIG=$CONF $PY -m tools.gate "$@"); }
# Job state from the queue's own files: pending / running / done / error / cancelled.
jstate() { python3 - "$Q/jobs/$1" <<'PY'
import json, os, sys
d = sys.argv[1]
if os.path.isfile(f"{d}/result.json"):
    print(json.load(open(f"{d}/result.json")).get("state", "error"))
elif os.path.isfile(f"{d}/started.json"):
    print("running")
else:
    print("cancelled" if os.path.isfile(f"{d}/cancel") else "pending")
PY
}
finished() { case $(jstate $1) in done|error|cancelled) return 0;; *) return 1;; esac; }
unfinished() { python3 -c "import json;print(' '.join(json.load(open('$Q/jobs/$1/result.json')).get('unfinished') or []))"; }
wait_for() { for j in "$@"; do
  local last=""; while ! finished $j; do s=$(jstate $j); [ "$s" != "$last" ] && say "$j: $s"; last=$s; sleep $POLL; done
  say "$j finished: $(jstate $j) [unfinished: $(unfinished $j)]"; done; }

say "== watcher v2 $$ armed; D+m $(jstate $DM), D $(jstate $D), A+m $(jstate $AM), A $(jstate $A)"
stage_done "ARMED" || status "ARMED: watcher v2 (pid $$); D+m $(jstate $DM), A+m $(jstate $AM), A $(jstate $A); D not re-run"

# 1. D against the completed D+m, for the subsets D's own verdict could not pair.
if ! stage_done "D-vs-D+m: done"; then
  wait_for $DM
  [ "$(jstate $DM)" = done ] || { status "STOPPED: D+m retry ended '$(jstate $DM)'"; exit 1; }
  # 4 Dec: D+m's neuroncap failed on port 8800 (now 8811). Retry it once, as paddock, so only what
  # did not finish reruns; it goes to the back of the queue (after A+m and A if they are queued).
  left=$(unfinished $DM)
  if [ -n "$left" ] && ! stage_done "D+m: retried"; then
    (cd {paddock_site}/worker && sudo -n -u paddock env PADDOCK_CONFIG=$CONF {paddock_site}/venv/bin/python -m tools.gate_queue retry $DM) \
      || { status "STOPPED: could not retry D+m"; exit 1; }
    status "D+m: retried for [$left]; queue order: $(queue ls 2>/dev/null | grep -E 'running since|pending' | awk '{print $1}' | tr '\n' ' ')"
    sleep 30; wait_for $DM
    [ "$(jstate $DM)" = done ] || { status "STOPPED: D+m second retry ended '$(jstate $DM)'"; exit 1; }
  fi
  status "D+m: done [unfinished: $(unfinished $DM)]"
  python3 - $Q/jobs/$DM/smoke/state.json $Q/jobs/$D/smoke/state.json $Q/jobs/$D/verdict.json $RES $OUT/d_vs_dm.toml <<'PY'
import json, sys
dm, d, verdict, res, out = sys.argv[1:]
dm, d = json.load(open(dm)), json.load(open(d))
# A subset is paired when D's run for it is a candidate in D's own verdict (pairs carry no subset name).
cands = {p["candidate"] for p in json.load(open(verdict)).get("pairs", [])}
paired = {s for s, v in d.items() if f"drivejepa:{v.get('run_id')}" in cands}
lines = ["# D (DRIVEJEPA_MOMENTUM=off) against the completed D+m (drivejepa --baseline), H21 watcher v2.",
         "# Only the subsets D's own queue verdict had no D+m run for.", ""]
names = []
for sub in ("kitscenes", "nuscenes", "navsim", "neuroncap_quick", "bench2drive_quick", "alpasim_quick",
            "neuroncap", "bench2drive", "alpasim"):
    if sub in paired:
        continue
    a, b = (dm.get(sub) or {}).get("run_id"), (d.get(sub) or {}).get("run_id")
    if not (a and b):
        print(f"skip {sub}: D+m {a} D {b}", file=sys.stderr); continue
    bench = sub.removesuffix("_quick")
    lines += ["[[pair]]", f'bench = "{bench}"', f'subset = "{sub}"', f'baseline = "drivejepa:{a}"',
              f'baseline_results = "{res}"', f'candidate = "drivejepa:{b}"', f'candidate_results = "{res}"', ""]
    names.append(sub)
open(out, "w").write("\n".join(lines))
print(" ".join(names))
PY
  gate check $OUT/d_vs_dm.toml --results $RES --json $OUT/d_vs_dm.json > $OUT/d_vs_dm.txt 2>&1
  rc=$?; status "D-vs-D+m: done (gate check exit $rc; $OUT/d_vs_dm.txt, pairs in $OUT/d_vs_dm.toml)"
fi

# 2. A+m, then A; then gate.toml, the gate check and interaction.py.
if ! stage_done "RESULTS: done"; then
  wait_for $AM
  [ "$(jstate $AM)" = done ] || { status "STOPPED: A+m retry ended '$(jstate $AM)'; A will find no baselines"; exit 1; }
  status "A+m: done [unfinished: $(unfinished $AM)]"
  wait_for $A
  [ "$(jstate $A)" = done ] || { status "STOPPED: A retry ended '$(jstate $A)'"; exit 1; }
  status "A: done [unfinished: $(unfinished $A)]"
  # 4 Dec: D was retried to resume its alpasim (one scene lost to the bridge timeout on 1 Dec).
  wait_for $D
  [ "$(jstate $D)" = done ] || { status "STOPPED: D retry ended '$(jstate $D)'"; exit 1; }
  status "D: done [unfinished: $(unfinished $D)]"
  wait_for $DA
  [ "$(jstate $DA)" = done ] && [ -z "$(unfinished $DA)" ] || { status "STOPPED: D alpasim-only job $DA ended '$(jstate $DA)' [unfinished: $(unfinished $DA)]"; exit 1; }
  status "D alpasim (job $DA): done"
  python3 - $G/gate.toml $OUT/gate_resolved.toml $COMMIT $DM $D $AM $A $DA <<'PY'
import json, re, sys
src, resolved, commit, dm, d, am, a, da = sys.argv[1:]
state = {k: json.load(open(f"{paddock_site}/queue/jobs/{j}/smoke/state.json")) for k, j in
         (("D+m", dm), ("D", d), ("A+m", am), ("A", a))}
state["D"]["alpasim"] = json.load(open(f"{paddock_site}/queue/jobs/{da}/smoke/state.json"))["alpasim"]
text = open(src).read()
blocks = text.split("[[pair]]")
out, missing = [blocks[0]], []
for b in blocks[1:]:
    subset = re.search(r'subset = "([^"]+)"', b).group(1)
    def run(m):
        arm = m.group(2)
        s = state[arm].get(subset, {})
        rid = s.get("run_id") if s.get("exit") == 0 else None
        if not rid:
            missing.append(f"{arm}:{subset}")
            return m.group(0)
        return f'{m.group(1)}{rid}"'
    b = re.sub(r'((?:drivejepa|actworld):)<(D\+m|D|A\+m|A) run id[^>]*>"', run, b)
    b = re.sub(r"<commit of the [AD] jobs?>", commit, b)
    out.append(b)
if missing:
    raise SystemExit("no finished run for " + ", ".join(sorted(set(missing))))
filled = "[[pair]]".join(out)
open(src, "w").write(filled)
open(resolved, "w").write(filled.replace("{paddock_site}", "{paddock_site}"))
print("gate.toml filled")
PY
  [ $? -eq 0 ] || { status "STOPPED: could not fill gate.toml (see $LOG)"; exit 1; }
  gate check $OUT/gate_resolved.toml --results $RES --json $OUT/gate_check.json > $OUT/gate_check.txt 2>&1
  say "gate check exit $?"
  for sub in kitscenes nuscenes navsim neuroncap_quick neuroncap bench2drive_quick bench2drive alpasim_quick alpasim; do
    bench=${sub%_quick}
    args=$(python3 -c "
import json
ids={a:json.load(open(f'{paddock_site}/queue/jobs/{j}/smoke/state.json'))['$sub']['run_id'] for a,j in (('dm','$DM'),('d','$D'),('am','$AM'),('a','$A'))}
print(f\"--dm drivejepa:{ids['dm']} --d drivejepa:{ids['d']} --am actworld:{ids['am']} --a actworld:{ids['a']}\")")
    (cd $P && PADDOCK_CONFIG=$CONF $PY $G/scripts/interaction.py --bench $bench $args --json $OUT/interaction_$sub.json > $OUT/interaction_$sub.txt 2>&1)
    say "interaction $sub exit $?"
  done
  status "RESULTS: done. gate check $OUT/gate_check.txt; interaction $OUT/interaction_*.json; gate.toml filled (uncommitted)"
fi

# 3. The repos switch, once the queue is idle: the queue's own clones under {data.data8t}/../paddock/repos
#    via {paddock_site}/paddock.toml.repos-new. Same guards as version 1; the doctor guard fails only on
#    a FAIL line that the live config's doctor (run just before) does not already have.
stage_done "REPOS:" && { say "repos stage already recorded; exiting"; exit 0; }
NEW={paddock_site}/paddock.toml.repos-new; BAK={paddock_site}/paddock.toml.bak-repos
LIVE_SHA=4a0f88d2294e089840df416c186a836610b4c7a2bcbe96aa879a03e4a4e15320   # paddock.toml after the 4 Dec renderer_port change (8800 -> 8811); was f2aafd09...
NEW_SHA=b0a19cc9213a05d95fd07aaf092e6ac4790bb1c7da0393ebd7088c94b55ad2dd   # repos-new with the same renderer_port change (4 Dec); was 30cf6a81...
busy() { queue ls 2>/dev/null | grep -E 'running since|pending' >/dev/null; }
doctor() { sudo -n -u paddock bash -c "cd $CK && PYTHONPATH=src PADDOCK_CONFIG=$CONF {paddock_site}/venv/bin/python -m paddock.cli doctor" > $1 2>&1; grep -E '^\s+\[FAIL\]' $1 | awk '{print $2}' | sort -u; }
while busy; do sleep $POLL; done
[ "$(sha256sum < $CONF | cut -d' ' -f1)" = "$LIVE_SHA" ] || { status "REPOS: not switched: paddock.toml changed since repos-new was made (copying would undo that edit)"; exit 1; }
[ "$(sha256sum < $NEW | cut -d' ' -f1)" = "$NEW_SHA" ] || { status "REPOS: not switched: paddock.toml.repos-new changed since 4 Dec"; exit 1; }
before=$(doctor $OUT/repos_doctor_before.txt)
busy && { status "REPOS: not switched: a job appeared at the last moment"; exit 1; }
TS=$(date -u +%FT%TZ)
cp -p $CONF $BAK && cp $NEW $CONF || { [ -f $BAK ] && cp -p $BAK $CONF; status "REPOS: copy failed; paddock.toml restored"; exit 1; }
ok=1
after=$(doctor $OUT/repos_doctor.txt)
new_fail=$(comm -13 <(echo "$before") <(echo "$after") | tr '\n' ' ')
[ -n "${new_fail// /}" ] && ok=0
for m in drivejepa actworld; do
  sudo -n -u paddock bash -c "cd $CK && PYTHONPATH=src PADDOCK_CONFIG=$CONF {paddock_site}/venv/bin/python -m paddock.cli verify --model $m" > $OUT/repos_verify_$m.txt 2>&1 || ok=0
  grep -q ' 0 failure(s)' $OUT/repos_verify_$m.txt || ok=0
done
if [ $ok = 1 ]; then
  printf '\n### Repos switch done: %s\n\nThe watcher switched `{paddock_site}/paddock.toml` to the `repos-new` version with the queue idle. Backup `{paddock_site}/paddock.toml.bak-repos`. `paddock doctor` showed no failure the live config did not already have (before: %s) and `paddock verify` for drivejepa and actworld passed, as the paddock account. Revert: `cp -p {paddock_site}/paddock.toml.bak-repos {paddock_site}/paddock.toml`.\n' "$TS" "$(echo $before | tr '\n' ' ')" >> {data.data8t}/../paddock/QUEUE_MOVE.md
  status "REPOS: switched at $TS; no new doctor failure (already failing: $(echo $before)); verify drivejepa/actworld pass; backup $BAK"
else
  cp -p $BAK $CONF
  status "REPOS: switch FAILED checks (new doctor failures: [$new_fail]; see $OUT/repos_doctor.txt, repos_verify_*.txt); paddock.toml restored from $BAK"
fi

"""H21 step 3: record H21.r6, H21.r7 and the rule's verdict in experiment.toml, check, commit (no push).

Run by run_step3.sh as siddesh once both arms are settled (finished or failed). Stdlib only.
  record3.py --repo <gallops-actworld> --python <python with gallops> --step3 <step3 dir> [--no-commit]

Inserts two [[runs]] entries (before the first [[checks]], where the other runs are) and appends a
[[checks]] entry with the verdict, then `gallops experiments render --write` and `make check`. Only
if the check passes are experiment.toml and CARD.md committed (nothing else: gate.toml stays as it
is). If the check fails the two files are restored and the failure is printed; the caller records it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXP = "experiments/H21_actworld"
COMMIT_RULE = "33400ab"


def q(s: str) -> str:
    """A TOML basic string."""
    return json.dumps(s, ensure_ascii=False)


def num(x, nd=4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def sgn(x, nd=4) -> str:
    return "n/a" if x is None else f"{x:+.{nd}f}"


def run_entry(rid: str, label: str, st: dict, model: str, notes: str, result: str) -> str:
    started, ended = (st.get("started") or "")[:10], (st.get("ended") or "")[:10]
    out = [
        "[[runs]]",
        f"id = {q(rid)}",
        f"label = {q(label)}",
    ]
    if started:
        out.append(f"started = {started}")
    if ended:
        out.append(f"ended = {ended}")
    out += [
        'start_from = "released"',
        "trained = []",
        f"frozen = [{q('everything: ' + model + ' at its paddock model.yaml defaults (momentum on), as released')}]",
        f"notes = {q(notes)}",
        "",
        "  [[runs.data]]",
        'dataset = "neuroncap"',
        'split = "official"',
        'role = "eval"',
        "n = 200",
        'unit = "samples"',
        'note = "neuroNCAP official set: 20 scenario-scene pairs over 14 scenes (stationary 10, frontal 5, side 5), 10 runs each"',
    ]
    if result:
        out += ["", result]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--step3", required=True)
    ap.add_argument("--no-commit", action="store_true")
    a = ap.parse_args()
    repo, s3 = Path(a.repo), Path(a.step3)
    state = json.loads((s3 / "state.json").read_text())
    an_path = s3 / "logs" / "analysis_neuroncap.json"
    an = json.loads(an_path.read_text()) if an_path.is_file() else {}
    verdict = state.get("result", {}).get("state") or an.get("rule") or "INCOMPLETE"
    r6, r7 = state.get("r6", {}), state.get("r7", {})

    def arm_note(st: dict, model: str, other: str) -> str:
        how = (f"finished on attempt {st.get('attempts')}" if st.get("state") == "done"
               else f"did NOT finish: {st.get('state', 'not run')} after {st.get('attempts', 0)} attempt(s)")
        return (f"H21 step 3 ({other}). Paddock: model {model} at commit 9ace6b50 (paddock's own clone, "
                f"step2/paddock at the training site), its model.yaml defaults (momentum on); site config "
                f"step3/paddock_neuroncap.toml (the queue's live config through tools.gate.smoke_config: renderer port "
                f"8812, debug views off; runs root step3/runs{'; ACTWORLD_PICK_LOG on' if model == 'actworld' else ''}). "
                f"`paddock run --bench neuroncap --scene <the 14 official scenes> --runs 10`, run "
                f"{st.get('run_id') or 'none'}, {how}. Driven unattended by run_step3.sh (step3/status, step3/results.md).")

    res6 = res7 = ""
    if verdict in ("PASS", "FAIL"):
        res6 = "\n".join([
            "  [[runs.results]]", 'bench = "neuroncap"', 'metric = "NCAP score (0-5)"',
            'subset = "official set, 20 pairs x 10 runs, momentum on"', "n = 200", 'unit = "sample"',
            f"value = {q(num(an.get('dm_mean')))}", 'better = "higher"', 'strength = "moderate"', 'flags = ["adapted"]',
            f"note = {q('collision rate ' + num(an.get('coll_dm'), 3) + '; D+m, the baseline of H21.r7')}",
            f"source = {q('paddock run ' + str(r6.get('run_id')) + ' samples.jsonl, through step3/analyze3.py')}",
        ])
        pt = an.get("per_type") or {}
        types = "; ".join(f"{k} {sgn(v.get('diff'), 3)} (t {sgn(v.get('t'), 2)})" for k, v in pt.items())
        res7 = "\n".join([
            "  [[runs.results]]", 'bench = "neuroncap"', 'metric = "NCAP score (0-5)"',
            'subset = "official set, 20 pairs x 10 runs, momentum on"', "n = 200", 'unit = "sample"',
            f"baseline = {q('H21.r6, D+m (drivejepa, momentum on), paired per sample')}",
            f"baseline_value = {q(num(an.get('dm_mean')))}",
            f"value = {q(num(an.get('am_mean')))}", 'better = "higher"', 'strength = "moderate"', 'flags = ["adapted"]',
            f"note = {q(f'''A+m - D+m {sgn(an.get('mean'))}, t {sgn(an.get('t_pair'), 3)} on 20 scenario-scene pairs (tools.gate compare), {sgn(an.get('t_scene'), 3)} on 14 scenes; step-3 rule {verdict}. Collision rate D+m {num(an.get('coll_dm'), 3)}, A+m {num(an.get('coll_am'), 3)}. Per type: {types}. Final pick differs from the base pick on {an.get('pick_change_pct', 0):.1f} % of {an.get('picks')} plans.''')}",
            f"source = {q('paddock runs ' + str(r6.get('run_id')) + ' and ' + str(r7.get('run_id')) + ', through step3/analyze3.py (analysis_neuroncap.md)')}",
        ])

    runs_txt = run_entry("H21.r6", "Step 3: D+m (drivejepa, momentum on), neuroNCAP full official set", r6, "drivejepa",
                         arm_note(r6, "drivejepa", "D+m, the baseline arm"), res6)
    runs_txt += "\n" + run_entry("H21.r7", "Step 3: A+m (actworld, momentum on), neuroNCAP full official set", r7, "actworld",
                                 arm_note(r7, "actworld", "A+m, the candidate arm"), res7)

    if verdict in ("PASS", "FAIL"):
        result = (f"{verdict}. A+m - D+m on neuroNCAP's official set (200 samples paired): mean {sgn(an.get('mean'))} "
                  f"(D+m {num(an.get('dm_mean'))}, A+m {num(an.get('am_mean'))}), t {sgn(an.get('t_pair'), 3)} clustered on the "
                  f"20 scenario-scene pairs (tools.gate compare, verdict {an.get('compare_verdict')}), t {sgn(an.get('t_scene'), 3)} "
                  f"clustered on the 14 scenes; the rule needs mean >= +0.15 and both t >= 1.5: {an.get('why')}. "
                  f"Reported, not ruled: collision rate D+m {num(an.get('coll_dm'), 3)}, A+m {num(an.get('coll_am'), 3)}; per type "
                  + "; ".join(f"{k} {sgn(v.get('diff'), 3)} (t {sgn(v.get('t'), 2)}, collision {num(v.get('coll_dm'), 2)} -> "
                              f"{num(v.get('coll_am'), 2)})" for k, v in (an.get('per_type') or {}).items())
                  + f". Final pick differs from the base pick on {an.get('pick_changed')} of {an.get('picks')} plans "
                  f"({an.get('pick_change_pct', 0):.1f} %). Strength: a pre-registered rule applied to a complete paired run.")
    else:
        why = an.get("why") if an.get("rule") == "INCOMPLETE" else "an arm did not finish within its 3 attempts"
        result = (f"INCOMPLETE: {why}; the rule is not applied. "
                  f"H21.r6 {r6.get('state', 'not run')}, H21.r7 {r7.get('state', 'not run')}. Strength: no result.")
    check = "\n".join([
        "[[checks]]",
        f"name = {q('Step 3 result: does ActWorld' + chr(39) + 's reranker improve crash-test driving (neuroNCAP) on our Drive-JEPA?')}",
        f"date = {(r7.get('ended') or r6.get('ended') or '')[:10] or '2026-12-07'}",
        f"result = {q(result)}",
        f"decided = {q('recorded automatically by the step-3 driver against the rule committed in ' + COMMIT_RULE + ' before any step-3 run; next steps are for Siddesh to decide')}",
        f"source = {q('run_step3.sh, analyze3.py and record3.py; step3/results.md, logs/analysis_neuroncap.md and compare_neuroncap.txt (off-repo at the training site, in the step3 folder beside step2)')}",
    ]) + "\n"

    toml = repo / EXP / "experiment.toml"
    card = repo / EXP / "CARD.md"
    orig_toml, orig_card = toml.read_text(), card.read_text()
    if 'id = "H21.r6"' in orig_toml:
        print("H21.r6 already recorded; nothing to do")
        return 0
    i = orig_toml.index("\n[[checks]]\n") + 1
    new = orig_toml[:i] + runs_txt + "\n" + orig_toml[i:].rstrip("\n") + "\n\n" + check
    toml.write_text(new)

    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["PATH"] = ":".join(p for p in env.get("PATH", "/usr/bin:/bin").split(":") if "Paddock/.venv" not in p) or "/usr/bin:/bin"
    env["PYTHONPATH"] = str(repo / "src")

    def sh(cmd: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)

    steps = [[a.python, "-c", "import sys; from gallops.cli import app; sys.argv = ['gallops', 'experiments', 'render', '--write']; app()"],
             ["make", "check", f"PY={a.python}"]]
    for cmd in steps:
        p = sh(cmd)
        if p.returncode != 0:
            (s3 / "logs" / "record3_failed_experiment.toml").write_text(new)
            toml.write_text(orig_toml)
            card.write_text(orig_card)
            print(f"RECORD FAILED at {' '.join(cmd[-3:])} (exit {p.returncode}); experiment.toml and CARD.md restored; "
                  f"the attempted file is logs/record3_failed_experiment.toml\n{(p.stdout + p.stderr)[-3000:]}")
            return 1
    if a.no_commit:
        print("recorded, checked; not committed (--no-commit)")
        return 0
    msg = (f"H21 step 3: record H21.r6, H21.r7 and the neuroNCAP verdict ({verdict})\n\n"
           f"{result[:600]}\n\nRecorded by the step-3 driver against the rule of {COMMIT_RULE}.\n\n"
           "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01TFyciDWPEAKmaKodb929sv\n")
    p = sh(["git", "add", f"{EXP}/experiment.toml", f"{EXP}/CARD.md"])
    p2 = sh(["git", "commit", "-q", "-m", msg, "--", f"{EXP}/experiment.toml", f"{EXP}/CARD.md"]) if p.returncode == 0 else p
    if p2.returncode != 0:
        print(f"RECORD FAILED at git commit: {(p2.stdout + p2.stderr)[-2000:]}")
        return 1
    print("COMMITTED " + sh(["git", "log", "-1", "--format=%h"]).stdout.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())

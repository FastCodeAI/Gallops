"""H21 step 2: one stage's comparison, drivejepa (D+m) baseline against actworld (A+m) candidate.

Run by run_step2.sh with the queue's interpreter, cwd = the step-2 paddock clone at 9ace6b50 and
PADDOCK_CONFIG = that stage's config. It runs `tools.gate compare` (the scene-clustered paired
statistics the rule is written against), then adds what compare does not print: the per-unit
differences sorted, the scenes outside the gate's AlpaSim ten alone, and actworld's pick-change
rate from its pick log. For AlpaSim it evaluates the step-2 rule fixed in H21's experiment.toml
(commit 03b9a1f) before any run:

    mean(A+m - D+m) >= +0.03  AND  t >= 1.0  AND  no scene with A+m worse by more than 0.3

The last line printed is `RULE: PASS`, `RULE: FAIL` or `RULE: INCOMPLETE` (AlpaSim) or `RULE: n/a`
(neuroNCAP, which has no rule). Usage:
    analyze.py <bench> <dm_run_id> <am_run_id> <picks.jsonl> <out_dir> <expected_units>
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

RULE_MEAN, RULE_T, RULE_WORST = 0.03, 1.0, 0.3


def samples(runs_root: Path, bench: str, model: str, run_id: str) -> list[dict]:
    """The run's per-sample records; a resumed run may repeat a sample, the last one wins."""
    path = runs_root / bench / model / run_id / "samples.jsonl"
    last: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            last[rec["sample_id"]] = rec
    return list(last.values())


def paired_t(diffs: list[float]) -> tuple[float, float | None, float | None]:
    """Mean, SE and t of per-unit differences (the unit already being the cluster)."""
    n = len(diffs)
    mean = statistics.fmean(diffs) if diffs else float("nan")
    if n < 2:
        return mean, None, None
    se = statistics.stdev(diffs) / math.sqrt(n)
    return mean, se, (mean / se if se > 0 else (math.inf if mean > 0 else -math.inf if mean < 0 else 0.0))


def main() -> int:
    bench, dm_id, am_id, picks, out_dir, expected = sys.argv[1:7]
    out, expected_units = Path(out_dir), int(expected)
    sys.path.insert(0, ".")
    from tools import paths
    from tools.gate import UNIT

    runs_root = paths.runs()
    primary = {"alpasim": "scene_score", "neuroncap": "ncap_score"}[bench]

    # 1. tools.gate compare, the statistics the rule names.
    cmp_json = out / f"compare_{bench}.json"
    proc = subprocess.run(
        [sys.executable, "-m", "tools.gate", "compare", "--bench", bench,
         "--baseline", f"drivejepa:{dm_id}", "--candidate", f"actworld:{am_id}", "--json", str(cmp_json)],
        capture_output=True, text=True,
    )
    (out / f"compare_{bench}.txt").write_text(proc.stdout + proc.stderr)
    pair = json.loads(cmp_json.read_text())["pairs"][0] if cmp_json.is_file() else {}

    # 2. Per-unit differences from the samples, unit as the gate clusters it.
    unit_of = UNIT[bench]
    by_unit: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"dm": [], "am": []})
    for arm, model, rid in (("dm", "drivejepa", dm_id), ("am", "actworld", am_id)):
        for s in samples(runs_root, bench, model, rid):
            v = (s.get("metrics") or {}).get(primary)
            if v is not None:
                by_unit[str(unit_of(s))][arm].append(float(v))
    shared = {u: (statistics.fmean(v["am"]) - statistics.fmean(v["dm"]), statistics.fmean(v["dm"]), statistics.fmean(v["am"]))
              for u, v in by_unit.items() if v["dm"] and v["am"]}
    n_dm = sum(1 for v in by_unit.values() if v["dm"])
    n_am = sum(1 for v in by_unit.values() if v["am"])
    complete = n_dm == expected_units and n_am == expected_units and len(shared) == expected_units
    diffs = sorted(shared.items(), key=lambda kv: kv[1][0])
    mean, se, t = paired_t([d for d, _, _ in shared.values()])

    lines = [f"### {bench}: D+m drivejepa:{dm_id} -> A+m actworld:{am_id}", ""]
    lines.append(f"tools.gate compare: verdict {pair.get('verdict')}, baseline {pair.get('baseline_mean')}, "
                 f"candidate {pair.get('candidate_mean')}, better by {pair.get('diff')}, SE {pair.get('se')}, "
                 f"t {pair.get('t')}, units {pair.get('units')} ({pair.get('unit_name')}), MDE {pair.get('mde')}; "
                 f"full text in compare_{bench}.txt")
    lines.append(f"From the samples: units with D+m {n_dm}, with A+m {n_am}, shared {len(shared)} of {expected_units} expected"
                 f"{'' if complete else ' -- INCOMPLETE'}; mean A+m - D+m {mean:+.4f}, SE {se if se is None else round(se, 4)}, "
                 f"t {t if t is None else round(t, 3)}")
    lines += ["", f"Per-unit {primary} differences, A+m - D+m, sorted:", "",
              "| unit | D+m | A+m | A+m - D+m |", "|---|---|---|---|"]
    lines += [f"| {u} | {b:.4f} | {c:.4f} | {d:+.4f} |" for u, (d, b, c) in diffs]

    if bench == "alpasim":
        gate10 = set(Path("src/paddock/adapters/benchmarks/alpasim/scenes/public_2601_gate10.yaml").read_text().split())
        gate10 = {x for x in gate10 if x.startswith("clipgt-")}
        rest = [d for u, (d, _, _) in shared.items() if u not in gate10]
        m2, se2, t2 = paired_t(rest)
        lines += ["", f"Scenes outside the gate's ten ({len(rest)}): mean {m2:+.4f}, SE "
                  f"{se2 if se2 is None else round(se2, 4)}, t {t2 if t2 is None else round(t2, 3)}"]

    # 3. Pick-change rate (actworld's final pick differs from the base pick).
    recs = []
    p = Path(picks)
    if p.is_file():
        recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    changed = sum(1 for r in recs if r.get("final_pick") != r.get("base_pick"))
    accepted = sum(1 for r in recs if r.get("gain_accepted"))
    fed = sum(1 for r in recs if r.get("momentum_fed"))
    lines += ["", f"actworld pick log ({p.name}; every plan of every attempt): {len(recs)} plans, final pick differs "
              f"from the base pick on {changed} ({(100 * changed / len(recs)) if recs else 0:.1f} %), gain selector "
              f"accepted {accepted}, momentum fed {fed}"]

    # 4. The rule (AlpaSim only).
    if bench == "alpasim":
        worst = min((d for d, _, _ in shared.values()), default=float("nan"))
        if not complete:
            rule = "INCOMPLETE"
            why = "an arm is missing scenes, so the rule is not applied"
        else:
            # The rule's mean and t are compare's (scene-clustered); the samples' figures are a cross-check.
            m, tt = pair.get("diff"), pair.get("t")
            if m is None or tt is None:
                m, tt = mean, t
            ok = (m >= RULE_MEAN, tt is not None and tt >= RULE_T, worst >= -RULE_WORST)
            rule = "PASS" if all(ok) else "FAIL"
            why = (f"mean {m:+.4f} {'>=' if ok[0] else '<'} +{RULE_MEAN}; t {tt if tt is None else round(tt, 3)} "
                   f"{'>=' if ok[1] else '<'} {RULE_T}; worst scene {worst:+.4f} {'within' if ok[2] else 'beyond'} -{RULE_WORST}")
        lines += ["", f"**Rule (H21 experiment.toml, 03b9a1f): {rule}** -- {why}"]
    else:
        rule = "n/a"
    (out / f"analysis_{bench}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"RULE: {rule}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

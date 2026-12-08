"""H21 step 3: neuroNCAP, drivejepa (D+m) baseline against actworld (A+m) candidate, and the rule.

Run by run_step3.sh with the queue's interpreter, cwd = the step-2 paddock clone at 9ace6b50 and
PADDOCK_CONFIG = step3/paddock_neuroncap.toml. The rule was committed to H21's experiment.toml
(gallops-actworld 33400ab) before any step-3 run:

    mean(A+m - D+m) on ncap_score >= +0.15  AND  t >= 1.5

t is taken twice with tools.gate compare's cluster-robust (CR1) formula: on compare's own
neuroNCAP unit (the scenario-scene pair, 20 clusters; read from compare's output) and on the
scene (14 clusters). Both must reach 1.5 (the conservative reading of "clustered by scene as
tools.gate compare does"). All 200 samples in both arms, else INCOMPLETE.

Also reported, not ruled: collision rate per arm, the result per scenario type, the per-scene and
per-pair differences sorted, and actworld's pick-change rate. Writes analysis_neuroncap.md and
analysis_neuroncap.json to <out_dir>; the last line printed is `RULE: PASS|FAIL|INCOMPLETE`.
Usage:  analyze3.py <dm_run_id> <am_run_id> <picks.jsonl> <out_dir> [expected_samples=200]
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

RULE_MEAN, RULE_T, BENCH = 0.15, 1.5, "neuroncap"


def samples(runs_root: Path, model: str, run_id: str) -> dict[str, dict]:
    """sample_id -> record; a resumed run may repeat a sample, the last one wins."""
    last: dict[str, dict] = {}
    path = runs_root / BENCH / model / run_id / "samples.jsonl"
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                last[rec["sample_id"]] = rec
    return last


def cr1(diffs: list[tuple[str, float]]) -> dict:
    """tools.gate compare's statistic: mean over samples, CR1 clustered standard error."""
    by: dict[str, list[float]] = defaultdict(list)
    for unit, d in diffs:
        by[unit].append(d)
    n, g = len(diffs), len(by)
    if n == 0:
        return {"n": 0, "clusters": 0, "mean": None, "se": None, "t": None}
    mean = sum(d for _, d in diffs) / n
    if g < 2:
        return {"n": n, "clusters": g, "mean": mean, "se": None, "t": None}
    resid = [sum(v) - len(v) * mean for v in by.values()]
    se = math.sqrt(g / (g - 1) * sum(e * e for e in resid) / (n * n))
    t = mean / se if se > 0 else (math.copysign(math.inf, mean) if abs(mean) > 1e-9 else 0.0)
    return {"n": n, "clusters": g, "mean": mean, "se": se, "t": t}


def f(x, nd=4):
    return "n/a" if x is None else (f"{x:+.{nd}f}" if isinstance(x, float) else str(x))


def main() -> int:
    dm_id, am_id, picks, out_dir = sys.argv[1:5]
    expected = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    out = Path(out_dir)
    sys.path.insert(0, ".")
    from tools import paths

    runs_root = paths.runs()

    # 1. tools.gate compare: the statistic the rule names.
    cmp_json = out / "compare_neuroncap.json"
    proc = subprocess.run(
        [sys.executable, "-m", "tools.gate", "compare", "--bench", BENCH,
         "--baseline", f"drivejepa:{dm_id}", "--candidate", f"actworld:{am_id}", "--json", str(cmp_json)],
        capture_output=True, text=True,
    )
    (out / "compare_neuroncap.txt").write_text(proc.stdout + proc.stderr)
    pair = json.loads(cmp_json.read_text())["pairs"][0] if cmp_json.is_file() else {}

    # 2. Paired samples.
    a, b = samples(runs_root, "drivejepa", dm_id), samples(runs_root, "actworld", am_id)
    rows = []  # (sid, scenario, scene, dm, am, coll_dm, coll_am)
    for sid in sorted(a.keys() & b.keys()):
        na, ma, mb = a[sid]["native_id"], a[sid].get("metrics") or {}, b[sid].get("metrics") or {}
        if ma.get("ncap_score") is None or mb.get("ncap_score") is None:
            continue
        rows.append((sid, na["scenario"], str(na["scene"]), float(ma["ncap_score"]), float(mb["ncap_score"]),
                     ma.get("collision_rate"), mb.get("collision_rate")))
    complete = len(a) == expected and len(b) == expected and len(rows) == expected

    by_pair = cr1([(f"{sc}-{sn}", y - x) for _, sc, sn, x, y, _, _ in rows])
    by_scene = cr1([(sn, y - x) for _, _, sn, x, y, _, _ in rows])

    def coll(i):
        v = [r[i] for r in rows if r[i] is not None]
        return sum(v) / len(v) if v else None

    c_dm, c_am = coll(5), coll(6)

    lines = [f"### neuroncap: D+m drivejepa:{dm_id} -> A+m actworld:{am_id}", ""]
    lines.append(f"tools.gate compare: verdict {pair.get('verdict')}, baseline {pair.get('baseline_mean')}, "
                 f"candidate {pair.get('candidate_mean')}, better by {pair.get('diff')}, SE {pair.get('se')}, "
                 f"t {pair.get('t')}, units {pair.get('units')} ({pair.get('unit_name')}), MDE {pair.get('mde')}; "
                 f"notes {pair.get('notes')}; full text in compare_neuroncap.txt")
    lines.append(f"Samples: D+m {len(a)}, A+m {len(b)}, paired {len(rows)} of {expected} expected"
                 f"{'' if complete else ' -- INCOMPLETE'}")
    lines.append(f"Recomputed, clustered on the scenario-scene pair: mean {f(by_pair['mean'])}, SE {f(by_pair['se'])}, "
                 f"t {f(by_pair['t'], 3)}, {by_pair['clusters']} clusters")
    lines.append(f"Clustered on the scene: mean {f(by_scene['mean'])}, SE {f(by_scene['se'])}, "
                 f"t {f(by_scene['t'], 3)}, {by_scene['clusters']} clusters")
    lines.append(f"Collision rate: D+m {f(c_dm, 3)}, A+m {f(c_am, 3)}, A+m - D+m "
                 f"{f(None if c_dm is None or c_am is None else c_am - c_dm, 3)} (lower is better)")

    # 3. Per scenario type.
    lines += ["", "Per scenario type (A+m - D+m, ncap_score; t clustered on the pair within the type):", "",
              "| type | samples | pairs | D+m | A+m | A+m - D+m | t | collision D+m | collision A+m |",
              "|---|---|---|---|---|---|---|---|---|"]
    per_type = {}
    for sc in ("frontal", "side", "stationary"):
        rs = [r for r in rows if r[1] == sc]
        if not rs:
            continue
        st = cr1([(f"{r[1]}-{r[2]}", r[4] - r[3]) for r in rs])
        cd = [r[5] for r in rs if r[5] is not None]
        ca = [r[6] for r in rs if r[6] is not None]
        md, ma_ = sum(r[3] for r in rs) / len(rs), sum(r[4] for r in rs) / len(rs)
        per_type[sc] = {"samples": len(rs), "pairs": st["clusters"], "dm": md, "am": ma_, "diff": st["mean"], "t": st["t"],
                        "coll_dm": sum(cd) / len(cd) if cd else None, "coll_am": sum(ca) / len(ca) if ca else None}
        p = per_type[sc]
        lines.append(f"| {sc} | {len(rs)} | {st['clusters']} | {md:.3f} | {ma_:.3f} | {f(st['mean'], 3)} | {f(st['t'], 2)} | "
                     f"{f(p['coll_dm'], 3)} | {f(p['coll_am'], 3)} |")

    # 4. Sorted per-scene and per-pair differences.
    for name, key in (("scene", lambda r: r[2]), ("scenario-scene pair", lambda r: f"{r[1]}-{r[2]}")):
        g: dict[str, list] = defaultdict(list)
        for r in rows:
            g[key(r)].append(r)
        tab = sorted(((u, sum(r[4] - r[3] for r in v) / len(v), sum(r[3] for r in v) / len(v),
                       sum(r[4] for r in v) / len(v), len(v)) for u, v in g.items()), key=lambda x: x[1])
        lines += ["", f"Per {name}, A+m - D+m, sorted:", "", f"| {name} | samples | D+m | A+m | A+m - D+m |",
                  "|---|---|---|---|---|"]
        lines += [f"| {u} | {n} | {x:.3f} | {y:.3f} | {d:+.3f} |" for u, d, x, y, n in tab]

    # 5. Pick-change rate.
    recs = []
    p = Path(picks)
    if p.is_file():
        recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    changed = sum(1 for r in recs if r.get("final_pick") != r.get("base_pick"))
    accepted = sum(1 for r in recs if r.get("gain_accepted"))
    fed = sum(1 for r in recs if r.get("momentum_fed"))
    rate = 100 * changed / len(recs) if recs else 0.0
    lines += ["", f"actworld pick log ({p.name}; every plan of every attempt): {len(recs)} plans, final pick differs "
              f"from the base pick on {changed} ({rate:.1f} %), gain selector accepted {accepted}, momentum fed {fed}"]

    # 6. The rule.
    m = pair.get("diff") if pair.get("diff") is not None else by_pair["mean"]
    t_pair = pair.get("t") if pair.get("t") is not None else by_pair["t"]
    t_scene = by_scene["t"]
    if not complete:
        rule, why = "INCOMPLETE", f"paired {len(rows)} of {expected} samples (D+m {len(a)}, A+m {len(b)}); the rule is not applied"
    else:
        ok = (m is not None and m >= RULE_MEAN, t_pair is not None and t_pair >= RULE_T,
              t_scene is not None and t_scene >= RULE_T)
        rule = "PASS" if all(ok) else "FAIL"
        why = (f"mean {f(m)} {'>=' if ok[0] else '<'} +{RULE_MEAN}; t (pair clusters, compare) {f(t_pair, 3)} "
               f"{'>=' if ok[1] else '<'} {RULE_T}; t (scene clusters) {f(t_scene, 3)} {'>=' if ok[2] else '<'} {RULE_T}")
    lines += ["", f"**Rule (H21 experiment.toml, 33400ab): {rule}** -- {why}"]

    summary = {"rule": rule, "why": why, "dm_run": dm_id, "am_run": am_id, "complete": complete,
               "n_dm": len(a), "n_am": len(b), "paired": len(rows), "mean": m, "t_pair": t_pair, "t_scene": t_scene,
               "se_pair": by_pair["se"], "se_scene": by_scene["se"], "dm_mean": pair.get("baseline_mean"),
               "am_mean": pair.get("candidate_mean"), "compare_verdict": pair.get("verdict"),
               "coll_dm": c_dm, "coll_am": c_am, "per_type": per_type, "picks": len(recs), "pick_changed": changed,
               "pick_change_pct": rate, "gain_accepted": accepted, "momentum_fed": fed}
    (out / "analysis_neuroncap.json").write_text(json.dumps(summary, indent=1))
    (out / "analysis_neuroncap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"RULE: {rule}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""H21's interaction: does momentum change what the reranker does? (A+m - D+m) - (A - D).

For one benchmark, four paddock runs on the same samples -- D+m (drivejepa,
momentum on), D (momentum off), A+m (actworld, momentum on), A (momentum off)
-- are joined on `sample_id`. Each shared sample gives

    d = sign * ((A+m - D+m) - (A - D))

on the benchmark's primary metric (or --metric), signed so that positive means
the reranker gains more with momentum than without. The mean of d is clustered
on the benchmark's independent unit exactly as paddock's gate clusters a pair
(scene, neuroNCAP scenario pair, route, NAVSIM log): CR1 variance from per-unit
residual sums, t on units - 1 degrees of freedom, the same t table and MDE.

Nothing is restated: run loading, the per-sample value, the units (with
NAVSIM's log map from the four runs' plan dumps), the metric's direction, the t
table and the MDE are paddock's own (`tools.gate`, `paddock.metrics`). Run it
from a paddock checkout, where `tools` imports:

    cd <paddock checkout>
    python <this file> --bench neuroncap \
        --dm drivejepa:<run> --d drivejepa:<run> --am actworld:<run> --a actworld:<run> \
        [--runs-root {runs}] [--metric ncap_score] [--json out.json]

The four pair differences (D+m->A+m, D->A, D->D+m, A->A+m) are the gate's own
`check` on experiments/H21_actworld/gate.toml; this script adds only the term
that no single pair can give.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ARMS = ("dm", "d", "am", "a")


def interaction(bench: str, specs: dict[str, str], runs_root: Path, metric: str | None = None) -> dict:
    from paddock.results.report import lower_is_better
    from tools.gate import MIN_UNITS, UNIT, _nid, _value, load_run, mde, navsim_log_map, t_crit

    runs = {arm: load_run(bench, specs[arm], runs_root) for arm in ARMS}
    missing = [arm for arm, run in runs.items() if not run.samples]
    if missing:
        raise SystemExit(f"no per-sample records on this site for: {missing}")
    metric = metric or runs["dm"].metrics.get("primary_metric")
    sign = -1.0 if lower_is_better(metric) else 1.0
    if bench in ("navsim", "navsim_v1"):
        logs = navsim_log_map(list(runs.values()), runs_root)

        def unit_of(s):
            return logs.get(_nid(s).get("token", ""))
    else:
        unit_of = UNIT.get(bench) or (lambda s: s.get("sample_id"))

    by_arm = {arm: {s["sample_id"]: s for s in run.samples} for arm, run in runs.items()}
    shared = sorted(set.intersection(*(set(v) for v in by_arm.values())))
    by_unit: dict[str, list[float]] = {}
    no_value = no_unit = 0
    for sid in shared:
        v = {arm: _value(by_arm[arm][sid], metric) for arm in ARMS}
        if any(x is None for x in v.values()):
            no_value += 1
            continue
        unit = unit_of(by_arm["dm"][sid])
        if unit is None:
            no_unit += 1
            unit = sid
        d = sign * ((v["am"] - v["dm"]) - (v["a"] - v["d"]))
        by_unit.setdefault(str(unit), []).append(d)

    n = sum(len(v) for v in by_unit.values())
    out = {
        "bench": bench,
        "metric": metric,
        "runs": specs,
        "shared_samples": len(shared),
        "matched": n,
        "left_out_no_value": no_value,
        "no_unit": no_unit,
        "units": len(by_unit),
        "interaction": None,
        "se": None,
        "t": None,
        "df": None,
        "t_crit": None,
        "mde": None,
        "verdict": None,
    }
    if n == 0:
        out["verdict"] = "NO RECORDS"
        return out
    mean = sum(sum(v) for v in by_unit.values()) / n
    out["interaction"] = mean
    g = len(by_unit)
    if g < MIN_UNITS:
        out["verdict"] = "TOO FEW UNITS"
        return out
    resid = [sum(v) - len(v) * mean for v in by_unit.values()]
    se = math.sqrt(g / (g - 1) * sum(e * e for e in resid) / (n * n))
    df = g - 1
    crit = t_crit(df)
    out.update(se=se, df=df, t_crit=crit, mde=mde(se, df))
    if se > 0:
        out["t"] = mean / se
        out["verdict"] = "POSITIVE" if out["t"] >= crit else "NEGATIVE" if out["t"] <= -crit else "NONE DETECTED"
    else:
        out["verdict"] = "NONE DETECTED" if abs(mean) < 1e-12 else ("POSITIVE" if mean > 0 else "NEGATIVE")
    if no_unit:
        out["verdict"] = "NO UNIT"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench", required=True)
    for arm, label in zip(ARMS, ("D+m", "D", "A+m", "A")):
        parser.add_argument(f"--{arm}", required=True, help=f"{label} run as model:run_id")
    parser.add_argument("--runs-root", type=Path, default=None, help="default: the site's [roots] runs")
    parser.add_argument("--metric", default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    runs_root = args.runs_root
    if runs_root is None:
        from paddock.config import SiteConfig

        runs_root = Path(SiteConfig.load().runs)
    result = interaction(args.bench, {arm: getattr(args, arm) for arm in ARMS}, runs_root, args.metric)
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()

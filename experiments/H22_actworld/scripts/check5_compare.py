"""Check 5 / H21.r1: paddock's navtest run against the authors' run_navtest.sh, and why they differ.

Three score CSVs over full navtest, each read with paddock's own NAVSIM parser
(`paddock.results.ingest.navsim.parse_scores`; EPDMS = the mean of the
per-token `score` column, as paddock reports it):

    P   paddock's plans, scored by paddock's scorer (Drive-JEPA's devkit, run_pdm_score_sequential)
    U   upstream's plans (run_navtest.sh via the wrapper), scored by ActWorld's devkit (run_pdm_score)
    R   upstream's plans, scored by paddock's scorer (paddock_replay)

and the two plan dumps (paddock's trajectories.jsonl, the wrapper's). On the
tokens all three scored:

    U - P  = (R - P)   the model's share: different plans, one scorer
           + (U - R)   the devkit's share: the same plans, two scorers
                       (ActWorld's #151 human-filter fix, and run_pdm_score
                       against run_pdm_score_sequential)

Each share is also given per sub-score, and the plans are compared token by
token (max waypoint xy gap). Run from a paddock checkout (it imports paddock):

    python check5_compare.py --paddock-run {runs}/navsim/actworld/<run id> \
        --upstream-csv <navsim exp>/actworld_navtest_release/<uid>/<time>.csv \
        --upstream-plans <wrapper dump dir> --replay-csv <replay output dir>/<time>.csv \
        --out {runs}/h21/check5_compare.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def scores(csv_path: Path) -> tuple[dict[str, dict[str, float]], dict, list[str]]:
    from paddock.results.ingest.navsim import EPDMS, parse_scores

    samples, aggregates, failed = parse_scores(csv_path, vocabulary=EPDMS)
    return {s["native_id"]["token"]: s["metrics"] for s in samples}, aggregates, failed


def plan_dump(directory: Path, key: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for path in sorted(directory.rglob("trajectories.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                out[str(record["token"])] = np.asarray(record[key], dtype=np.float64)
    return out


def mean_of(table: dict[str, dict[str, float]], tokens: list[str], metric: str) -> float | None:
    values = [table[t][metric] for t in tokens if metric in table[t]]
    return float(np.mean(values)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paddock-run", type=Path, required=True)
    parser.add_argument("--paddock-csv", type=Path, default=None, help="default: <paddock-run>/scores.csv")
    parser.add_argument("--upstream-csv", type=Path, required=True)
    parser.add_argument("--upstream-plans", type=Path, required=True)
    parser.add_argument("--replay-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from paddock.results.ingest.navsim import EPDMS

    tables, report = {}, {"runs": {}}
    for name, path in (
        ("P", args.paddock_csv or args.paddock_run / "scores.csv"),
        ("U", args.upstream_csv),
        ("R", args.replay_csv),
    ):
        table, aggregates, failed = scores(path)
        tables[name] = table
        report["runs"][name] = {
            "csv": path.name,
            "scored": len(table),
            "failed": len(failed),
            "epdms_mean_of_scores": float(np.mean([m["epdms"] for m in table.values() if "epdms" in m])),
            "csv_aggregate_rows": {k: v.get("score") for k, v in aggregates.items()},
        }

    shared = sorted(set(tables["P"]) & set(tables["U"]) & set(tables["R"]))
    metrics = ["epdms", *EPDMS.sub_metrics]
    on_shared = {name: {m: mean_of(tables[name], shared, m) for m in metrics} for name in tables}
    report["shared_tokens"] = len(shared)
    report["on_shared"] = on_shared

    def share(a: str, b: str) -> dict[str, float | None]:
        return {
            m: (None if on_shared[a][m] is None or on_shared[b][m] is None else on_shared[a][m] - on_shared[b][m])
            for m in metrics
        }

    report["gap_U_minus_P"] = share("U", "P")
    report["model_share_R_minus_P"] = share("R", "P")
    report["devkit_share_U_minus_R"] = share("U", "R")
    per_token = np.array([tables["U"][t]["epdms"] - tables["R"][t]["epdms"] for t in shared])
    report["devkit_tokens_changed"] = int((np.abs(per_token) > 1e-9).sum())

    paddock_plans = plan_dump(args.paddock_run, "navsim_poses")
    upstream_plans = plan_dump(args.upstream_plans, "navsim_poses")
    both = sorted(set(paddock_plans) & set(upstream_plans))
    gaps = np.array(
        [np.linalg.norm(paddock_plans[t][:, :2] - upstream_plans[t][:, :2], axis=1).max() for t in both]
    )
    report["plans"] = {
        "paddock": len(paddock_plans),
        "upstream": len(upstream_plans),
        "compared": len(both),
        "within_1mm": int((gaps <= 1e-3).sum()),
        "within_1cm": int((gaps <= 1e-2).sum()),
        "max_xy_gap_m": float(gaps.max()) if len(gaps) else None,
        "mean_of_max_xy_gap_m": float(gaps.mean()) if len(gaps) else None,
        "tokens_over_10cm": int((gaps > 0.1).sum()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

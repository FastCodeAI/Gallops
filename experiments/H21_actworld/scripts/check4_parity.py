"""Check 4: with the reranker off, does actworld drive exactly what drivejepa drives?

Reads the plan dumps (``trajectories.jsonl``) of two paddock NAVSIM v2 runs on
the same navtest scenarios -- ``actworld`` with ``ACTWORLD_RERANK=off`` and
``drivejepa``, momentum off for both -- and compares them token by token: the
token sets must be equal, and every model waypoint (x, y, heading) must match.
Reports the largest absolute difference per coordinate and the number of
tokens whose plans are bit-identical.

With the node's pick logs (ACTWORLD_PICK_LOG) it also reports, per arm, what was
driven: with the reranker off, that every plan is an original proposal (final
pick = base pick, refinement 0 m); with the reranker on (same tokens, same
momentum), how often the final pick differs from the base pick and how far the
driven, refined plan is from its original Drive-JEPA proposal (max and mean of
each plan's waypoint xy distance). Pick-log lines are joined to tokens through
the trajectory the plan dump recorded for each token.

Pure Python + numpy; no GPU. As run on the training site:

    python check4_parity.py \
        --actworld {runs}/navsim/actworld/<rerank-off run id> \
        --drivejepa {runs}/navsim/drivejepa/<run id> \
        --picks-off <rerank-off pick log> \
        --actworld-on {runs}/navsim/actworld/<rerank-on run id> --picks-on <rerank-on pick log> \
        --out {runs}/h21/check4_parity.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def plans(run_dir: Path) -> dict[str, np.ndarray]:
    """token -> the last dumped plan for it (a retried token keeps its last plan)."""
    out: dict[str, np.ndarray] = {}
    for dump in sorted(run_dir.rglob("trajectories.jsonl")):
        for line in dump.read_text().splitlines():
            record = json.loads(line)
            out[str(record["token"])] = np.asarray(record["model_waypoints"], dtype=np.float64)
    if not out:
        raise SystemExit(f"no trajectories.jsonl under {run_dir}")
    return out


def picks_by_token(run_dir: Path, log: Path) -> dict[str, dict]:
    """token -> the pick-log line whose trajectory is that token's dumped plan.

    Matched by nearest plan: the dump rounds to 4 decimals and the log to 4 from
    float32, so equal plans can differ by a rounding step. A match must be within
    1 mm everywhere and unique; anything else is left unjoined and counted.
    """
    records = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    logged = np.stack([np.asarray(r["trajectory"], dtype=np.float64) for r in records])
    out = {}
    for token, plan in plans(run_dir).items():
        gap = np.abs(logged - plan[None]).reshape(len(records), -1).max(axis=1)
        close = np.flatnonzero(gap <= 1e-3)
        if len(close) >= 1 and all(np.array_equal(logged[close[0]], logged[i]) for i in close):
            out[token] = records[int(close[0])]
    return out


def pick_summary(records: dict[str, dict]) -> dict:
    if not records:
        return {"joined": 0}
    rows = list(records.values())
    mx = np.array([r["refinement_max_m"] for r in rows])
    mean = np.array([r["refinement_mean_m"] for r in rows])
    return {
        "joined": len(rows),
        "final_differs_from_base": int(sum(r["final_pick"] != r["base_pick"] for r in rows)),
        "reranked_differs_from_base": int(sum(r["reranked_pick"] != r["base_pick"] for r in rows)),
        "gain_accepted": int(sum(bool(r.get("gain_accepted")) for r in rows)),
        "variant_counts": {str(k): int(v) for k, v in zip(*np.unique([str(r.get("variant")) for r in rows], return_counts=True))},
        "refinement_max_m": {"max": float(mx.max()), "mean": float(mx.mean()), "median": float(np.median(mx))},
        "refinement_mean_m": {"max": float(mean.max()), "mean": float(mean.mean())},
        "plans_moved_by_refinement": int((mx > 0).sum()),
        "momentum_fed": int(sum(bool(r.get("momentum_fed")) for r in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--actworld", type=Path, required=True)
    parser.add_argument("--drivejepa", type=Path, required=True)
    parser.add_argument("--picks-off", type=Path, default=None)
    parser.add_argument("--actworld-on", type=Path, default=None)
    parser.add_argument("--picks-on", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    a, d = plans(args.actworld), plans(args.drivejepa)
    common = sorted(set(a) & set(d))
    shapes = [t for t in common if a[t].shape != d[t].shape]
    diffs = {t: np.abs(a[t] - d[t]) for t in common if a[t].shape == d[t].shape}
    per_coord = np.max(np.stack([v.max(axis=0) for v in diffs.values()]), axis=0) if diffs else None
    xy = max((float(np.linalg.norm(v[:, :2], axis=1).max()) for v in diffs.values()), default=None)
    report = {
        "actworld_run": args.actworld.name,
        "drivejepa_run": args.drivejepa.name,
        "tokens_actworld": len(a),
        "tokens_drivejepa": len(d),
        "tokens_compared": len(common),
        "only_actworld": sorted(set(a) - set(d)),
        "only_drivejepa": sorted(set(d) - set(a)),
        "shape_mismatch": shapes,
        "bit_identical": sum(1 for v in diffs.values() if not v.any()),
        "max_abs_diff_per_coord": None if per_coord is None else [float(x) for x in per_coord],
        "max_waypoint_xy_diff_m": xy,
        "worst_tokens": sorted(diffs, key=lambda t: -float(diffs[t].max()))[:5],
    }
    report["parity"] = (
        not report["only_actworld"]
        and not report["only_drivejepa"]
        and not shapes
        and report["bit_identical"] == len(common)
    )
    if args.picks_off:
        off = picks_by_token(args.actworld, args.picks_off)
        report["rerank_off"] = pick_summary(off)
        report["rerank_off"]["log_lines"] = len(args.picks_off.read_text().splitlines())
        report["rerank_off"]["drives_original_proposals"] = bool(off) and all(
            r["final_pick"] == r["base_pick"] and r["refinement_max_m"] == 0.0 for r in off.values()
        )
    if args.actworld_on and args.picks_on:
        on = picks_by_token(args.actworld_on, args.picks_on)
        report["rerank_on"] = pick_summary(on)
        report["rerank_on"]["log_lines"] = len(args.picks_on.read_text().splitlines())
        report["rerank_on"]["tokens_in_run"] = len(plans(args.actworld_on))
        report["rerank_on"]["same_tokens_as_parity"] = set(plans(args.actworld_on)) == set(a)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Momentum-on parity: with the reranker off and momentum on, does actworld drive what drivejepa drives?

Check 4 compared the two models with momentum off, where every NAVSIM sample
starts fresh. This one runs both as declared (momentum on) where momentum is
actually fed a previous plan:

* **Streamed navtest** (PADDOCK_NAVSIM_STREAMED=1) on three logs, where each
  log's samples reach one node in time order. Plans are compared token by token
  from the plan dumps (`trajectories.jsonl`), as check 4 does.
* **One neuroNCAP episode** (closed loop). The ego moves on the plans, so one
  differing plan changes every later frame. Plans (`trajectories.json`) and ego
  poses (`ego_poses.json`) are compared tick by tick, keyed on the timestamp.

With actworld's pick log (ACTWORLD_PICK_LOG) it also checks that every
actworld plan was an original proposal (final pick = base pick, refinement
0 m), and counts how many plans momentum was fed for. Without that count,
"momentum on" could silently be momentum never fed.

Pure Python + numpy; no GPU. As run on the training site:

    python momentum_parity.py \
        --navsim-drivejepa {runs}/navsim/drivejepa/<run> --navsim-actworld {runs}/navsim/actworld/<run> \
        --ncap-drivejepa {runs}/neuroncap/drivejepa/<run> --ncap-actworld {runs}/neuroncap/actworld/<run> \
        --picks <actworld pick log> --out {runs}/h21/momentum_parity.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check4_parity import plans  # noqa: E402


def compare(a: dict[str, np.ndarray], d: dict[str, np.ndarray]) -> dict:
    """Key-by-key comparison of two {key: array} maps (same keys, same shapes, equal bits)."""
    common = sorted(set(a) & set(d))
    same_shape = [k for k in common if a[k].shape == d[k].shape]
    gaps = {k: float(np.abs(a[k] - d[k]).max()) if a[k].size else 0.0 for k in same_shape}
    out = {
        "keys_actworld": len(a),
        "keys_drivejepa": len(d),
        "compared": len(common),
        "only_actworld": len(set(a) - set(d)),
        "only_drivejepa": len(set(d) - set(a)),
        "shape_mismatch": len(common) - len(same_shape),
        "bit_identical": sum(1 for v in gaps.values() if v == 0.0),
        "max_abs_diff": max(gaps.values(), default=None),
        "first_differing": next((k for k in common if gaps.get(k, 1.0) != 0.0), None),
    }
    out["parity"] = (
        out["compared"] > 0
        and not out["only_actworld"]
        and not out["only_drivejepa"]
        and not out["shape_mismatch"]
        and out["bit_identical"] == len(common)
    )
    return out


def episodes(run_dir: Path, name: str) -> dict[str, np.ndarray]:
    """{episode/timestamp: array} from every episode folder's *name* (trajectories.json or ego_poses.json)."""
    out: dict[str, np.ndarray] = {}
    for path in sorted(run_dir.glob(f"*/{name}")):
        for stamp, value in json.loads(path.read_text()).items():
            out[f"{path.parent.name}/{stamp}"] = np.asarray(value, dtype=np.float64)
    if not out:
        raise SystemExit(f"no */{name} under {run_dir}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--navsim-drivejepa", type=Path, required=True)
    parser.add_argument("--navsim-actworld", type=Path, required=True)
    parser.add_argument("--ncap-drivejepa", type=Path, required=True)
    parser.add_argument("--ncap-actworld", type=Path, required=True)
    parser.add_argument("--picks", type=Path, default=None, help="actworld's pick log (both benchmarks)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "navsim_streamed": compare(plans(args.navsim_actworld), plans(args.navsim_drivejepa)),
        "neuroncap_plans": compare(
            episodes(args.ncap_actworld, "trajectories.json"), episodes(args.ncap_drivejepa, "trajectories.json")
        ),
        "neuroncap_ego_poses": compare(
            episodes(args.ncap_actworld, "ego_poses.json"), episodes(args.ncap_drivejepa, "ego_poses.json")
        ),
    }
    if args.picks:
        rows = [json.loads(line) for line in args.picks.read_text().splitlines() if line.strip()]
        report["actworld_picks"] = {
            "lines": len(rows),
            "momentum_fed": sum(bool(r.get("momentum_fed")) for r in rows),
            "rerank_off": all(r.get("rerank") == "off" for r in rows),
            "final_is_base": sum(r["final_pick"] == r["base_pick"] for r in rows),
            "refinement_zero": sum(r.get("refinement_max_m", 0.0) == 0.0 for r in rows),
        }
    report["parity"] = all(report[k]["parity"] for k in ("navsim_streamed", "neuroncap_plans", "neuroncap_ego_poses"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

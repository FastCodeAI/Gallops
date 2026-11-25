"""Check 4: with the reranker off, does actworld drive exactly what drivejepa drives?

Reads the plan dumps (``trajectories.jsonl``) of two paddock NAVSIM v2 runs on
the same navtest scenarios -- ``actworld`` with ``ACTWORLD_RERANK=off`` and
``drivejepa``, momentum off for both -- and compares them token by token: the
token sets must be equal, and every model waypoint (x, y, heading) must match.
Reports the largest absolute difference per coordinate and the number of
tokens whose plans are bit-identical.

Pure Python + numpy; no GPU. As run on the training site:

    python check4_parity.py \
        --actworld {runs}/navsim/actworld/<run id> \
        --drivejepa {runs}/navsim/drivejepa/<run id> \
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--actworld", type=Path, required=True)
    parser.add_argument("--drivejepa", type=Path, required=True)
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""AlpaSim's paired noise, measured from per-scene scores already in this repository.

    python experiments/H24_report_split/scripts/alpasim_noise.py [--out <json>]

H02 put the 10-clip AlpaSim MDE at about 0.23, argued from PR #93's swings, never
measured. H20 and H17 drove several checkpoints over the same scenes, one rollout each,
and AlpaSim repeats a drive bit for bit (H20's wiring proof; H17's image checks), so the
difference between two checkpoints on one scene carries no seed noise: its spread across
scenes is all the noise a paired gate sees. This reads those committed tables, nothing
else, and prints for each pair the spread of the per-scene difference, the MDE at 10, 30
and 50 scenes, and the scenes needed to see a given gain.

MDE = (z_0.975 + z_0.80) * sd / sqrt(n): two-sided 5%, 80% power, H02's standard. Scores
pile up at 0 and 1, so the normal approximation is rough below about 20 scenes; the
numbers size a test, they do not grade one.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
Z = 1.959964 + 0.841621  # two-sided 5%, 80% power
GAINS = (0.03, 0.05, 0.07, 0.10)


def h20_table() -> dict[str, dict[str, float]]:
    """scene -> {p06, armA, armB} from H20's 30-scene table (REPORT.md, the final table)."""
    text = (EXP / "H20_motion_history/06_closed_loop_30_scenes/REPORT.md").read_text()
    out: dict[str, dict[str, float]] = {}
    row = re.compile(
        r"^\| *\d+ \| ([0-9a-f]{8}) \| \d+ \| ([0-9.]+) \| ([0-9.]+) \| [^|]+\| ([0-9.]+) \|", re.M
    )
    for scene, p06, a, b in row.findall(text):
        out[scene] = {
            "H20 start (later Physical AI AV retrain, unregistered)": float(p06),
            "H20.r1 history shown": float(a),
            "H20.r2 history hidden": float(b),
        }
    assert len(out) == 30, len(out)
    return out


def h17_tables() -> dict[str, dict[str, float]]:
    """scene -> model -> score from H17's three closed-loop tables (12, 18 and 20 scenes)."""
    base = EXP / "H17_generator_scorer_memory"
    cols = {
        "09_closed_loop_12_scenes/tables/cl12_table.csv": {
            "score_carry": "H17 memory carried",
            "score_reset": "H17 memory reset",
            "score_018bp06": "H20 start (later Physical AI AV retrain, unregistered)",
            "score_017": "GC05.run2 (Physical AI AV retrain)",
        },
        "10_closed_loop_18_new_scenes/tables/cl18_table.csv": {
            "score_carry": "H17 memory carried",
            "score_018bp06": "H20 start (later Physical AI AV retrain, unregistered)",
            "score_017": "GC05.run2 (Physical AI AV retrain)",
        },
        "12_closed_loop_20_more_scenes/tables/cl20_table.csv": {
            "score_carry": "H17 memory carried",
            "score_018b": "H20 start (later Physical AI AV retrain, unregistered)",
        },
    }
    out: dict[str, dict[str, float]] = {}
    for rel, names in cols.items():
        for r in csv.DictReader((base / rel).open()):
            for col, model in names.items():
                out.setdefault(r["scene"], {})[model] = float(r[col])
    return out


def stats(diffs: list[float]) -> dict:
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    return {
        "n": n,
        "mean_diff": round(mean, 4),
        "sd_diff": round(sd, 4),
        "scenes_that_differ": sum(abs(d) > 1e-9 for d in diffs),
        "mde": {k: round(Z * sd / math.sqrt(k), 3) for k in (10, 30, 50, 100)},
        "scenes_needed": {f"{g:.2f}": math.ceil((Z * sd / g) ** 2) for g in GAINS},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    h20, h17 = h20_table(), h17_tables()
    # The same checkpoint, driven twice by two experiments: AlpaSim's repeatability.
    shared = sorted(
        set(h20)
        & {s for s, m in h17.items() if "H20 start (later Physical AI AV retrain, unregistered)" in m}
    )
    repeat = [
        h20[s]["H20 start (later Physical AI AV retrain, unregistered)"]
        - h17[s]["H20 start (later Physical AI AV retrain, unregistered)"]
        for s in shared
    ]

    scores: dict[str, dict[str, float]] = {}
    for src in (h20, h17):
        for s, m in src.items():
            scores.setdefault(s, {}).update(m)
    models = sorted({m for v in scores.values() for m in v})
    pairs = {}
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            d = [v[b] - v[a] for v in scores.values() if a in v and b in v]
            if len(d) >= 10:
                pairs[f"{b} - {a}"] = stats(d)

    # Pooled over every pair, weighted by degrees of freedom: one number to size with.
    dof = sum(p["n"] - 1 for p in pairs.values())
    pooled_sd = math.sqrt(sum((p["n"] - 1) * p["sd_diff"] ** 2 for p in pairs.values()) / dof)
    result = {
        "repeatability": {
            "model": "H20 start (later Physical AI AV retrain, unregistered)",
            "scenes_driven_twice": len(shared),
            "max_abs_difference": max(abs(x) for x in repeat),
        },
        "pairs": pairs,
        "pooled": {
            "sd_diff": round(pooled_sd, 4),
            "mde": {k: round(Z * pooled_sd / math.sqrt(k), 3) for k in (10, 30, 50, 100, 200)},
            "scenes_needed": {f"{g:.2f}": math.ceil((Z * pooled_sd / g) ** 2) for g in GAINS},
        },
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

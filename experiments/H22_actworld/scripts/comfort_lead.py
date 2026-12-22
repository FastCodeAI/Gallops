"""Test 1 (comfort lead), as far as it can run without the authors' predictions.

The test asked for: score the authors' published NAVSIM v2 navtest predictions
(the set that scores 91.59 with the #151 fix) against our r1 plans, term by
term, and give each term's share of the gap. The authors did not publish those
predictions or their per-scene CSV, so that comparison cannot be made. This
script does the part that only needs our side: from r1's upstream CSV (scored
by ActWorld's own run_navtest.sh), how far each EPDMS term alone would have to
move to close the gap to 91.59, and what Drive-JEPA's streamed shift in EC and
EP (paddock docs, navsim.md) would give.

Per-scene score = NC*DAC*DDC*TLC * (5 EP + 5 TTC + 2 LK + 2 HC + 2 EC) / W,
with W = 16, or 14 where EC is undefined; this reproduces the CSV's score
column. The mean is linear in each weighted term, so "term at value v" adds the
same shift to every scene where the term is defined (uncapped).

    python comfort_lead.py --csv <r1 upstream CSV> --out comfort_lead.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MULT = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance"]
WEIGHTS = {"ego_progress": 5, "time_to_collision_within_bound": 5, "lane_keeping": 2, "history_comfort": 2,
           "two_frame_extended_comfort": 2}
TARGET = 0.9159
DJ_STREAMED_SHIFT = {"two_frame_extended_comfort": 0.7836 - 0.4774, "ego_progress": 0.8817 - 0.8889}


def score(df: pd.DataFrame) -> np.ndarray:
    mult = df[MULT].prod(axis=1).to_numpy()
    num = sum(w * df[k].fillna(0.0).to_numpy() for k, w in WEIGHTS.items())
    den = 14.0 + 2.0 * df["two_frame_extended_comfort"].notna().to_numpy()
    return mult * num / den


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    raw = pd.read_csv(a.csv)
    df = raw[raw["token"].astype(str).str.fullmatch(r"[0-9a-f]{16}")].copy()
    for c in MULT + list(WEIGHTS):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    s = score(df)
    base = float(s.mean())
    gap = TARGET - base
    mult = df[MULT].prod(axis=1).to_numpy()
    den = 14.0 + 2.0 * df["two_frame_extended_comfort"].notna().to_numpy()
    out = {"scenes": len(df), "csv_score_mean": float(df["score"].astype(float).mean()),
           "recomputed_mean": base, "max_abs_recompute_diff": float(np.abs(s - df["score"].astype(float)).max()),
           "target": TARGET, "gap": gap, "weighted_terms": {}, "multiplicative_terms": {}}
    for k, w in WEIGHTS.items():
        defined = df[k].notna().to_numpy()
        slope = float((mult * w / den * defined).sum() / len(df))  # d(mean score) / d(term shift)
        cur = float(df[k].mean())
        need = cur + gap / slope
        out["weighted_terms"][k] = {
            "mean": cur, "defined_on": int(defined.sum()), "score_per_0.1": 0.1 * slope,
            "value_needed_alone": need, "can_close_alone": need <= 1.0,
            "max_gain_at_1": slope * (1.0 - cur), "share_of_gap_at_1": slope * (1.0 - cur) / gap,
        }
    for k in MULT:
        d2 = df.copy()
        d2[k] = 1.0
        g = float(score(d2).mean()) - base
        out["multiplicative_terms"][k] = {"mean": float(df[k].mean()), "max_gain_at_1": g, "share_of_gap_at_1": g / gap}
    shift = sum(out["weighted_terms"][k]["score_per_0.1"] * 10 * v for k, v in DJ_STREAMED_SHIFT.items())
    out["drivejepa_streamed_shift"] = {"applied": DJ_STREAMED_SHIFT, "score": base + shift, "share_of_gap": shift / gap}
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

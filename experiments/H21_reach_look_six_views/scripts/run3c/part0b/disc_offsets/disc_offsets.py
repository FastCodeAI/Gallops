"""Run 3C Part 0b items 2 and 5 (CPU, small; reads Part 0's saved results only).

Item 2, reach-disc chart. Hit records: Part 0 item 7 (paddock-data/run3c/part0/reach/{nav,lead}_{pool,plan}.pkl; every true hit,
the agent hit at first counted contact, recomputed flags = stored on every row). Disc of step t (t = 0.5 .. 4 s) is centred on the
path's own (rear-axle) waypoint of that step, radius r(t) = r0 + v_max * t. A hit agent is covered if its box centre at time 0 is
inside the disc of its first-contact step: d_waypoint <= r(step * 0.5). Movers: speed at time 0 > 0.5 m/s (Part 0's rule).
Sample points per waypoint S(t) = max(8, round(S_4s * r(t) / r(4 s))). Starting layout (fixed rings covering the unit disc, the spec
says rings; the exact layout is a KNOB): K = max(1, round(sqrt(S / pi))) rings at radius fractions (k - 0.5) / K, points per ring in
proportion to 2k - 1 (largest remainder), evenly spaced in angle, every other ring turned by half a step. Gap = mean distance from
each starting point to its nearest neighbour, at 4 s, in metres (= r(4 s) x the unit-disc value).
Item 5, calibration offsets per fact pooled over steps 1-8, from Part 0 item 3 (paddock-data/run3c/part0/stats/item3.json):
pi_test = sum of failing proposal cells / sum of known cells (exact counts); pi_draw = known-cell-weighted mean of the per-step
shares (Run 3B's scene-weighted shares, Part 0's default; unweighted beside it). offset = logit(pi_draw) - logit(pi_test).
Comfort excluded (computed in Run 3C).
-> paddock-data/run3c/part0b/disc_offsets/{disc.json, offsets.json}"""
import json
import math
import os
import pickle

import numpy as np

P0 = "{data.paddock_data}/run3c/part0"
OUT = "{data.paddock_data}/run3c/part0b/disc_offsets"
R0 = (0.0, 2.0, 3.0, 5.0)
VMAX = (10.0, 12.0, 15.0, 18.0, 20.0, 22.0)
S4 = (16, 32, 64)
SETS = {"navsim": {"pool": "nav_pool", "planner": "nav_plan"}, "lead": {"pool": "lead_pool", "planner": "lead_plan"}}


def ring_layout(S):
    K = max(1, int(round(math.sqrt(S / math.pi))))
    w = np.array([2 * k - 1 for k in range(1, K + 1)], float)
    exact = S * w / w.sum()
    n = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - n))[: S - n.sum()]:
        n[i] += 1
    pts = []
    for k in range(K):
        rho = (k + 0.5) / K
        m = max(1, n[k])
        off = (np.pi / m) * (k % 2)
        th = off + 2 * np.pi * np.arange(m) / m
        pts.append(np.stack([rho * np.cos(th), rho * np.sin(th)], -1))
    return np.concatenate(pts)[:S], [int(x) for x in n]


def nn_gap(P):
    d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min(1).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    unit = {}
    for S in S4:
        P, n = ring_layout(S)
        unit[S] = dict(gap_unit=nn_gap(P), rings=n)
    disc = dict(r0=R0, vmax=VMAX, s4=S4, layout={str(k): v for k, v in unit.items()}, data={})
    for ds, sets in SETS.items():
        for st, fn in sets.items():
            hits = pickle.load(open(f"{P0}/reach/{fn}.pkl", "rb"))["hits"]
            hits = [h for h in hits if h["src"] in ("pool", "planner")]   # the expert's 1 / 3 hits left out (Part 0)
            step = np.array([h["step"] for h in hits])
            dwp = np.array([h["d_waypoint"] for h in hits])
            mov = np.array([h["v_agent0"] > 0.5 for h in hits])
            for pop, m in (("all", np.ones(len(hits), bool)), ("movers", mov)):
                key = f"{ds}|{st}|{pop}"
                rows = []
                for r0 in R0:
                    for v in VMAX:
                        r = r0 + v * step[m] * 0.5
                        cov = dwp[m] <= r
                        per = []
                        for s in range(1, 9):
                            k = step[m] == s
                            per.append([int(k.sum()), float(cov[k].mean()) if k.any() else None])
                        r4 = r0 + v * 4.0
                        gaps = {}
                        for S in S4:
                            st_pts = [max(8, int(round(S * (r0 + v * 0.5 * s) / r4))) for s in range(1, 9)]
                            gaps[str(S)] = dict(gap4=unit[S]["gap_unit"] * r4, points_per_step=st_pts, points_total=sum(st_pts))
                        rows.append(dict(r0=r0, vmax=v, r4=r4, coverage=float(cov.mean()) if len(cov) else None, n=int(m.sum()),
                                         per_step=per, gaps=gaps))
                disc["data"][key] = rows
                print(key, int(m.sum()), "hits", flush=True)
    json.dump(disc, open(f"{OUT}/disc.json", "w"))

    d3 = json.load(open(f"{P0}/stats/item3.json"))
    off = {}
    for ds in ("navsim", "lead"):
        for f, v in d3[ds]["facts"].items():
            if f == "comfort":
                continue
            kc = np.array(v["draw_known_cells"], float)
            pdw = float((np.array(v["pi_draw_weighted"]) * kc).sum() / kc.sum())
            pdu = float((np.array(v["pi_draw"]) * kc).sum() / kc.sum())
            fail, known = float(np.sum(v["test_fail_cells"])), float(np.sum(v["test_known_cells"]))
            pt = fail / known
            lg = lambda p: math.log(p / (1 - p))  # noqa: E731
            off[f"{ds}|{f}"] = dict(pi_draw=pdw, pi_draw_unweighted=pdu, pi_test=pt, test_fail_cells=int(fail),
                                    test_known_cells=int(known), draw_known_cells=int(kc.sum()),
                                    offset=lg(pdw) - lg(pt) if 0 < pt < 1 else None,
                                    offset_unweighted=lg(pdu) - lg(pt) if 0 < pt < 1 else None)
            print(ds, f, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in off[f"{ds}|{f}"].items()}, flush=True)
    json.dump(off, open(f"{OUT}/offsets.json", "w"), indent=1)


if __name__ == "__main__":
    main()

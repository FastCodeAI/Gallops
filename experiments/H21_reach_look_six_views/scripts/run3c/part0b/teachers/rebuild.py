"""Run 3C Part 0b item 3: teacher rebuild with a minimum spacing, both datasets, every training scene of Run 3B's packs.

Clean pool path = Run 3B's LEAD teacher rule (run3b/data/build_pack.py:48 CLEAN, :69-85 teachers): pool rows (pack rows >= 1)
with no step failing hit, off road, red light (== 1; unknown colour -1 does not fail), stop sign, left the route. Wrong way and
comfort are not in it. Applied unchanged to NAVSIM (its red has unknown colour -1 more often; comfort_step is NAVSIM-only and is
not in the rule either).
Score = T4 on true facts, pack a - 0.108 b. Order = build_pack's: highest score first, ties by mean xy L2 to the expert
(np.lexsort((dist, -round(s, 9)))). Greedy: take candidates in that order, keep one if its mean xy L2 (8 waypoints) to every kept
teacher is >= d_min, stop at 4. d_min = 0 is exactly build_pack's rule (checked against pack_v2's stored LEAD teachers).
Paths = anchors: NAVSIM data/8192.npy[:, 4::5]; LEAD + anchors_lead_K1024 (r3b/data.py anchors()).
Out: {data.paddock_data}/run3c/part0b/teachers/{navsim,lead}_dmin{d}.npz (pack_index = position in the pack meta list,
rows (N, 4) pack row indices, anchors (N, 4), t4 (N, 4), n), per_scene_{ds}.npz (metrics per scene and d_min), summary.json.
    python rebuild.py WORKERS"""
import json
import os
import pickle
import sys
import time
import zlib
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, "{runs}/run3b/r3b")
OUT = "{data.paddock_data}/run3c/part0b/teachers"
PACKS = {"navsim": ("{data.paddock_data}/run3b/pack/navsim.bin", "{data.paddock_data}/run3b/pack/navsim_meta.pkl"),
         "lead": ("{data.paddock_data}/run3b/pack_v2/lead.bin", "{data.paddock_data}/run3b/pack_v2/lead_meta.pkl")}
DMINS = (0.0, 0.5, 1.0, 1.5, 2.0)
CLEAN = ("hit", "offroad", "red", "stop", "left_route")
P = 0.108
A8 = A9 = None


def anchors():
    """r3b/data.py:43-46 anchors(), the same two loads (copied to keep torch out of the workers)."""
    global A8, A9
    if A8 is None:
        A8 = np.load("{data.drivejepa_tree}/navsim_v2/data/8192.npy")[:, 4::5].astype(np.float32)
        add = np.load("{data.paddock_data}/run3a-facts/carla_v2/anchors_lead_K1024.npy")[:, 4::5].astype(np.float32)
        A9 = np.concatenate([A8, add])
    return A8, A9


def scene(o, anch):
    n = len(o["a"])
    ok = np.ones(n, bool)
    ok[0] = False
    for k in CLEAN:
        v = o[k] == 1 if k == "red" else o[k]
        ok &= ~np.asarray(v).any(1)
    idx = np.where(ok)[0]
    res = {}
    if not len(idx):
        for d in DMINS:
            res[d] = (np.zeros(0, np.int64), np.zeros(0, np.float64))
        return res, 0
    s = (o["a"] - P * o["b"]).astype(np.float64)[idx]
    poses = anch[o["anchor_pool"][idx - 1].astype(np.int64)][:, :, :2].astype(np.float64)
    hum = np.asarray(o["human"], np.float64)[:, :2]
    dist = np.linalg.norm(poses - hum[None], axis=-1).mean(1)
    order = np.lexsort((dist, -np.round(s, 9)))
    for d in DMINS:
        kept = []
        for j in order:
            if all(np.linalg.norm(poses[j] - poses[k], axis=-1).mean() >= d for k in kept):
                kept.append(j)
                if len(kept) == 4:
                    break
        kept = np.asarray(kept, np.int64)
        res[d] = (idx[kept], s[kept])
    return res, int(len(idx))


def metrics(rows, sc, o, anch):
    """closest pair, mean pair, nearest / mean teacher -> expert, T4 gap of the mean of the kept vs the best, ratio."""
    n = len(rows)
    out = dict(n=n, closest=np.nan, meanpair=np.nan, near_exp=np.nan, mean_exp=np.nan, t4_gap=np.nan, t4_ratio=np.nan,
               t4_last_gap=np.nan)
    if n == 0:
        return out
    poses = anch[o["anchor_pool"][rows - 1].astype(np.int64)][:, :, :2].astype(np.float64)
    hum = np.asarray(o["human"], np.float64)[:, :2]
    de = np.linalg.norm(poses - hum[None], axis=-1).mean(1)
    out["near_exp"], out["mean_exp"] = float(de.min()), float(de.mean())
    if n >= 2:
        pd = [np.linalg.norm(poses[i] - poses[j], axis=-1).mean() for i in range(n) for j in range(i + 1, n)]
        out["closest"], out["meanpair"] = float(min(pd)), float(np.mean(pd))
    best = sc[0]
    out["t4_gap"] = float(sc.mean() - best)
    out["t4_last_gap"] = float(sc[-1] - best)
    if best > 0:
        out["t4_ratio"] = float(sc.mean() / best)
    return out


def work(args):
    ds, lo, hi, idxs = args
    binp, _ = PACKS[ds]
    a8, a9 = anchors()
    anch = a8 if ds == "navsim" else a9
    meta = pickle.load(open(PACKS[ds][1], "rb"))["meta"]
    fh = open(binp, "rb")
    out = []
    for pi in idxs[lo:hi]:
        m = meta[pi]
        fh.seek(m["offset"])
        o = pickle.loads(zlib.decompress(fh.read(m["nbytes"])))
        res, n_clean = scene(o, anch)
        rec = dict(pi=int(pi), n_clean=n_clean, n_pool=len(o["a"]) - 1)
        if ds == "lead":  # d_min 0 must be Run 3B's stored teachers
            rec["match_r3b"] = bool(np.array_equal(res[0.0][0], np.asarray(o["teachers"], np.int64)))
        for d in DMINS:
            rows, sc = res[d]
            rec[d] = (rows.astype(np.int16), o["anchor_pool"][rows - 1].astype(np.int16) if len(rows) else np.zeros(0, np.int16),
                      sc.astype(np.float32), metrics(rows, sc, o, anch))
        out.append(rec)
    return out


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    p = np.percentile(v, [10, 50, 90])
    return dict(n=int(len(v)), p10=round(float(p[0]), 3), p50=round(float(p[1]), 3), p90=round(float(p[2]), 3),
                mean=round(float(v.mean()), 3))


def main():
    W = int(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    summary = dict(rule="clean = no step fails hit, offroad, red == 1, stop, left_route (build_pack.py:48, 69-85); score a - 0.108 b; "
                        "order -score then mean xy L2 to expert; greedy spacing >= d_min (mean xy L2 over 8 waypoints)", dmins=DMINS)
    chart = {}
    t0 = time.time()
    for ds in ("navsim", "lead"):
        meta = pickle.load(open(PACKS[ds][1], "rb"))["meta"]
        idxs = [i for i, m in enumerate(meta) if not m["heldout"]]
        n = len(idxs)
        chunks = [(ds, s, min(s + 2000, n), idxs) for s in range(0, n, 2000)]
        recs = []
        with get_context("fork").Pool(W) as pool:
            for k, part in enumerate(pool.imap_unordered(work, chunks)):
                recs += part
                if k % 10 == 0:
                    print(f"{ds} {len(recs)}/{n} scenes {time.time() - t0:.0f}s", flush=True)
        recs.sort(key=lambda r: r["pi"])
        S = dict(n_scenes=n, n_clean=q([r["n_clean"] for r in recs]),
                 share_no_clean=round(float(np.mean([r["n_clean"] == 0 for r in recs])), 4))
        if ds == "lead":
            S["dmin0_equals_run3b_teachers"] = int(sum(r["match_r3b"] for r in recs))
        per = {}
        chart[ds] = {}
        for d in DMINS:
            M = [r[d][3] for r in recs]
            cnt = np.array([m["n"] for m in M])
            S[f"dmin_{d}"] = dict(
                count_4=round(float((cnt == 4).mean()), 4), count_1_3=round(float(((cnt >= 1) & (cnt <= 3)).mean()), 4),
                count_0=round(float((cnt == 0).mean()), 4),
                closest_pair=q([m["closest"] for m in M]), mean_pair=q([m["meanpair"] for m in M]),
                nearest_teacher_expert=q([m["near_exp"] for m in M]), mean_teacher_expert=q([m["mean_exp"] for m in M]),
                t4_mean_minus_best=q([m["t4_gap"] for m in M]), t4_last_minus_best=q([m["t4_last_gap"] for m in M]),
                t4_mean_over_best_where_best_pos=q([m["t4_ratio"] for m in M]))
            for key in ("closest", "near_exp", "t4_gap"):
                v = np.array([m[key] for m in M], float)
                v = v[np.isfinite(v)]
                chart[ds].setdefault(key, {})[str(d)] = [round(float(x), 4) for x in np.percentile(v, np.arange(1, 100))] if len(v) else []
            chart[ds].setdefault("counts", {})[str(d)] = [S[f"dmin_{d}"]["count_4"], S[f"dmin_{d}"]["count_1_3"], S[f"dmin_{d}"]["count_0"]]
            for k in ("n", "closest", "meanpair", "near_exp", "mean_exp", "t4_gap", "t4_ratio"):
                per[f"{k}_d{d}"] = np.array([m[k] for m in M], np.float32)
            rows = np.full((n, 4), -1, np.int16)
            anc = np.full((n, 4), -1, np.int16)
            t4 = np.full((n, 4), np.nan, np.float32)
            for i, r in enumerate(recs):
                rr, aa, ss, _ = r[d]
                rows[i, :len(rr)], anc[i, :len(aa)], t4[i, :len(ss)] = rr, aa, ss
            fn = f"{OUT}/{ds}_dmin{d}.npz"
            assert not os.path.exists(fn), "never overwrite"
            extra = dict(token=np.array([meta[r["pi"]]["token"] for r in recs]))
            if ds == "lead":
                extra["shifted"] = np.array([bool(meta[r["pi"]]["shifted"]) for r in recs])
            np.savez(fn, pack_index=np.array([r["pi"] for r in recs], np.int32), rows=rows, anchors=anc, t4=t4,
                     n=(rows >= 0).sum(1).astype(np.int8), d_min=np.float32(d), **extra)
        np.savez(f"{OUT}/per_scene_{ds}.npz", pack_index=np.array([r["pi"] for r in recs], np.int32),
                 n_clean=np.array([r["n_clean"] for r in recs], np.int32), **per)
        summary[ds] = S
        print(ds, json.dumps(S)[:3000], flush=True)
    summary["seconds"] = round(time.time() - t0)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    json.dump(chart, open(f"{OUT}/chart.json", "w"))
    print("TEACHERS_DONE", flush=True)


if __name__ == "__main__":
    main()

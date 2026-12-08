"""Run 3C v3.3 Part 3 step 0: teachers re-ranked by our own pick score on the TRUE facts (CLAUDE.md v3.3, Decided: Teachers).

Same scenes, pack reading, spacing loop and output format as Part 0b item 3 (run3c/part0b/teachers/rebuild.py), d_min = 1.0 only.
Clean pool path (6 gates, true stored labels, every step): no hit, off road, wrong way, red == 1 (unknown colour -1 does not fail),
stop sign, left the route. (Part 0b's T4 rule had 5: no wrong way.)
Score = reference pick_scores with the default numbers on the true facts of the clean paths:
  gates = 1 (all clean); progress = ruler A over the scene's clean pool paths: metres = path_metres (arc length from the origin
  through the 8 waypoints of the path's anchor poses), norm = max metres over the scene's clean pool paths, every path 1 if
  norm < 5 m, else min(1, metres / norm); ttc_ok = true closeness (pack ttc, s; inf = no contact) >= 1.0 s at every step (NAVSIM
  PDMScorerConfig.future_collision_horizon_window = 1.0); lane_ok = |true lane_off| <= 0.5 m at every step (NAVSIM
  lane_keeping_deviation_limit = 0.5; a NaN lane_off counts as not ok, counted); comfort = no step fails comfort_step (NAVSIM), 1 on
  LEAD; w = (5, 5, 2, 2): score = (5 prog + 5 ttc_ok + 2 lane_ok + 2 comfort) / 14.
Order: highest score first (rounded to 9 decimals as Part 0b), ties by mean xy L2 to the expert. Greedy: keep a candidate if its mean xy
L2 (8 waypoints) to every kept teacher is >= 1.0 m, up to 4. Scoring, ordering and the greedy run on the GPU, vectorised over scenes
(batches) and pool rows (padded to 416, the largest pool); the pack reading runs in CPU workers.
Check: on 300 scenes per dataset, the reference numpy pick_scores + a numpy greedy give the same scores and the same rows.
Out (new dir, never over Part 0b): {data.paddock_data}/run3c/part3_v33/teachers/{navsim,lead}_dmin1.0.npz with Part 0b's keys
(pack_index, rows, anchors, t4 = T4 of the kept rows, n, d_min, token, shifted on LEAD) + score_v33 (N, 4) the v3.3 score of the kept
rows; per_scene_{ds}.npz; summary.json (report next to Part 0b's T4 d_min 1.0 set).
    python rebuild_v33.py WORKERS"""
import importlib.util
import json
import os
import pickle
import sys
import time
import zlib
from multiprocessing import get_context

import numpy as np

OUT = os.environ.get("V33_OUT", "{data.paddock_data}/run3c/part3_v33/teachers")   # V33_OUT / V33_LIMIT: dry run only
LIMIT = int(os.environ.get("V33_LIMIT", "0"))
T4_DIR = "{data.paddock_data}/run3c/part0b/teachers"
REF = "{runs}/run3c/tests/run3c_reference.py"
PACKS = {"navsim": ("{data.paddock_data}/run3b/pack/navsim.bin", "{data.paddock_data}/run3b/pack/navsim_meta.pkl"),
         "lead": ("{data.paddock_data}/run3b/pack_v2/lead.bin", "{data.paddock_data}/run3b/pack_v2/lead_meta.pkl")}
GATES6 = ("hit", "offroad", "wrong_way", "red", "stop", "left_route")
D_MIN = 1.0
TTC_THR, LANE_THR, PROG_FLOOR = 1.0, 0.5, 5.0
W = (5.0, 5.0, 2.0, 2.0)
P = 0.108
NMAX = 416                                              # largest pool in the packs (n_rows 417 incl. the expert)
A8 = A9 = None


def anchors():
    global A8, A9
    if A8 is None:
        A8 = np.load("{data.drivejepa_tree}/navsim_v2/data/8192.npy")[:, 4::5].astype(np.float32)
        add = np.load("{data.paddock_data}/run3a-facts/carla_v2/anchors_lead_K1024.npy")[:, 4::5].astype(np.float32)
        A9 = np.concatenate([A8, add])
    return A8, A9


def scene_arrays(o, nav):
    """per pool row (pack rows >= 1, padded to NMAX): anchor id, clean (6 gates), ttc_ok, lane_ok, comfort_ok, T4; expert xy."""
    n = len(o["a"]) - 1
    assert n <= NMAX
    anc = np.full(NMAX, -1, np.int32)
    anc[:n] = o["anchor_pool"][:n]
    clean = np.ones(len(o["a"]), bool)
    for k in GATES6:
        v = o[k] == 1 if k == "red" else o[k]
        clean &= ~np.asarray(v).any(1)
    ttc = np.asarray(o["ttc"], np.float32)
    lane = np.asarray(o["lane_off"], np.float32)
    ttc_ok = np.nan_to_num(ttc, nan=-1.0).min(1) >= TTC_THR       # NaN ttc counted as not ok (counted below)
    lane_ok = (np.abs(lane) <= LANE_THR).all(1)                    # NaN -> False
    comf = ~np.asarray(o["comfort_step"]).any(1) if nav else np.ones(len(o["a"]), bool)
    out = dict(anc=anc, n=n)
    for k, v in (("clean", clean), ("ttc_ok", ttc_ok), ("lane_ok", lane_ok), ("comf", comf)):
        a = np.zeros(NMAX, bool)
        a[:n] = v[1:]
        out[k] = a
    t4 = np.zeros(NMAX, np.float32)
    t4[:n] = (o["a"] - P * o["b"])[1:]
    out["t4"] = t4
    out["human"] = np.asarray(o["human"], np.float32)[:, :2]
    cl = clean[1:]
    out["nan_ttc_clean"] = int(np.isnan(ttc[1:][cl]).any(1).sum())
    out["nan_lane_clean"] = int(np.isnan(lane[1:][cl]).any(1).sum())
    return out


def work(args):
    ds, lo, hi, idxs = args
    nav = ds == "navsim"
    meta = pickle.load(open(PACKS[ds][1], "rb"))["meta"]
    fh = open(PACKS[ds][0], "rb")
    recs = []
    for pi in idxs[lo:hi]:
        m = meta[pi]
        fh.seek(m["offset"])
        o = pickle.loads(zlib.decompress(fh.read(m["nbytes"])))
        r = scene_arrays(o, nav)
        r["pi"] = int(pi)
        recs.append(r)
    keys = ("anc", "clean", "ttc_ok", "lane_ok", "comf", "t4", "human")
    return lo, {k: np.stack([r[k] for r in recs]) for k in keys} | dict(
        pi=np.array([r["pi"] for r in recs], np.int32), n=np.array([r["n"] for r in recs], np.int32),
        nan_ttc_clean=np.array([r["nan_ttc_clean"] for r in recs]), nan_lane_clean=np.array([r["nan_lane_clean"] for r in recs]))


def gpu_select(A, anch_t, dev):
    """A: dict of (B, NMAX, ...) numpy for one batch -> rows (B, 4) pool-row positions (0-based, -1 pad), scores (B, 4),
    best (B,), score of every row (B, NMAX) (NaN where not clean), norm (B,)."""
    import torch
    anc = torch.as_tensor(A["anc"], device=dev).long()
    valid = torch.as_tensor(A["clean"], device=dev) & (anc >= 0)
    poses = anch_t[anc.clamp(min=0)][..., :2].double()                                    # (B, N, 8, 2)
    p0 = torch.cat([torch.zeros_like(poses[:, :, :1]), poses], 2)
    metres = torch.linalg.norm(p0[:, :, 1:] - p0[:, :, :-1], dim=-1).sum(-1)              # path_metres
    norm = torch.where(valid, metres, torch.full_like(metres, -1.0)).amax(-1)              # gates = 1 on clean paths
    prog = torch.where((norm < PROG_FLOOR)[:, None], torch.ones_like(metres), torch.clamp(metres / norm.clamp(min=1e-12)[:, None], max=1.0))
    tok, lok, cok = (torch.as_tensor(A[k], device=dev).double() for k in ("ttc_ok", "lane_ok", "comf"))
    score = (W[0] * prog + W[1] * tok + W[2] * lok + W[3] * cok) / sum(W)
    hum = torch.as_tensor(A["human"], device=dev).double()                                # (B, 8, 2)
    dist = torch.linalg.norm(poses - hum[:, None], dim=-1).mean(-1)
    key = torch.where(valid, -torch.round(score * 1e9) / 1e9, torch.full_like(score, float("inf")))
    o1 = torch.sort(dist, dim=-1, stable=True).indices                                          # ties by distance (secondary key)
    o2 = torch.sort(torch.gather(key, 1, o1), dim=-1, stable=True).indices
    order = torch.gather(o1, 1, o2)                                                          # lexsort((dist, -round(s, 9)))
    avail = torch.gather(valid, 1, order)
    poses_o = torch.gather(poses, 1, order[..., None, None].expand(-1, -1, 8, 2))
    B = order.shape[0]
    rows = torch.full((B, 4), -1, dtype=torch.long, device=dev)
    sc = torch.full((B, 4), float("nan"), dtype=torch.float64, device=dev)
    score_o = torch.gather(score, 1, order)
    ar = torch.arange(B, device=dev)
    for t in range(4):
        has = avail.any(-1)
        first = torch.argmax(avail.int(), -1)                                                  # first available in order
        rows[:, t] = torch.where(has, order[ar, first], torch.full_like(first, -1))
        sc[:, t] = torch.where(has, score_o[ar, first], torch.full_like(sc[:, t], float("nan")))
        picked = poses_o[ar, first]                                                            # (B, 8, 2)
        d = torch.linalg.norm(poses_o - picked[:, None], dim=-1).mean(-1)
        avail = avail & (d >= D_MIN) & has[:, None]
    score_all = torch.where(valid, score, torch.full_like(score, float("nan")))
    return rows.cpu().numpy(), sc.cpu().numpy(), score_all.cpu().numpy(), norm.cpu().numpy()


def ref_check(A, rows, sc, anch, R, n_check=300, seed=0):
    """reference pick_scores (numpy) + numpy greedy on n_check scenes -> (max |score diff|, scenes whose rows differ)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(A["anc"]), min(n_check, len(A["anc"])), replace=False)
    dmax, ndiff, nscored = 0.0, 0, 0
    for b in pick:
        idx = np.where(A["clean"][b] & (A["anc"][b] >= 0))[0]
        if not len(idx):
            ndiff += int((rows[b] >= 0).any())
            continue
        poses = anch[A["anc"][b][idx]][:, :, :2].astype(np.float64)
        K = len(idx)
        s = R.pick_scores(np.zeros((K, 6)), R.path_metres(poses), A["ttc_ok"][b][idx].astype(float), A["lane_ok"][b][idx].astype(float),
                          A["comf"][b][idx].astype(float), ruler="best", d_min=PROG_FLOOR)
        dist = np.linalg.norm(poses - A["human"][b][None].astype(np.float64), axis=-1).mean(1)
        order = np.lexsort((dist, -np.round(s, 9)))
        kept = []
        for j in order:
            if all(np.linalg.norm(poses[j] - poses[k], axis=-1).mean() >= D_MIN for k in kept):
                kept.append(j)
                if len(kept) == 4:
                    break
        want = idx[np.asarray(kept, np.int64)]
        got = rows[b][rows[b] >= 0]
        ndiff += int(not np.array_equal(want, got))
        dmax = max(dmax, float(np.abs(s[np.searchsorted(idx, got)] - sc[b][:len(got)]).max()) if len(got) else 0.0)
        nscored += 1
    return dmax, ndiff, len(pick), nscored


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0)
    p = np.percentile(v, [10, 50, 90])
    return dict(n=int(len(v)), p10=round(float(p[0]), 4), p50=round(float(p[1]), 4), p90=round(float(p[2]), 4), mean=round(float(v.mean()), 4))


def closest_pair(anch, anc_rows):
    """(N, 4) anchor ids (-1 pad) -> closest pair mean xy L2 (NaN if < 2)."""
    out = np.full(len(anc_rows), np.nan)
    for i, a in enumerate(anc_rows):
        a = a[a >= 0]
        if len(a) >= 2:
            p = anch[a][:, :, :2].astype(np.float64)
            out[i] = min(np.linalg.norm(p[x] - p[y], axis=-1).mean() for x in range(len(a)) for y in range(x + 1, len(a)))
    return out


def main():
    nw = int(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    spec = importlib.util.spec_from_file_location("ref", REF)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    a8, a9 = anchors()
    summary = dict(rule=__doc__.split("Out (new dir")[0], d_min=D_MIN, thresholds=dict(ttc_s=TTC_THR, lane_m=LANE_THR, prog_floor_m=PROG_FLOOR),
                   w=W)
    t0 = time.time()
    AA, T_READ, METAS = {}, {}, {}
    for ds in ("navsim", "lead"):                              # read both packs before CUDA starts (workers are forked)
        meta = pickle.load(open(PACKS[ds][1], "rb"))["meta"]
        METAS[ds] = meta
        idxs = [i for i, m in enumerate(meta) if not m["heldout"]]
        if LIMIT:
            idxs = idxs[:LIMIT]
        n = len(idxs)
        chunks = [(ds, s, min(s + 2000, n), idxs) for s in range(0, n, 2000)]
        parts = {}
        t1 = time.time()
        with get_context("fork").Pool(nw) as pool:
            for lo, part in pool.imap_unordered(work, chunks):
                parts[lo] = part
                if len(parts) % 10 == 0:
                    print(f"{ds} read {sum(len(p['pi']) for p in parts.values())}/{n} {time.time() - t0:.0f}s", flush=True)
        AA[ds] = {k: np.concatenate([parts[lo][k] for lo in sorted(parts)]) for k in parts[0]}
        T_READ[ds] = time.time() - t1
    import torch
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    for ds in ("navsim", "lead"):
        nav = ds == "navsim"
        anch = a8 if nav else a9
        anch_t = torch.as_tensor(anch, device=dev)
        meta = METAS[ds]
        A = AA[ds]
        n = len(A["pi"])
        t_read = T_READ[ds]
        t0 = time.time()
        rows, sc, sall, norm = [], [], [], []
        for s in range(0, n, 4096):
            Ab = {k: A[k][s:s + 4096] for k in ("anc", "clean", "ttc_ok", "lane_ok", "comf", "human")}
            r_, s_, a_, n_ = gpu_select(Ab, anch_t, dev)
            rows.append(r_), sc.append(s_), sall.append(a_), norm.append(n_)
        rows, sc, sall, norm = (np.concatenate(x) for x in (rows, sc, sall, norm))
        t_gpu = time.time() - t0
        dmax, ndiff, nchk, nscored = ref_check(A, rows, sc, anch, R)
        print(f"{ds} reference check: {nchk} scenes, max |score diff| {dmax:.2e}, scenes whose rows differ {ndiff}", flush=True)
        # Part 0b T4 d_min 1.0 set, same scene order (pack_index) -> compare
        z = dict(np.load(f"{T4_DIR}/{ds}_dmin1.0.npz"))
        if LIMIT:
            z = {k: (v[:n] if getattr(v, "ndim", 0) and len(v) == len(z["pack_index"]) else v) for k, v in z.items()}
        assert np.array_equal(z["pack_index"], A["pi"]), "scene order differs from Part 0b"
        t4_rows = z["rows"].astype(np.int64)                       # pack rows (>= 1), -1 pad
        new_pack_rows = np.where(rows >= 0, rows + 1, -1)          # pool position -> pack row
        anc_new = np.where(rows >= 0, np.take_along_axis(A["anc"], np.clip(rows, 0, None), 1), -1)
        cnt_new = (rows >= 0).sum(1)
        cnt_t4 = (t4_rows >= 0).sum(1)
        with np.errstate(all="ignore"):
            best = np.where(np.isfinite(sall).any(1), np.nanmax(np.where(np.isfinite(sall), sall, -np.inf), axis=1), np.nan)
        has_best = np.isfinite(best)
        # v3.3 score of the T4 teachers in their scene: clean (6 gates) rows have their score; a T4 teacher that fails wrong way
        # (not in T4's 5-gate rule) has gate 0 -> score 0
        t4_pos = np.clip(t4_rows - 1, 0, None)
        t4_sc = np.take_along_axis(sall, t4_pos, 1)
        t4_sc = np.where(t4_rows >= 0, np.where(np.isfinite(t4_sc), t4_sc, 0.0), np.nan)
        t4_fail_ww = int(((t4_rows >= 0) & ~np.take_along_axis(A["clean"], t4_pos, 1)).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            gap_new = np.nanmean(sc, 1) - best
            gap_t4 = np.nanmean(t4_sc, 1) - best
        changed = np.array([set(a[a >= 0].tolist()) != set(b[b >= 0].tolist()) for a, b in zip(new_pack_rows, t4_rows)])
        cp_new, cp_t4 = closest_pair(anch, anc_new), closest_pair(anch, z["anchors"].astype(np.int64))
        S = dict(n_scenes=n, seconds_read=round(t_read), seconds_gpu=round(t_gpu, 1),
                 reference_check=dict(scenes=nchk, scored=nscored, max_abs_score_diff=dmax, rows_differ=ndiff),
                 nan_ttc_in_clean_rows=int(A["nan_ttc_clean"].sum()), nan_lane_in_clean_rows=int(A["nan_lane_clean"].sum()),
                 clean_rows_per_scene=q(A["clean"].sum(1)), scenes_no_clean=round(float((A["clean"].sum(1) == 0).mean()), 4),
                 norm_below_5m_share=round(float((norm[has_best] < PROG_FLOOR).mean()), 4),
                 v33=dict(count_4=round(float((cnt_new == 4).mean()), 4), count_1_3=round(float(((cnt_new >= 1) & (cnt_new <= 3)).mean()), 4),
                          count_0=round(float((cnt_new == 0).mean()), 4), closest_pair=q(cp_new), mean_minus_best=q(gap_new),
                          best_score=q(best)),
                 t4_dmin1=dict(count_4=round(float((cnt_t4 == 4).mean()), 4), count_1_3=round(float(((cnt_t4 >= 1) & (cnt_t4 <= 3)).mean()), 4),
                               count_0=round(float((cnt_t4 == 0).mean()), 4), closest_pair=q(cp_t4), mean_minus_best_v33score=q(gap_t4),
                               teachers_failing_wrong_way=t4_fail_ww),
                 share_scenes_teacher_set_changed=round(float(changed.mean()), 4),
                 share_changed_among_scenes_with_teachers=round(float(changed[(cnt_new > 0) | (cnt_t4 > 0)].mean()), 4))
        fn = f"{OUT}/{ds}_dmin1.0.npz"
        assert not os.path.exists(fn), "never overwrite"
        t4_kept = np.where(rows >= 0, np.take_along_axis(A["t4"], np.clip(rows, 0, None), 1), np.nan).astype(np.float32)
        extra = dict(token=np.array([meta[int(p)]["token"] for p in A["pi"]]))
        if not nav:
            extra["shifted"] = np.array([bool(meta[int(p)]["shifted"]) for p in A["pi"]])
        np.savez(fn, pack_index=A["pi"].astype(np.int32), rows=new_pack_rows.astype(np.int16), anchors=anc_new.astype(np.int16),
                 t4=t4_kept, n=cnt_new.astype(np.int8), d_min=np.float32(D_MIN), score_v33=sc.astype(np.float32), **extra)
        np.savez(f"{OUT}/per_scene_{ds}.npz", pack_index=A["pi"].astype(np.int32), n_clean=A["clean"].sum(1).astype(np.int32),
                 best=best.astype(np.float32), gap_new=gap_new.astype(np.float32), gap_t4=gap_t4.astype(np.float32), changed=changed,
                 closest_new=cp_new.astype(np.float32), closest_t4=cp_t4.astype(np.float32), norm=norm.astype(np.float32))
        summary[ds] = S
        print(ds, json.dumps(S), flush=True)
    json.dump(summary, open(f"{OUT}/summary.json", "x"), indent=1)
    print("TEACHERS_V33_DONE", flush=True)


if __name__ == "__main__":
    main()

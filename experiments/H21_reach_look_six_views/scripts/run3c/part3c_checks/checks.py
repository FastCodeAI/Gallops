"""Run 3C v3.1 Part 3c CPU checks (before the smoke run). Read-only on Run 3B's packs and on paddock-data/run3c; writes only new files.

Gates = r3b/score.py PEN (hit, offroad, red == 1, stop, left_route); a path fails if any gate is set at any of the 8 steps in the scene's
stored pack labels (pack_v2 blobs, as run3c/data/data.py reads them: row 0 = expert, row r >= 1 <-> anchor_pool[r - 1]).
Teachers = Part 0b d_min 1.0 files (pack_index -> up to 4 anchors), as Run3CData uses them.

Job 1 (index): expert_clean_{navsim,lead}.npz (training scene order) and expert_clean_heldout_{ds}.npz: clean, per-gate fail flags,
       wrong_way_any, ttc_below2_any (T4's closeness map starts at ttc 2 s, r3b/score.py MAPS close=(2.0, 0.0)), comfort_any (NAVSIM).
Job 2 (expert check): per dataset x command, share of training scenes whose expert fails >= 1 gate, per gate, the extra non-gating
       columns, and expert-fails-and-no-teachers.
Job 3 (loss C coverage): pairs drawn as data.PairBatchSampler draws them (ordinary: scene ~ q = Run 3B weight among scenes with a matched
       partner, partner uniform among its matched partners (data.Cands, exact copy); rule: scene uniform among scenes with a rule
       partner, partner uniform from its list), N per kind, seed 20261125. Per (pair, scene s): bad set = partner's teachers whose anchor is
       in s's pool and fails a gate in s. Active share, bad-set size, own-teacher -> nearest-bad distance.
Job 4 (rule-pair re-check): on sampled rule pairs, at least one pair of shared anchors with dy != 0 on the rule (red known at all 8 steps
       in both scenes / stop): equivalently the per-anchor difference vectors d(k) = y(s1, k) - y(s2, k) are not all equal.
   CAP_GB=10 capped_pss.sh checks.py <workers> <n_pairs>"""
import json
import os
import pickle
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

PACK = "{data.paddock_data}/run3b/pack_v2"
IDX = "{data.paddock_data}/run3c/index"
TEACH = "{data.paddock_data}/run3c/part0b/teachers/{ds}_dmin1.0.npz"
OUT = "{data.paddock_data}/run3c/part3c_checks"
DEVKIT = "{data.drivejepa_tree}/navsim_v2"
ADD = "{data.paddock_data}/run3a-facts/carla_v2/anchors_lead_K1024.npy"
PEN = ("hit", "offroad", "red", "stop", "left_route")
CMD = {0: "left", 1: "straight", 2: "right"}
SEED = 20261125

_META = {}


def meta(ds):
    if ds not in _META:
        _META[ds] = pickle.load(open(f"{PACK}/{ds}_meta.pkl", "rb"))["meta"]
    return _META[ds]


def blob(ds, j, fh):
    m = meta(ds)[j]
    fh.seek(m["offset"])
    return pickle.loads(zlib.decompress(fh.read(m["nbytes"])))


def fails(o):
    """(n_rows, 5) per-gate any-step flags for every row."""
    out = []
    for k in PEN:
        v = np.asarray(o[k])
        out.append((v == 1).any(1) if k == "red" else v.astype(bool).any(1))
    return np.stack(out, 1)


def work(args):
    ds, split, idx_list, pack_is = args
    fh = open(f"{PACK}/{ds}.bin", "rb")
    E, comp = [], []
    for i, j in zip(idx_list, pack_is):
        o = blob(ds, int(j), fh)
        f = fails(o)
        ttc = np.asarray(o["ttc"][0], np.float64)
        ex = dict(gates=f[0], ww=bool(np.asarray(o["wrong_way"][0]).astype(bool).any()),
                  ttc2=bool((np.nan_to_num(ttc, nan=np.inf) < 2.0).any()),
                  comfort=bool(np.asarray(o["comfort_step"][0]).astype(bool).any()) if "comfort_step" in o else False)
        E.append(ex)
        if split == "train":
            red = np.asarray(o["red"])[1:]
            comp.append(dict(anchor=np.asarray(o["anchor_pool"], np.int16), fail=f[1:].any(1),
                             redbits=np.packbits(red == 1, axis=1, bitorder="little")[:, 0],
                             redknown=(red >= 0).all(1),
                             stopbits=np.packbits(np.asarray(o["stop"])[1:].astype(bool), axis=1, bitorder="little")[:, 0]))
    return ds, split, idx_list, E, comp


def pass1(workers):
    res = {}
    for ds in ("navsim", "lead"):
        for split in ("train", "heldout"):
            sc = np.load(f"{IDX}/scenes_{split}_{ds}.npz")
            n = len(sc["pack_i"])
            chunks = [(ds, split, list(range(a, min(n, a + 2000))), sc["pack_i"][a:a + 2000]) for a in range(0, n, 2000)]
            E, comp = [None] * n, [None] * n
            t0 = time.time()
            with Pool(workers) as pool:
                for _, _, il, e, c in pool.imap_unordered(work, chunks):
                    for k, i in enumerate(il):
                        E[i] = e[k]
                        if c:
                            comp[i] = c[k]
            print(f"pass1 {ds} {split} {n} scenes {time.time() - t0:.0f} s", flush=True)
            res[(ds, split)] = (E, comp)
    return res


def write_index(res):
    out = {}
    for (ds, split), (E, _) in res.items():
        g = np.stack([e["gates"] for e in E])
        d = dict(clean=~g.any(1), **{f"fail_{k}": g[:, i] for i, k in enumerate(PEN)},
                 wrong_way_any=np.array([e["ww"] for e in E]), ttc_below2_any=np.array([e["ttc2"] for e in E]))
        if ds == "navsim":
            d["comfort_any"] = np.array([e["comfort"] for e in E])
        name = f"expert_clean_{ds}.npz" if split == "train" else f"expert_clean_heldout_{ds}.npz"
        p = f"{IDX}/{name}"
        assert not os.path.exists(p), f"never overwrite {p}"
        np.savez(p, **d, gates=np.array(PEN), definition=np.array(
            "expert row passes r3b/score.py PEN (hit, offroad, red==1, stop, left_route) at all 8 steps, pack_v2 stored labels; "
            "order = scenes_" + split + "_" + ds + ".npz"))
        out[(ds, split)] = d
        print("wrote", p, {k: v.shape for k, v in d.items()}, flush=True)
    return out


def teachers(ds, sc):
    z = dict(np.load(TEACH.format(ds=ds)))
    pos = {int(p): s for s, p in enumerate(sc["pack_i"])}
    A = np.full((len(sc["pack_i"]), 4), -1, np.int64)
    N = np.zeros(len(sc["pack_i"]), np.int64)
    for r, p in enumerate(z["pack_index"]):
        s = pos.get(int(p))
        if s is not None:
            n = int(z["n"][r])
            A[s, :n] = z["anchors"][r][:n]
            N[s] = n
    return A, N


def pct(v, q=(10, 50, 90)):
    v = np.asarray(v, np.float64)
    return [round(float(np.percentile(v, x)), 3) for x in q] if len(v) else None


def expert_check(idx, A_N):
    out = {}
    for ds in ("navsim", "lead"):
        d = idx[(ds, "train")]
        sc = np.load(f"{IDX}/scenes_train_{ds}.npz")
        _, N = A_N[ds]
        fail = ~d["clean"]
        for c in (None, 0, 1, 2):
            m = np.ones(len(fail), bool) if c is None else sc["cmd"] == c
            row = dict(n=int(m.sum()), fails_any_gate=float(fail[m].mean()),
                       **{f"fail_{k}": float(d[f"fail_{k}"][m].mean()) for k in PEN},
                       closeness_ttc_below2=float(d["ttc_below2_any"][m].mean()), wrong_way=float(d["wrong_way_any"][m].mean()),
                       fails_and_no_teachers=float((fail & (N == 0))[m].mean()), fails_and_no_teachers_n=int((fail & (N == 0))[m].sum()),
                       no_teachers=float((N == 0)[m].mean()))
            if ds == "navsim":
                row["comfort"] = float(d["comfort_any"][m].mean())
            out[f"{ds}|{'all' if c is None else CMD[c]}"] = row
    return out


class Cands:
    """exact copy of run3c/data/data.py Cands."""

    def __init__(self, sc):
        self.sp, self.yw, self.cmd, self.grp = sc["speed"], sc["yaw"], sc["cmd"], sc["group"]
        self.order, self.ssp = {}, {}
        for c in np.unique(self.cmd):
            idx = np.where(self.cmd == c)[0]
            o = idx[np.argsort(self.sp[idx], kind="stable")]
            self.order[int(c)], self.ssp[int(c)] = o, self.sp[o]

    def __call__(self, i):
        c = int(self.cmd[i])
        o, s = self.order[c], self.ssp[c]
        lo, hi = np.searchsorted(s, self.sp[i] - 0.5, "left"), np.searchsorted(s, self.sp[i] + 0.5, "right")
        win = o[lo:hi]
        m = (np.abs(self.yw[win] - self.yw[i]) <= 0.05) & (self.grp[win] != self.grp[i]) & (np.abs(self.sp[win] - self.sp[i]) <= 0.5)
        return win[m]


def coverage(res, A_N, anch, n_pairs):
    out, recheck = {}, {}
    for ds in ("navsim", "lead"):
        sc = dict(np.load(f"{IDX}/scenes_train_{ds}.npz"))
        rules = np.load(f"{IDX}/rules_{ds}.npz")
        comp = res[(ds, "train")][1]
        A, N = A_N[ds]
        an = anch[ds]
        C = Cands(sc)
        has = rules["cand_n"] > 0
        q = sc["weight"] * has
        q = q / q.sum()
        rng = np.random.default_rng([SEED, 0 if ds == "navsim" else 2])
        kinds = {}
        pairs = []
        while len(pairs) < n_pairs:
            i = int(rng.choice(len(q), p=q))
            c = C(i)
            if len(c):
                pairs.append((i, int(rng.choice(c))))
        kinds["ordinary"] = pairs
        for k in ("light", "stop"):
            lst = rules[k]
            scenes = np.where((lst >= 0).any(1))[0]
            pr = []
            for _ in range(n_pairs):
                i = int(rng.choice(scenes))
                ps = lst[i][lst[i] >= 0]
                pr.append((i, int(rng.choice(ps))))
            kinds[k] = pr
        for kind, pr in kinds.items():
            active, sizes, sizes_active, d_l2, d_l1, d_imit, own_teach_active = [], [], [], [], [], [], []
            rc_ok = []
            for s1, s2 in pr:
                for s, p in ((s1, s2), (s2, s1)):
                    cs = comp[s]
                    ta = A[p, :N[p]]
                    srt = np.argsort(cs["anchor"])
                    sa = cs["anchor"][srt]
                    pos = np.clip(np.searchsorted(sa, ta), 0, max(len(sa) - 1, 0))
                    inpool = (len(sa) > 0) & (sa[pos] == ta) if len(sa) else np.zeros(len(ta), bool)
                    bad = ta[inpool & cs["fail"][srt[pos]]] if len(sa) else ta[:0]
                    sizes.append(len(bad))
                    active.append(len(bad) > 0)
                    if len(bad):
                        sizes_active.append(len(bad))
                        own = A[s, :N[s]]
                        own_teach_active.append(len(own))
                        if len(own):
                            T = an[own]                       # (k, 8, 3)
                            Bp = an[bad]                      # (m, 8, 3)
                            dxy = T[:, None, :, :2] - Bp[None, :, :, :2]
                            l2 = np.linalg.norm(dxy, axis=-1).mean(-1)                 # (k, m) mean xy L2
                            l1 = np.abs(dxy).mean((-1, -2))                             # mean over waypoints and x, y
                            dh = np.abs(T[:, None, :, 2] - Bp[None, :, :, 2])
                            im = (np.abs(dxy).sum(-1) + dh).mean(-1)                   # imitation's per-waypoint L1 (x, y, heading)
                            d_l2 += l2.min(1).tolist()
                            d_l1 += l1.min(1).tolist()
                            d_imit += im.min(1).tolist()
                if kind != "ordinary" and len(rc_ok) < 2000:
                    c1, c2 = comp[s1], comp[s2]
                    common, i1, i2 = np.intersect1d(c1["anchor"], c2["anchor"], return_indices=True)
                    if kind == "light":
                        kn = c1["redknown"][i1] & c2["redknown"][i2]
                        b1 = np.unpackbits(c1["redbits"][i1][kn][:, None], axis=1, bitorder="little").astype(np.int8)
                        b2 = np.unpackbits(c2["redbits"][i2][kn][:, None], axis=1, bitorder="little").astype(np.int8)
                    else:
                        b1 = np.unpackbits(c1["stopbits"][i1][:, None], axis=1, bitorder="little").astype(np.int8)
                        b2 = np.unpackbits(c2["stopbits"][i2][:, None], axis=1, bitorder="little").astype(np.int8)
                    dv = b1 - b2
                    rc_ok.append(len(dv) >= 2 and len(np.unique(dv, axis=0)) > 1)
            out[f"{ds}|{kind}"] = dict(
                pairs=len(pr), scene_units=len(active), active_share=float(np.mean(active)),
                bad_size_all=pct(sizes), bad_size_active=pct(sizes_active), bad_size_active_mean=float(np.mean(sizes_active)) if sizes_active else None,
                own_teachers_when_active_zero_share=float(np.mean(np.array(own_teach_active) == 0)) if own_teach_active else None,
                dist_teacher_to_nearest_bad_xyL2=pct(d_l2), dist_teacher_to_nearest_bad_L1_wp_xy=pct(d_l1),
                dist_teacher_to_nearest_bad_imitationL1=pct(d_imit), n_teacher_dists=len(d_l2))
            if kind != "ordinary":
                recheck[f"{ds}|{kind}"] = dict(checked=len(rc_ok), with_dy_nonzero_pair=int(np.sum(rc_ok)))
            print(ds, kind, json.dumps(out[f"{ds}|{kind}"]), flush=True)
    return out, recheck


def main():
    W, NP = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = pass1(W)
    idx = write_index(res)
    A_N = {ds: teachers(ds, np.load(f"{IDX}/scenes_train_{ds}.npz")) for ds in ("navsim", "lead")}
    a8 = np.load(f"{DEVKIT}/data/8192.npy")[:, 4::5].astype(np.float32)
    a9 = np.concatenate([a8, np.load(ADD)[:, 4::5].astype(np.float32)])
    ec = expert_check(idx, A_N)
    print("expert check", json.dumps(ec), flush=True)
    cov, rc = coverage(res, A_N, {"navsim": a8, "lead": a9}, NP)
    held = {ds: dict(n=int(len(idx[(ds, "heldout")]["clean"])), fails_any_gate=float((~idx[(ds, "heldout")]["clean"]).mean()))
            for ds in ("navsim", "lead")}
    teach_cov = {ds: dict(scenes=int(len(A_N[ds][1])), with_teachers=int((A_N[ds][1] > 0).sum())) for ds in A_N}
    p = f"{OUT}/checks.json"
    assert not os.path.exists(p)
    json.dump(dict(expert_check=ec, expert_heldout=held, teachers=teach_cov, loss_c_coverage=cov, rule_recheck=rc, n_pairs_per_kind=NP,
                   seed=SEED, seconds=round(time.time() - t0)), open(p, "w"), indent=1)
    print("CHECKS_DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

"""Run 3C data indexes (spec v3 run3c/CLAUDE.md "Data: rule pairs"; contract run3c/CONTRACT.md). Read-only on Run 3B / Part 0 / Part 0b;
outputs only in {data.paddock_data}/run3c/index.

  scenes   per split (train / heldout) and dataset, Run 3B's scene lists (r3b/data.py Run3BData: NAVSIM = Phase 1 targets-v2 tokens of
           the split that are in the pack; LEAD = pack_v2 meta by heldout flag), per scene: pack_i, token, group (log / route), speed,
           command, yaw rate (Part 0's ego_feats: |v| of the last ego_status row, argmax of its command one-hot, wrapped heading(t) -
           heading(t - 0.5 s) / 0.5 s), Run 3B sampling weight (stop_both x2; LEAD vru_path x4). Train side checked equal to Part 0's
           per-scene arrays (run3c/part0/stats).                                    -> scenes_{split}.npz
  extract  train side: per scene its pool anchor ids (int16, pack rows 1.., anchor_pool) and bits per step (bit 0 red == 1, bit 1
           red known, bit 2 stop) for the rule-pair scan; has_red / has_stop flags.  -> ext_{ds}_{ids,bits,off}.npy
  rules    per training scene up to 20 light partners (>= 1 shared anchor pair with Delta y != 0 on red light, anchors with the colour
           known at all 8 steps in both scenes) and up to 20 stop partners (Delta y != 0 on stop sign), among its matched partners
           (v3 rule: same command, |d speed| <= 0.5 m/s, |d yaw rate| <= 0.05 rad/s, different group), scanned in a seeded random
           order (default_rng([20261125, ds_code, i, 7])), at most SCAN_CAP candidates per kind; a scene whose own pool has no red ==
           1 (known) anchor scans only candidates that have one (otherwise every d is 0); same for stop. Exact count as Part 0b
           lossa.nonzero_pairs_int.                                                 -> rules_{ds}.npz (+ report)
  epdms    NAVSIM loss-B target aligned to pack rows: run3a-facts/navtrain facts.today col 12, record row r + 1 = pack row r (row 0 =
           the human = the pack's expert row). Checked: row counts and hit / metres equal on every pack sample. -> navsim_epdms.npz
  calib    NAVSIM per log: the 6 views' calibration from the local openscene navtrain log pickles (constant within the log is
           checked) -> enc6v.cam_params(.., "nav") and token_rays; per token the CAM_L1 / CAM_R1 data paths of frames i-3 .. i and
           whether each is in navsim-l1r1. LEAD: the one rig (enc6v lead_rigs.pkl), shape "squash-e".   -> nav_calib.npz,
           nav_lr.pkl, lead_rig.npz
usage: build_index.py <scenes|extract|rules|epdms|calib|report> [ds]"""
import collections
import glob
import gzip
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.dont_write_bytecode = True
import importlib.util  # noqa: E402

R3B_DIR = "{runs}/run3b/r3b"
PACK_V2 = "{data.paddock_data}/run3b/pack_v2"
TARGETS_LOCAL = "{data.paddock_data}/run3b/phase1_local/targets-v2"
NAV_CACHE = "{data.p3_renesas}/wajepa_tokens_v2"
V2 = "{data.paddock_data}/lead_inputs_v2"
OUT = "{data.paddock_data}/run3c/index"
NAV_LOGS = "{data.paddock_data}/phase0a-labels/openscene_navtrain_logs"
NAV_FACTS = "{data.paddock_data}/run3a-facts/navtrain/logs"
L1R1 = "{data.paddock_data}/navsim-l1r1/navsim"
SEED = 20261125
DS_CODE = {"navsim": 0, "lead": 2}
N_RULE = 20
SCAN_CAP = 300
W = 6


def load_r3b():
    if "r3b_data" in sys.modules:
        return sys.modules["r3b_data"]
    spec = importlib.util.spec_from_file_location("r3b_data", f"{R3B_DIR}/data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r3b_data"] = mod
    spec.loader.exec_module(mod)
    mod.PACK = PACK_V2
    return mod


def scene_list(R, ds, split):
    """Run 3B's lists (r3b/data.py Run3BData.__init__): pack positions in Run3BData order."""
    meta = R.Pack(ds).meta
    held = split == "heldout"
    if ds == "navsim":
        index = json.load(open(f"{TARGETS_LOCAL}/index.json"))
        tok = [e["token"] for e in index if e["source"] == "navsim" and bool(e["heldout"]) == held]
        pos = {m["token"]: i for i, m in enumerate(meta)}
        return [pos[t] for t in tok if t in pos]
    return [i for i, m in enumerate(meta) if bool(m["heldout"]) == held]


def ego_feats(e):  # run3c/part0/stats/stats_pass.py ego_feats, unchanged
    e = np.asarray(e, np.float64)
    speed = float(np.hypot(e[-1, 3], e[-1, 4]))
    cmd = int(np.argmax(e[-1, 7:11]))
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
    return speed, cmd, float(wrap(e[-1, 2] - e[-2, 2]) / 0.5)


# ------------------------------------------------------------------------------------------------------------------ scenes
def _scenes_chunk(args):
    ds, split, idx = args
    R = load_r3b()
    meta = R.Pack(ds).meta
    sl = scene_list(R, ds, split)
    egos = collections.OrderedDict()
    out = []
    for i in idx:
        j = sl[i]
        m = meta[j]
        if ds == "navsim":
            e = pickle.load(gzip.open(f"{NAV_CACHE}/{m['log']}/{m['token']}/drivejepa4v_feature.gz"))["ego_status"]
            w, g, sh = (2.0 if m["stop_both"] else 1.0), m["log"], False
        else:
            r = m["route"]
            if r not in egos:
                egos[r] = pickle.load(gzip.open(f"{V2}/ego_status/{r}.pkl.gz"))
                if len(egos) > 4:
                    egos.popitem(last=False)
            e = egos[r][(m["token"], bool(m["shifted"]))]
            w = (2.0 if m["stop_both"] else 1.0) * (4.0 if m["vru_path"] else 1.0)
            g, sh = r, bool(m["shifted"])
        sp, cmd, yw = ego_feats(e)
        out.append((int(i), j, m["token"], g, sp, cmd, yw, w, sh))
    return out


def scenes(split):
    os.makedirs(OUT, exist_ok=True)
    R = load_r3b()
    for ds in ("navsim", "lead"):
        p = f"{OUT}/scenes_{split}_{ds}.npz"
        if os.path.exists(p):
            print("exists", p)
            continue
        n = len(scene_list(R, ds, split))
        t0 = time.time()
        with Pool(W) as pool:
            rows = sum(pool.map(_scenes_chunk, [(ds, split, ch) for ch in np.array_split(np.arange(n), 48)]), [])
        rows.sort()
        assert [r[0] for r in rows] == list(range(n))
        gn = sorted({r[3] for r in rows})
        gid = {g: k for k, g in enumerate(gn)}
        d = dict(pack_i=np.array([r[1] for r in rows], np.int64), token=np.array([r[2] for r in rows]),
                 group=np.array([gid[r[3]] for r in rows], np.int32), group_names=np.array(gn),
                 speed=np.array([r[4] for r in rows]), cmd=np.array([r[5] for r in rows], np.int8), yaw=np.array([r[6] for r in rows]),
                 weight=np.array([r[7] for r in rows]), shifted=np.array([r[8] for r in rows]))
        if split == "train":  # equal to Part 0's per-scene arrays
            sys.path.insert(0, "{runs}/run3c/part0/stats")
            import aggregate as AG
            _, per, _, _, _ = AG.load_pass(ds)
            o = np.argsort(per["i"])
            for k_mine, k_p0 in (("speed", "speed"), ("cmd", "cmd"), ("yaw", "yaw05"), ("weight", "weight")):
                assert np.array_equal(d[k_mine], per[k_p0][o].astype(d[k_mine].dtype)), k_mine
            d["part0_equal"] = np.array(True)
        np.savez(p, **d)
        print(f"SCENES {split} {ds} {n} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- extract
def _extract_chunk(args):
    ds, idx = args
    R = load_r3b()
    pack = R.Pack(ds)
    sl = scene_list(R, ds, "train")
    ids, bits, n = [], [], []
    for i in idx:
        o = pack.blob(sl[i])
        ap = np.asarray(o["anchor_pool"], np.int16)
        red = np.asarray(o["red"][1:])
        b = ((red == 1).astype(np.uint8) | ((red >= 0).astype(np.uint8) << 1)
             | (np.asarray(o["stop"][1:], bool).astype(np.uint8) << 2))
        ids.append(ap)
        bits.append(b)
        n.append(len(ap))
    return np.concatenate(ids), np.concatenate(bits), np.asarray(n, np.int64)


def extract(ds):
    R = load_r3b()
    n = len(scene_list(R, ds, "train"))
    t0 = time.time()
    with Pool(W) as pool:
        parts = pool.map(_extract_chunk, [(ds, ch) for ch in np.array_split(np.arange(n), 48)])
    cnt = np.concatenate([p[2] for p in parts])
    off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    np.save(f"{OUT}/ext_{ds}_ids.npy", np.concatenate([p[0] for p in parts]))
    bits = np.concatenate([p[1] for p in parts])
    np.save(f"{OUT}/ext_{ds}_bits.npy", bits)
    np.save(f"{OUT}/ext_{ds}_off.npy", off)
    known_all = ((bits >> 1) & 1).all(1)
    red_any = ((bits & 1).any(1)) & known_all
    stop_any = ((bits >> 2) & 1).any(1)
    seg = np.repeat(np.arange(n), cnt)
    has_red = np.bincount(seg[red_any], minlength=n) > 0
    has_stop = np.bincount(seg[stop_any], minlength=n) > 0
    np.savez(f"{OUT}/ext_{ds}_flags.npz", has_red=has_red, has_stop=has_stop)
    print(f"EXTRACT {ds} scenes {n} rows {off[-1]} has_red {has_red.mean():.4f} has_stop {has_stop.mean():.4f} "
          f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------------------------- rules
class Cands:
    """matched partners of a scene under the v3 rule (exact): same command, |d speed| <= 0.5, |d yaw rate| <= 0.05, other group."""

    def __init__(self, sc):
        self.sp, self.yw, self.cmd, self.grp = sc["speed"], sc["yaw"], sc["cmd"], sc["group"]
        self.order, self.sorted_sp = {}, {}
        for c in np.unique(self.cmd):
            idx = np.where(self.cmd == c)[0]
            o = idx[np.argsort(self.sp[idx], kind="stable")]
            self.order[int(c)], self.sorted_sp[int(c)] = o, self.sp[o]

    def __call__(self, i):
        c = int(self.cmd[i])
        o, s = self.order[c], self.sorted_sp[c]
        lo, hi = np.searchsorted(s, self.sp[i] - 0.5, "left"), np.searchsorted(s, self.sp[i] + 0.5, "right")
        win = o[lo:hi]
        m = (np.abs(self.yw[win] - self.yw[i]) <= 0.05) & (self.grp[win] != self.grp[i]) & (np.abs(self.sp[win] - self.sp[i]) <= 0.5)
        return win[m]


def nonzero_pairs_int(d):  # Part 0b lossa.nonzero_pairs_int, unchanged
    N = len(d)
    if N < 2:
        return 0, 0
    code = ((d.astype(np.int32) + 1) * (3 ** np.arange(8))).sum(1)
    _, cnt = np.unique(code, return_counts=True)
    tot = N * (N - 1) // 2
    return tot, tot - int((cnt * (cnt - 1) // 2).sum())


_G = {}


def _rinit(ds):
    _G["cands"] = Cands(dict(np.load(f"{OUT}/scenes_train_{ds}.npz")))
    fl = np.load(f"{OUT}/ext_{ds}_flags.npz")
    _G["has_red"], _G["has_stop"] = fl["has_red"], fl["has_stop"]
    _G["ids"] = np.load(f"{OUT}/ext_{ds}_ids.npy", mmap_mode="r")
    _G["bits"] = np.load(f"{OUT}/ext_{ds}_bits.npy", mmap_mode="r")
    _G["off"] = np.load(f"{OUT}/ext_{ds}_off.npy")


def _sc(i):
    a, b = _G["off"][i], _G["off"][i + 1]
    return np.asarray(_G["ids"][a:b]), np.asarray(_G["bits"][a:b])


def pair_counts(i, p):
    """-> (red tot, red nz, stop tot, stop nz, n shared, n red-known shared) for scenes i, p."""
    ia_ids, ia_b = _sc(i)
    ib_ids, ib_b = _sc(p)
    _, ia, ib = np.intersect1d(ia_ids, ib_ids, assume_unique=True, return_indices=True)
    ba, bb = ia_b[ia], ib_b[ib]
    known = (((ba >> 1) & 1).all(1)) & (((bb >> 1) & 1).all(1))
    dr = (ba[known] & 1).astype(np.int8) - (bb[known] & 1).astype(np.int8)
    ds_ = ((ba >> 2) & 1).astype(np.int8) - ((bb >> 2) & 1).astype(np.int8)
    rt, rn = nonzero_pairs_int(dr)
    st, sn = nonzero_pairs_int(ds_)
    return rt, rn, st, sn, len(ia), int(known.sum())


def _rules_chunk(args):
    ds, idx = args
    has_red, has_stop = _G["has_red"], _G["has_stop"]
    res = []
    for i in idx:
        cand = _G["cands"](int(i))
        rng = np.random.default_rng([SEED, DS_CODE[ds], int(i), 7])
        order = cand[rng.permutation(len(cand))] if len(cand) else cand
        out = {}
        for kind, has in (("light", has_red), ("stop", has_stop)):
            pool = order if has[i] else order[has[order]]
            found, stats, scanned = [], [], 0
            for p in pool[:SCAN_CAP]:
                scanned += 1
                rt, rn, st, sn, n, nk = pair_counts(i, int(p))
                if (rn if kind == "light" else sn) > 0:
                    found.append(int(p))
                    stats.append((rt, rn, st, sn, n, nk))
                    if len(found) >= N_RULE:
                        break
            out[kind] = (found, stats, scanned, len(pool))
        res.append((int(i), len(cand), out))
    return res


def rules(ds):
    sc = dict(np.load(f"{OUT}/scenes_train_{ds}.npz"))
    t0 = time.time()
    n = len(sc["speed"])
    chunks = np.array_split(np.arange(n), 300)
    light = np.full((n, N_RULE), -1, np.int32)
    stop = np.full((n, N_RULE), -1, np.int32)
    cand_n = np.zeros(n, np.int64)
    scan = {"light": np.zeros((n, 2), np.int64), "stop": np.zeros((n, 2), np.int64)}
    pst = {"light": [], "stop": []}
    with Pool(W, initializer=_rinit, initargs=(ds,)) as pool:
        jobs = [(ds, ch) for ch in chunks]
        for k, res in enumerate(pool.imap_unordered(_rules_chunk, jobs)):
            for i, nc, out in res:
                cand_n[i] = nc
                for kind, arr in (("light", light), ("stop", stop)):
                    f, st, scanned, npool = out[kind]
                    arr[i, :len(f)] = f
                    scan[kind][i] = (scanned, npool)
                    pst[kind] += [(i,) + s for s in st]
            if k % 30 == 0:
                print(f"{ds} rules {k + 1}/{len(chunks)} {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(f"{OUT}/rules_{ds}.npz", light=light, stop=stop, cand_n=cand_n, scan_light=scan["light"], scan_stop=scan["stop"],
             stats_light=np.asarray(pst["light"], np.int64).reshape(-1, 7), stats_stop=np.asarray(pst["stop"], np.int64).reshape(-1, 7),
             scan_cap=SCAN_CAP, n_rule=N_RULE, seed=SEED)
    print(f"RULES_DONE {ds} {(time.time() - t0) / 60:.1f} min", flush=True)


def pct(a, q=(10, 50, 90)):
    a = np.asarray(a, np.float64)
    return [round(float(x), 4) for x in np.percentile(a, q)] if len(a) else None


def report():
    rep = dict(rule=("matched partners (same dataset, command, |dv| <= 0.5 m/s, |d yaw rate| <= 0.05 rad/s, different log/route) "
                     "with >= 1 shared-anchor pair whose double difference is non-zero on red light (colour known at all 8 steps in "
                     "both scenes) / stop sign"), scan_cap=SCAN_CAP, cap_per_scene=N_RULE, seed=SEED,
               part0b_pooled_nonzero=dict(red=dict(navsim=0.017, lead=0.041), stop=dict(navsim=0.034, lead=0.030)))
    for ds in ("navsim", "lead"):
        z = np.load(f"{OUT}/rules_{ds}.npz")
        fl = np.load(f"{OUT}/ext_{ds}_flags.npz")
        n = len(z["cand_n"])
        e = dict(scenes=n, scenes_with_ge1_partner=int((z["cand_n"] > 0).sum()), has_red_scenes=int(fl["has_red"].sum()),
                 has_stop_scenes=int(fl["has_stop"].sum()))
        for kind in ("light", "stop"):
            cnt = (z[kind] >= 0).sum(1)
            st = z[f"stats_{kind}"]
            # columns: i, red tot, red nz, stop tot, stop nz, n shared, n red-known shared
            sc = z[f"scan_{kind}"]
            ok = cnt > 0
            e[kind] = dict(scenes_with_ge1=int(ok.sum()), share_scenes=round(float(ok.mean()), 4),
                           partners_per_scene_p10_50_90_all_scenes=pct(cnt), partners_per_scene_p10_50_90_scenes_with_ge1=pct(cnt[ok]),
                           scenes_at_cap=int((cnt >= N_RULE).sum()), rule_pairs=int(len(st)),
                           scanned_p50_p90=pct(sc[:, 0], (50, 90)), scenes_hitting_scan_cap_without_filling=int(((sc[:, 0] >= SCAN_CAP) & (cnt < N_RULE)).sum()))
            for f, (ct, cn) in (("red", (1, 2)), ("stop", (3, 4))):
                tot, nz = st[:, ct].astype(np.float64), st[:, cn].astype(np.float64)
                m = tot > 0
                e[kind][f"{f}_nonzero_share_pooled"] = round(float(nz[m].sum() / max(tot[m].sum(), 1)), 4) if m.any() else None
                e[kind][f"{f}_nonzero_share_p10_50_90"] = pct(nz[m] / tot[m]) if m.any() else None
            e[kind]["shared_anchors_p10_50_90"] = pct(st[:, 5]) if len(st) else None
        rep[ds] = e
    json.dump(rep, open(f"{OUT}/rule_pairs_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------------------------------------------------------- epdms
def _epdms_file(fn):
    out = {}
    for r in pickle.load(open(fn, "rb"))["records"]:
        t = r["facts"]["today"]
        f = r["facts"]
        out[r["token"]] = (t[1:, 12].astype(np.float32), np.asarray(f["hit"][1:], bool) if "hit" in f else None,
                           np.asarray(f["metres"][1:], np.float32) if "metres" in f else None)
    return out


def epdms():
    R = load_r3b()
    pack = R.Pack("navsim")
    meta = pack.meta
    t0 = time.time()
    with Pool(W) as pool:
        recs = {}
        for d in pool.imap_unordered(_epdms_file, sorted(glob.glob(f"{NAV_FACTS}/*.pkl"))):
            recs.update(d)
    print(f"epdms records {len(recs)} {time.time() - t0:.0f}s", flush=True)
    off = [0]
    ys = []
    bad = collections.Counter()
    for j, m in enumerate(meta):
        o = pack.blob(j)
        n = len(o["a"])
        rec = recs.get(m["token"])
        if rec is None:
            bad["missing"] += 1
            y = np.full(n, np.nan, np.float32)
        else:
            y, hit, met = rec
            if len(y) != n:
                bad["len"] += 1
            if hit is not None and not np.array_equal(hit, np.asarray(o["hit"], bool)):
                bad["hit"] += 1
            if met is not None and not np.allclose(met, np.asarray(o["metres"], np.float32), atol=1e-4):
                bad["metres"] += 1
        ys.append(y)
        off.append(off[-1] + len(y))
    np.savez(f"{OUT}/navsim_epdms.npz", y=np.concatenate(ys).astype(np.float32), offsets=np.asarray(off, np.int64),
             token=np.array([m["token"] for m in meta]), source="run3a-facts/navtrain facts.today[1:, 12] (record row r+1 = pack row r)")
    json.dump(dict(samples=len(meta), mismatches=dict(bad), seconds=round(time.time() - t0)), open(f"{OUT}/navsim_epdms_check.json", "w"))
    print("EPDMS_DONE", len(meta), dict(bad), flush=True)


# ------------------------------------------------------------------------------------------------------------------- calib
def _calib_log(fn):
    sys.path.insert(0, "{runs}/enc6v_check")
    import enc6v as E
    import geom as G
    frames = pickle.load(open(fn, "rb"))
    log = os.path.basename(fn)[:-4]
    keys = []
    for f in frames:
        cams = f["cams"]
        k = tuple(tuple(np.round(np.concatenate([np.asarray(cams[c]["cam_intrinsic"], np.float64).ravel(), np.asarray(cams[c]["distortion"]).ravel(),
                                                 np.asarray(cams[c]["sensor2lidar_rotation"]).ravel(), np.asarray(cams[c]["sensor2lidar_translation"]).ravel()]), 9).tolist())
                  for c in E.NAV_CAMS) + (tuple(np.round(np.asarray(f["lidar2ego"]).ravel(), 9).tolist()),)
        keys.append(k)
    distinct = len(set(keys))
    f = frames[len(frames) // 2]
    cps, rays = [], []
    for c in E.NAV_CAMS:
        cal = {"intrinsic": np.asarray(f["cams"][c]["cam_intrinsic"], np.float64), "distortion": np.asarray(f["cams"][c]["distortion"], np.float64),
               "s2l_R": np.asarray(f["cams"][c]["sensor2lidar_rotation"], np.float64), "s2l_t": np.asarray(f["cams"][c]["sensor2lidar_translation"], np.float64)}
        cam = G.navsim_cam(cal, np.asarray(f["lidar2ego"], np.float64))
        cps.append(E.cam_params(cam, "nav", True))
        rays.append(E.token_rays(cam, "nav"))
    tok = {}
    for i, fr in enumerate(frames):
        if i < 3:
            continue
        lr = [[frames[j]["cams"][c]["data_path"] for j in range(i - 3, i + 1)] for c in ("CAM_L1", "CAM_R1")]
        tok[fr["token"]] = lr
    return log, distinct, np.stack(cps).astype(np.float32), np.stack(rays).astype(np.float32), tok, np.asarray(f["lidar2ego"])


def calib():
    sys.path.insert(0, "{runs}/enc6v_check")
    import enc6v as E
    t0 = time.time()
    files = sorted(glob.glob(f"{NAV_LOGS}/*.pkl"))
    logs, cps, rays, dist, l2e_id = [], [], [], {}, 0
    lr = {}
    with Pool(W) as pool:
        for log, distinct, cp, ry, tok, l2e in pool.imap(_calib_log, files):
            dist[log] = distinct
            li = len(logs)
            logs.append(log)
            cps.append(cp)
            rays.append(ry)
            l2e_id += int(np.allclose(l2e, np.eye(4)))
            for t, paths in tok.items():
                ex = [[os.path.exists(f"{L1R1}/{p}") for p in row] for row in paths]
                lr[t] = (li, paths, np.asarray(ex, bool))
    np.savez(f"{OUT}/nav_calib.npz", logs=np.array(logs), cp=np.stack(cps), rays=np.stack(rays))
    pickle.dump(lr, open(f"{OUT}/nav_lr.pkl", "wb"))
    rig = next(iter(pickle.load(open("{data.paddock_data}/enc6v_check/lead/lead_rigs.pkl", "rb"))["rigs"].values()))
    lcams = [E.lead_cam(rig[k]) for k in E.LEAD_CAMS]
    np.savez(f"{OUT}/lead_rig.npz", cp=np.stack([E.cam_params(c, "squash-e") for c in lcams]).astype(np.float32),
             rays=np.stack([E.token_rays(c, "squash-e") for c in lcams]).astype(np.float32), cams=np.array(E.LEAD_CAMS),
             rig=json.dumps(rig))
    exists = np.stack([v[2] for v in lr.values()])
    rep = dict(logs=len(logs), logs_calib_not_constant=int(sum(1 for v in dist.values() if v > 1)),
               max_distinct_calib_in_a_log=int(max(dist.values())), lidar2ego_identity_logs=l2e_id, tokens=len(lr),
               l1r1_images_present_share=round(float(exists.mean()), 4), seconds=round(time.time() - t0))
    json.dump(rep, open(f"{OUT}/calib_check.json", "w"), indent=1)
    print("CALIB_DONE", rep, flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "scenes":
        scenes(sys.argv[2] if len(sys.argv) > 2 else "train")
    elif what == "extract":
        extract(sys.argv[2])
    elif what == "rules":
        rules(sys.argv[2])
    elif what == "report":
        report()
    elif what == "epdms":
        epdms()
    elif what == "calib":
        calib()

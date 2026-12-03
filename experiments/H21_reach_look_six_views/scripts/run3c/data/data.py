"""Run 3C data (spec v3 run3c/CLAUDE.md; contract run3c/CONTRACT.md). One dataset item = a PAIR of samples (a scene and its matched
partner); the batch sampler yields 32 pair descriptors per step (16 NAVSIM + 16 LEAD pairs; per dataset the first 2 light rule pairs and
the next 2 stop rule pairs when that dataset has rule partners); collate flattens to 64 samples, partner of position i = i ^ 1.

Sources (read only): Run 3B's packs (pack_v2, r3b/data.py Pack / draw / scorer_rows / anchors), Phase 1 targets-v2 rows (NAVSIM image
paths), wajepa_tokens_v2 feature + agent_targets (NAVSIM ego_status, D targets, as run3b_data2), lead_inputs_v2 routes + ego_status
(LEAD records, D targets via run3b_data2.lead_det), lead360 zips on the HDD (LEAD strips, never extracted), navsim-l1r1 (NAVSIM L1/R1),
Part 0b teacher files (d_min 1.0) and LEAD loss-B targets, and run3c/index (scenes, rule pairs, NAVSIM EPDMS, calibration).

Image rule: frame_ok (6, 4) marks real images; a missing frame takes the nearest present frame of the same view (the later one on a
tie), never black; a view with no frame is zeros with view_ok False (and cp[:, 28] = 0).
Shared anchors (loss A): anchors in both scenes' pools; per anchor d(k) = y(s1, k) - y(s2, k) over 8 steps and the 9 loss-A facts.
An anchor is informative when d != 0 at some step on a binary fact (hit, off road, left the route, stop sign, wrong way, red light
with the colour known at all 8 steps in both scenes). The number facts are left out of this test: their scaled values differ by
> 0.05 on almost every shared anchor (check_data first pass: 185 of 187, 159 of 159), so they would make every anchor informative. Draw (deterministic in pair_id, identical for both samples): up to half of
N_SHARED from informative anchors (rule pair: the anchors with d != 0 on the pair's rule first), the rest from the others, topped up
from whichever is left; sorted by anchor id. Pool rows: [expert] + shared (anchor order) + look-alikes (Run 3B's draw, cap N_LOOK,
rows whose anchor is shared dropped), padded to 1 + 128.
Importance weight (spec "Keeping the learned rate true"): for every sample, w_rule = q / (f_ord q + f_light r_light + f_stop r_stop),
q = the ordinary sampler's probability of the scene (Run 3B's weight, scenes with >= 1 matched partner), r = 1 / (number of scenes with
a rule partner of that kind) for scenes in that list else 0, f = the rule shares of that dataset's 16 pairs. (The partner's own
draw probability is not modelled: every sample, primary or partner, gets its own scene's weight.)"""
import gzip
import importlib.util
import json
import os
import pickle
import sys
import zipfile
from collections import OrderedDict

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
for _p in ("{runs}/run3b/v2/data", "{runs}/run3b/r3b", "{runs}/run3a-adapted",
           "{data.drivejepa_tree}/navsim_v2"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

R3B_DIR = "{runs}/run3b/r3b"
PACK_V2 = "{data.paddock_data}/run3b/pack_v2"
TARGETS_LOCAL = "{data.paddock_data}/run3b/phase1_local/targets-v2"
NAV_CACHE = "{data.p3_renesas}/wajepa_tokens_v2"
MC_ROOT = "{data.p3_renesas}/train_metric_cache_v2_pruned"
V2 = "{data.paddock_data}/lead_inputs_v2"
P1_IMG = "{data.paddock_data}/phase1-images/navsim"
L1R1 = "{data.paddock_data}/navsim-l1r1/navsim"
IDX = "{data.paddock_data}/run3c/index"
TEACH = "{data.paddock_data}/run3c/part3_v33/teachers/{ds}_dmin1.0.npz"   # v3.3: ranked by the pick score on true facts (T4 files: part0b/teachers)
LEAD_TGT = "{data.paddock_data}/run3c/part0b/lead_target/targets.npz"
OVERLAP = "{runs}/run3a/facts/lead/carla/lead360_overlap.json"
NAV, LEAD = 0, 2
DS_CODE = {"navsim": NAV, "lead": LEAD}
N_LOOK, N_SHARED, DRAW_PER = 64, 64, 16
N_POOL = 129
SEED_DRAW = 20261125
P1_SLOTS = (3, 1, 0, 2)          # Phase 1 image rows L0 F0 R0 B0 -> slots B0 F0 L0 R0 (0..3)
LEAD_CAMS = (5, 2, 1, 3, 6, 4)   # slots B0 F0 L0 R0 L1 R1 (enc6v LEAD_CAMS)
FACTS_BIN = ("hit", "offroad", "left_route", "stop", "wrong_way")


def load_r3b():
    if "r3b_data" in sys.modules:
        return sys.modules["r3b_data"]
    spec = importlib.util.spec_from_file_location("r3b_data", f"{R3B_DIR}/data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r3b_data"] = mod
    spec.loader.exec_module(mod)
    mod.PACK = PACK_V2
    return mod


R3B = load_r3b()


def load_gz(p):
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def draw_lookalike(o, anch, rng, navsim, cap=N_LOOK):
    """r3b/data.py draw() (Run 3B's balanced draw: per yes/no fact up to DRAW_PER failing rows and, for each, its nearest passing
    row), the union capped at `cap` instead of 128. Line for line otherwise."""
    n = len(o["a"])
    pool = np.arange(1, n)
    xy = anch[o["anchor_pool"].astype(np.int64)][:, :, :2]
    chosen = []
    for k in R3B.FACTS_YN:
        if k == "comfort" and not navsim:
            continue
        fail = R3B.yes_no(o, k)[1:].any(1)
        F, Pp = pool[fail], pool[~fail]
        if not len(F):
            continue
        f = rng.choice(F, min(DRAW_PER, len(F)), replace=False)
        chosen += f.tolist()
        if len(Pp):
            d = np.linalg.norm(xy[f - 1][:, None] - xy[Pp - 1][None], axis=-1).mean(-1)
            taken = set()
            for i in range(len(f)):
                for j in np.argsort(d[i], kind="stable"):
                    if Pp[j] not in taken:
                        taken.add(int(Pp[j]))
                        break
            chosen += sorted(taken)
    u = np.unique(np.asarray(chosen, np.int64))
    if len(u) > cap:
        u = np.sort(rng.choice(u, cap, replace=False))
    return u


def lossa_y(o, rows):
    """the 9 loss-A facts for pack rows: bin (n, 6, 8) [hit offroad left_route stop wrong_way red], red_known_all (n,), cont (n, 3, 8)."""
    b = np.stack([np.asarray(o[k][rows], bool) for k in FACTS_BIN] + [np.asarray(o["red"][rows]) == 1], 1)
    known = (np.asarray(o["red"][rows]) >= 0).all(1)
    ttc = np.asarray(o["ttc"][rows], np.float32)
    clo = np.minimum(np.nan_to_num(ttc, nan=4.0, posinf=4.0), 4.0) / 4.0
    cut = np.minimum(np.nan_to_num(np.asarray(o["cutin_brake"][rows], np.float32), nan=0.0, posinf=8.0), 8.0) / 8.0
    lan = np.minimum(np.abs(np.asarray(o["lane_off"][rows], np.float32)), 2.0) / 2.0
    return b, known, np.stack([clo, cut, lan], 1)


GATES = ("hit", "offroad", "left_route", "stop")   # + red == 1: Run 3B's T4 penalty facts (r3b/score.py PEN) = the v3.1 clean rule (v3.3 teachers use 6; see run notes)


def fails_gate(o, rows):
    """stored pack labels: rows (n,) pack rows -> (n,) bool, True if any gate is set at any of the 8 steps."""
    rows = np.asarray(rows, np.int64)
    f = np.zeros(len(rows), bool)
    for k in GATES:
        f |= np.asarray(o[k])[rows].astype(bool).any(-1)
    f |= (np.asarray(o["red"])[rows] == 1).any(-1)
    return f


def bad_set(o_s, partner_anchors):
    """v3.1 loss C: the partner's teacher anchors that are labelled in scene s's pool AND fail a gate under s's stored labels.
    partner_anchors (n,) global anchor ids -> (bad anchor ids (m,), info). Unlabelled-in-s or clean-in-s anchors are never bad."""
    a = np.asarray(o_s["anchor_pool"], np.int64)                      # pack row r >= 1 <-> anchor_pool[r - 1]
    pos = {int(x): r + 1 for r, x in enumerate(a)}
    rows = [(int(x), pos.get(int(x))) for x in np.asarray(partner_anchors, np.int64)]
    lab = [(x, r) for x, r in rows if r is not None]
    fail = fails_gate(o_s, [r for _, r in lab]) if lab else np.zeros(0, bool)
    bad = np.asarray([x for (x, _), f in zip(lab, fail) if f], np.int64)
    return bad, dict(n_partner=len(rows), n_labelled=len(lab), n_bad=int(len(bad)))


def shared_draw(o1, o2, rng, rule, n_shared=N_SHARED):
    """-> (anchor ids sorted, rows in s1, rows in s2, info) for the pair's shared anchors (see module doc)."""
    a1, a2 = np.asarray(o1["anchor_pool"], np.int64), np.asarray(o2["anchor_pool"], np.int64)
    common, i1, i2 = np.intersect1d(a1, a2, assume_unique=True, return_indices=True)
    if len(common) == 0:
        return common, i1 + 1, i2 + 1, dict(n_common=0, n_inf=0, n_rule_inf=0)
    r1, r2 = i1 + 1, i2 + 1
    b1, k1, c1 = lossa_y(o1, r1)
    b2, k2, c2 = lossa_y(o2, r2)
    db = b1.astype(np.int8) - b2.astype(np.int8)                 # (n, 6, 8)
    known = k1 & k2
    db[:, 5] *= known[:, None]                                    # red only where known in both scenes
    inf = (db != 0).any((1, 2))   # binary facts only (the number facts differ by > 0.05 on ~all shared anchors: no preference)
    if rule == "light":
        rinf = (db[:, 5] != 0).any(1)
    elif rule == "stop":
        rinf = (db[:, 3] != 0).any(1)
    else:
        rinf = np.zeros(len(common), bool)
    idx = np.arange(len(common))
    pr = rng.permutation(idx[rinf])
    po = rng.permutation(idx[inf & ~rinf])
    pn = rng.permutation(idx[~inf])
    half = n_shared // 2
    first = np.concatenate([pr, po])[:max(half, min(len(pr), n_shared))]
    rest = pn[:n_shared - len(first)]
    pick = np.concatenate([first, rest])
    if len(pick) < n_shared:  # top up from what is left (informative beyond the half)
        left = np.setdiff1d(np.concatenate([pr, po]), first, assume_unique=False)
        pick = np.concatenate([pick, rng.permutation(left)[:n_shared - len(pick)]])
    pick = np.sort(pick.astype(np.int64))                          # anchor order (common is sorted)
    info = dict(n_common=int(len(common)), n_inf=int(inf.sum()), n_rule_inf=int(rinf.sum()),
                n_rule_inf_drawn=int(rinf[pick].sum()), n_drawn=int(len(pick)))
    return common[pick], r1[pick], r2[pick], info


class Run3CData(torch.utils.data.Dataset):
    """split 'train' or 'heldout'. Items: pair descriptors (ds_code, i, j, rule, pair_id) -> [sample_i, sample_j]; i, j = scene indices
    within the dataset's scene list (index/scenes_{split}_{ds}.npz order = Run 3B's Run3BData order)."""

    def __init__(self, split="train", n_look=N_LOOK, n_shared=N_SHARED):
        import run3b_data2 as D2
        from phase1.data.dataset import Phase1Dataset
        self.D2 = D2
        self.split, self.n_look, self.n_shared = split, n_look, n_shared
        self.packs = {NAV: R3B.Pack("navsim"), LEAD: R3B.Pack("lead")}
        self.sc = {DS_CODE[ds]: dict(np.load(f"{IDX}/scenes_{split}_{ds}.npz")) for ds in ("navsim", "lead")}
        cfg = dict(D2.P1_CFG)
        cfg["paths"] = dict(cfg["paths"], targets=TARGETS_LOCAL)
        self.p1 = Phase1Dataset("navsim", cfg, split=split)
        index = json.load(open(f"{TARGETS_LOCAL}/index.json"))
        held = split == "heldout"
        p1_tokens = [e["token"] for e in index if e["source"] == "navsim" and bool(e["heldout"]) == held]
        pos = {t: k for k, t in enumerate(p1_tokens)}
        self.p1_k = np.array([pos[str(t)] for t in self.sc[NAV]["token"]], np.int64)   # Run3BData.nav k
        self.a8, self.a9 = R3B.anchors()
        nc = np.load(f"{IDX}/nav_calib.npz")
        self.nav_cp, self.nav_rays = nc["cp"], nc["rays"]
        self.nav_lr = pickle.load(open(f"{IDX}/nav_lr.pkl", "rb"))
        lr = np.load(f"{IDX}/lead_rig.npz")
        self.lead_cp, self.lead_rays = lr["cp"], lr["rays"]
        ep = np.load(f"{IDX}/navsim_epdms.npz")
        self.y = {NAV: (ep["y"], ep["offsets"])}
        lt = np.load(LEAD_TGT)
        self.y[LEAD] = (lt["target_main"], lt["offsets"])
        self.teach = {}
        for ds, code in (("navsim", NAV), ("lead", LEAD)):
            z = dict(np.load(TEACH.format(ds=ds)))   # arrays read once (indexing an NpzFile re-reads the array every time)
            meta = self.packs[code].meta
            keyf = (lambda m: m["token"]) if code == NAV else (lambda m: (m["token"], bool(m["shifted"])))
            want = {keyf(meta[int(j)]): s for s, j in enumerate(self.sc[code]["pack_i"])}
            tk = z["token"] if code == NAV else list(zip(z["token"], z["shifted"]))
            rows = {}
            for r, t in enumerate(tk):
                key = str(t) if code == NAV else (str(t[0]), bool(t[1]))
                if key in want:
                    rows[want[key]] = (z["anchors"][r].astype(np.int64), int(z["n"][r]), z["rows"][r].astype(np.int64))
            self.teach[code] = rows
        # v3.1: expert clean flag (all 5 gates pass under the scene's stored labels), computed once in the index (scene-list order)
        self.expert_clean = {}
        for ds, code in (("navsim", NAV), ("lead", LEAD)):
            f = f"{IDX}/expert_clean_{ds}.npz" if split == "train" else f"{IDX}/expert_clean_heldout_{ds}.npz"
            c = np.load(f)["clean"].astype(bool)
            assert len(c) == len(self.sc[code]["pack_i"]), (f, len(c), len(self.sc[code]["pack_i"]))
            self.expert_clean[code] = c
        ov = json.load(open(OVERLAP))["routes"]
        self.zrel = {k.split("/")[-1][:-4]: k for k in ov}
        self.w = {}
        self._routes, self._egos, self._zips = OrderedDict(), OrderedDict(), OrderedDict()

    def set_weights(self, w):  # {ds_code: dict(q, r_light, r_stop, w_rule) arrays over scenes} (from the sampler)
        self.w = w

    def __len__(self):
        return sum(len(s["pack_i"]) for s in self.sc.values())

    # ------------------------------------------------------------------ caches
    def _route(self, name):
        if name not in self._routes:
            self._routes[name] = load_gz(f"{V2}/routes/{name}")["records"]
            if len(self._routes) > 8:
                self._routes.popitem(last=False)
        return self._routes[name]

    def _ego(self, route):
        if route not in self._egos:
            self._egos[route] = load_gz(f"{V2}/ego_status/{route}.pkl.gz")
            if len(self._egos) > 8:
                self._egos.popitem(last=False)
        return self._egos[route]

    def _zip(self, path):
        if path not in self._zips:
            self._zips[path] = zipfile.ZipFile(path)
            if len(self._zips) > 6:
                self._zips.popitem(last=False)[1].close()
        return self._zips[path]

    # ------------------------------------------------------------------ images
    @staticmethod
    def fill(images, ok):
        """images (6, 4, 3, H, W) uint8, ok (6, 4) -> missing frames take the nearest present frame of the view (later on a tie)."""
        view_ok = ok.any(1)
        for v in range(6):
            if not view_ok[v]:
                images[v] = 0
                continue
            pres = np.where(ok[v])[0]
            for t in range(4):
                if not ok[v, t]:
                    d = np.abs(pres - t) * 2 - (pres > t)          # nearest, later wins ties
                    images[v, t] = images[v, pres[np.argmin(d)]]
        return images, view_ok

    def nav_images(self, p1_paths, token):
        out = np.zeros((6, 4, 3, 256, 512), np.uint8)
        ok = np.zeros((6, 4), bool)
        for s, pc in enumerate(P1_SLOTS):
            for t in range(4):
                im = cv2.imread(f"{P1_IMG}/{p1_paths[pc][t]}", cv2.IMREAD_COLOR)
                if im is not None:
                    out[s, t] = im[:, :, ::-1].transpose(2, 0, 1)
                    ok[s, t] = True
        li, paths, ex = self.nav_lr[token]
        for v, s in enumerate((4, 5)):
            for t in range(4):
                if ex[v, t]:
                    im = cv2.imread(f"{L1R1}/{paths[v][t]}", cv2.IMREAD_COLOR)
                    if im is not None:
                        out[s, t] = im[:, :, ::-1].transpose(2, 0, 1)
                        ok[s, t] = True
        out, view_ok = self.fill(out, ok)
        return out, ok, view_ok, li

    def lead_images(self, r):
        im = r["images"]
        out = np.zeros((6, 4, 3, 256, 512), np.uint8)
        ok = np.zeros((6, 4), bool)
        zf = self._zip(im["archive"])
        for t, mem in enumerate(im["members"]):
            try:
                st = cv2.imdecode(np.frombuffer(zf.read(mem), np.uint8), cv2.IMREAD_COLOR)
            except KeyError:
                st = None
            if st is None or st.shape[:2] != (384, 2304):
                continue
            for s, k in enumerate(LEAD_CAMS):
                tile = st[:, (k - 1) * 384:k * 384]
                out[s, t] = cv2.resize(tile, (512, 256), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].transpose(2, 0, 1)
                ok[s, t] = True
        out, view_ok = self.fill(out, ok)
        return out, ok, view_ok

    # ------------------------------------------------------------------ one sample
    def _base(self, code, i):
        sc = self.sc[code]
        j = int(sc["pack_i"][i])
        m = self.packs[code].meta[j]
        o = self.packs[code].blob(j)
        if code == NAV:
            r = self.p1.row(int(self.p1_k[i]))
            assert r["token"] == m["token"]
            images, fok, vok, li = self.nav_images(r["images"], m["token"])
            cp, rays = self.nav_cp[li].copy(), self.nav_rays[li]
            base = f"{NAV_CACHE}/{m['log']}/{m['token']}"
            ego = np.asarray(load_gz(f"{base}/drivejepa4v_feature.gz")["ego_status"], np.float32)
            det = load_gz(f"{base}/agent_targets.gz")
            det = {k: torch.as_tensor(v) for k, v in det.items()}
            expert = np.asarray(o["human"], np.float32)
            lmeta = dict(ds=NAV, token=m["token"], mc=f"{MC_ROOT}/{m['log']}/unknown/{m['token']}/metric_cache.pkl")
            group = m["log"]
        else:
            r = self._route(m["v2_file"])[m["v2_i"]]
            assert r["token"] == m["token"] and bool(r["shifted"]) == m["shifted"]
            images, fok, vok = self.lead_images(r)
            cp, rays = self.lead_cp.copy(), self.lead_rays
            ego = np.asarray(self._ego(r["route"])[(r["token"], bool(r["shifted"]))], np.float32)
            det = self.D2.lead_det(r["boxes"])
            expert = np.asarray(r["ego_future"], np.float32)
            lmeta = dict(ds=LEAD, token=m["token"], zrel=self.zrel[m["route"]], frame=int(m["token"].split("#")[1]), shifted=m["shifted"])
            group = r["route"]
        cp[:, 28] = vok.astype(np.float32)
        return j, m, o, dict(images=torch.from_numpy(images), frame_ok=torch.from_numpy(fok), view_ok=torch.from_numpy(vok),
                             cp=torch.from_numpy(cp.astype(np.float32)), rays=torch.from_numpy(np.ascontiguousarray(rays, np.float32)),
                             ego_status=torch.from_numpy(ego), expert=torch.from_numpy(expert),
                             R=torch.as_tensor(np.asarray(o["expert_metres"], np.float32)), ntg=bool(o["nothing_to_gain"]),
                             det=det, label_meta=lmeta), group

    def _pool(self, code, j, o, shared_rows, shared_anchor, look_rng):
        anch = self.a8 if code == NAV else self.a9
        look = draw_lookalike(o, anch, look_rng, code == NAV, self.n_look)
        look = look[~np.isin(o["anchor_pool"][look - 1], shared_anchor)]
        rows = np.concatenate([shared_rows, look]).astype(np.int64)
        paths, valid, f, a, b = R3B.scorer_rows(o, rows, anch, code == NAV)
        assert len(paths) == N_POOL
        n = 1 + len(rows)
        y_all, off = self.y[code]
        y = np.zeros(N_POOL, np.float32)
        y[:n] = y_all[off[j] + np.r_[0, rows]]
        anchor = np.full(N_POOL, -1, np.int32)
        anchor[1:n] = o["anchor_pool"][rows - 1]
        kind = np.full(N_POOL, -1, np.int8)
        kind[0] = 0
        kind[1:1 + len(shared_rows)] = 2
        kind[1 + len(shared_rows):n] = 1
        slots = np.full(N_SHARED, -1, np.int32)
        slots[:len(shared_rows)] = np.arange(1, 1 + len(shared_rows))
        return dict(pool_paths=torch.as_tensor(paths), pool_valid=torch.as_tensor(valid), pool_anchor=torch.as_tensor(anchor),
                    pool_kind=torch.as_tensor(kind), pool_facts={k: torch.as_tensor(v) for k, v in f.items()},
                    pool_y=torch.as_tensor(y), pool_a=torch.as_tensor(a), pool_b=torch.as_tensor(b),
                    shared_slots=torch.as_tensor(slots), n_shared=int(len(shared_rows)), pool_rows=rows)

    def _teachers(self, code, i):
        out = np.zeros((4, 8, 3), np.float32)
        t = self.teach[code].get(int(i))
        if t is None:
            return torch.from_numpy(out), 0
        anchors, n, _ = t
        anch = self.a8 if code == NAV else self.a9
        out[:n] = anch[anchors[:n]]
        return torch.from_numpy(out), n

    def __getitem__(self, desc):
        code, i, jj, rule, pair_id = desc
        out = []
        bases = [self._base(code, int(i)), self._base(code, int(jj))]
        o1, o2 = bases[0][2], bases[1][2]
        rng = np.random.default_rng([SEED_DRAW, int(pair_id)])
        common, rows1, rows2, info = shared_draw(o1, o2, rng, rule, self.n_shared)
        anch = self.a8 if code == NAV else self.a9
        for side, ((j, m, o, s, group), sc_i, rows) in enumerate(zip(bases, (int(i), int(jj)), (rows1, rows2))):
            pool = self._pool(code, j, o, rows, common, np.random.default_rng([SEED_DRAW, int(pair_id), side + 1]))
            s.update(pool)
            s["teachers"], s["n_teach"] = self._teachers(code, sc_i)
            # v3.1 loss C: the partner's teachers that fail a gate in THIS scene (stored labels); expert gating flag
            sc_p = (int(i), int(jj))[1 - side]
            tp = self.teach[code].get(sc_p)
            p_anch = tp[0][:tp[1]] if tp is not None else np.zeros(0, np.int64)
            bad, binfo = bad_set(o, p_anch)
            bp = np.zeros((4, 8, 3), np.float32)
            bp[:len(bad)] = anch[bad]
            s["bad_paths"], s["n_bad"] = torch.from_numpy(bp), int(len(bad))
            s["expert_clean"] = bool(self.expert_clean[code][sc_i])
            s["bad_info"] = dict(binfo, bad_anchors=bad.tolist(), partner_anchors=np.asarray(p_anch).tolist())
            wq = self.w.get(code)
            s["meta"] = dict(ds=code, token=m["token"], group=group, pack_i=j, scene_i=sc_i, pair_id=int(pair_id), rule=rule,
                             side=side, shared=info, shifted=bool(m.get("shifted", False)),
                             q=float(wq["q"][sc_i]) if wq else None, r_light=float(wq["r_light"][sc_i]) if wq else None,
                             r_stop=float(wq["r_stop"][sc_i]) if wq else None, w_rule=float(wq["w_rule"][sc_i]) if wq else 1.0)
            out.append(s)
        return out


def collate(items):
    """list of pairs -> batch of 64 (pair order kept, partner of i = i ^ 1)."""
    S = [s for pair in items for s in pair]
    st = lambda k: torch.stack([s[k] for s in S])  # noqa: E731
    out = {k: st(k) for k in ("images", "frame_ok", "view_ok", "cp", "rays", "ego_status", "expert", "R", "teachers", "pool_paths",
                              "pool_valid", "pool_anchor", "pool_kind", "pool_y", "pool_a", "pool_b", "shared_slots", "bad_paths")}
    out["n_bad"] = torch.tensor([s["n_bad"] for s in S])
    out["expert_clean"] = torch.tensor([s["expert_clean"] for s in S])
    out["bad_info"] = [s["bad_info"] for s in S]
    out["pool_facts"] = {k: torch.stack([s["pool_facts"][k] for s in S]) for k in S[0]["pool_facts"]}
    out["det"] = {k: torch.stack([s["det"][k] for s in S]) for k in S[0]["det"]}
    out["ntg"] = torch.tensor([s["ntg"] for s in S])
    out["n_teach"] = torch.tensor([s["n_teach"] for s in S])
    out["n_shared"] = torch.tensor([s["n_shared"] for s in S])
    out["ds"] = torch.tensor([s["meta"]["ds"] for s in S])
    out["w_rule"] = torch.tensor([s["meta"]["w_rule"] for s in S], dtype=torch.float32)
    out["rule"] = [s["meta"]["rule"] for s in S]
    out["label_meta"] = [s["label_meta"] for s in S]
    out["meta"] = [s["meta"] for s in S]
    out["partner"] = torch.arange(len(S)) ^ 1
    return out


class Cands:
    """matched partners under the v3 rule (exact): same command, |d speed| <= 0.5 m/s, |d yaw rate| <= 0.05 rad/s, other group."""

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


class PairBatchSampler(torch.utils.data.Sampler):
    """per step: per dataset 16 pairs; train: first n_light light rule pairs, then n_stop stop rule pairs (if the dataset has rule
    partners; else ordinary), then ordinary pairs (scene ~ Run 3B's weight among scenes with >= 1 matched partner, partner uniform among
    its matched partners); heldout: ordinary only. Deterministic in (seed, step). Yields lists of 32 pair descriptors."""

    def __init__(self, data, steps, seed=0, start=0, pairs_per_ds=16, n_light=2, n_stop=2):
        self.data, self.steps, self.seed, self.start = data, steps, seed, start
        self.ppd = pairs_per_ds
        train = data.split == "train"
        self.cands, self.q, self.rules, self.n_rule = {}, {}, {}, {}
        w = {}
        for ds, code in (("navsim", NAV), ("lead", LEAD)):
            sc = data.sc[code]
            C = Cands(sc)
            self.cands[code] = C
            n = len(sc["speed"])
            if train and os.path.exists(f"{IDX}/rules_{ds}.npz"):
                z = np.load(f"{IDX}/rules_{ds}.npz")
                has = z["cand_n"] > 0
                lists = {k: z[k] for k in ("light", "stop")}
            else:
                has = np.array([len(C(i)) > 0 for i in range(n)])
                lists = {k: np.full((n, 1), -1, np.int32) for k in ("light", "stop")}
            q = sc["weight"] * has
            q = q / q.sum()
            self.q[code] = q
            rl = {}
            for k, nk in (("light", n_light if train else 0), ("stop", n_stop if train else 0)):
                scenes = np.where((lists[k] >= 0).any(1))[0]
                self.rules[(code, k)] = (scenes, lists[k])
                self.n_rule[(code, k)] = nk if len(scenes) else 0
                rl[k] = np.zeros(n)
                if len(scenes):
                    rl[k][scenes] = 1.0 / len(scenes)
            fl, fs = self.n_rule[(code, "light")] / self.ppd, self.n_rule[(code, "stop")] / self.ppd
            fo = 1.0 - fl - fs
            den = fo * q + fl * rl["light"] + fs * rl["stop"]
            wr = np.divide(q, den, out=np.ones(n), where=den > 0)
            w[code] = dict(q=q, r_light=rl["light"], r_stop=rl["stop"], w_rule=wr, f=(fo, fl, fs))
        data.set_weights(w)
        self.w = w

    def batch(self, b):
        out = []
        for ds_i, code in enumerate((NAV, LEAD)):
            rng = np.random.default_rng([self.seed, 11, int(b), code])
            slot = 0
            for kind in ("light", "stop"):
                scenes, lists = self.rules[(code, kind)]
                for _ in range(self.n_rule[(code, kind)]):
                    i = int(rng.choice(scenes))
                    ps = lists[i][lists[i] >= 0]
                    out.append((code, i, int(rng.choice(ps)), kind, int(b) * 64 + ds_i * 32 + slot))
                    slot += 1
            q = self.q[code]
            while slot < self.ppd:
                i = int(rng.choice(len(q), p=q))
                c = self.cands[code](i)
                if not len(c):
                    continue
                out.append((code, i, int(rng.choice(c)), "", int(b) * 64 + ds_i * 32 + slot))
                slot += 1
        return out

    def __iter__(self):
        for b in range(self.start, self.steps):
            yield self.batch(b)

    def __len__(self):
        return self.steps - self.start


def lidar2img_from_cp(cp):
    """cp (..., 6, 29) -> (..., 6, 4, 4) pinhole ego -> processed-image pixel (pixel centres), distortion ignored. For auxiliary
    users that take a lidar2img (e.g. the agent decoder's ray code); the looks use enc6v.project_t."""
    cp = torch.as_tensor(cp, dtype=torch.float32)
    sh = cp.shape[:-1]
    R = cp[..., :9].reshape(*sh, 3, 3)
    t = cp[..., 9:12]
    fx, sk, cx, fy, cy = (cp[..., 12 + k] for k in range(5))
    r0, sx, sy = cp[..., 23], cp[..., 24], cp[..., 25]
    K = torch.zeros(*sh, 3, 3)
    K[..., 0, 0], K[..., 0, 1], K[..., 0, 2] = fx * sx, sk * sx, (cx + 0.5) * sx - 0.5
    K[..., 1, 1], K[..., 1, 2] = fy * sy, (cy + 0.5 - r0) * sy - 0.5
    K[..., 2, 2] = 1.0
    M = torch.zeros(*sh, 4, 4)
    M[..., :3, :3] = K @ R
    M[..., :3, 3] = (K @ t[..., None])[..., 0]
    M[..., 3, 3] = 1.0
    return M

"""Run 3C Part 0b item 1 (spec v2, run3c/CLAUDE.md): shared pool anchors between matched training scenes, and how often the
double difference of a fact is non-zero over pairs of those anchors (the signal loss A would train on).

Samples  Run 3B's training side, the same scene lists and order as Part 0's stats_pass.py (NAVSIM: Phase 1 targets-v2 navsim
         tokens not held out that are in the pack; LEAD: pack_v2 meta heldout False). Per-sample speed, command, yaw rate and
         group (NAVSIM log / LEAD route) are Part 0's (run3c/part0/stats/stats_pass.py ego_feats: speed = |(vx, vy)| of the last
         ego_status row, command = argmax of its 4-way one-hot, yaw rate = wrapped heading(t) - heading(t - 0.5 s) over 0.5 s;
         loaded with aggregate.load_pass).
Partners v2 rule (Decided, "Matched pairs"): same dataset, same command, |d speed| <= 0.5 m/s, |d yaw rate| <= 0.05 rad/s, a
         different group. Up to 20 drawn without replacement, rng default_rng([20261125, ds_code, i]).
Anchors  pool rows 1.. of the pack blob, row r <-> anchor_pool[r - 1] (r3b/data.py:91-92, 112); global index into the 8,192
         (NAVSIM) / 8,192 + 1,024 (LEAD) vocabulary (r3b/data.py:45-48). Shared = in both scenes' pools (the expert row is not an
         anchor and is left out).
Facts    y per step from the pack: hit, offroad, left_route, stop, wrong_way (bool); red = (red == 1), only anchors whose colour
         is known (red >= 0) at all 8 steps in both scenes; closeness = min(ttc, 4) / 4 (inf -> 1, NaN -> 1); cut-in braking =
         min(nan_to_num(cutin_brake, 0), 8) / 8 (score.py:49 nan_to_num); lane offset = min(|lane_off|, 2) / 2 (2 m = where
         Run 3B's lane quality reaches 0, r3b/score.py:19 MAPS lane=(0.5, 2.0)).
Count    Delta y(k1, k2) = y(s1,k1) - y(s1,k2) - y(s2,k1) + y(s2,k2) = d(k1) - d(k2), d(k) = y(s1,k) - y(s2,k) (8 steps). It is
         non-zero at some step iff d(k1) != d(k2), so per fact: nonzero pairs = C(N, 2) - sum over groups of identical d rows
         C(n_g, 2) (exact). Continuous facts, extra column: pairs with max_t |Delta y| > 0.05, computed pairwise for the first 3
         drawn partners of each sample only.
usage: lossa.py extract <ds> | lossa.py pairs <ds> | lossa.py report"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.dont_write_bytecode = True
import importlib.util  # noqa: E402

R3B_DIR = "{runs}/run3b/r3b"
OUT = "{data.paddock_data}/run3c/part0b/lossa"
TMP = f"{OUT}/extract"
TARGETS_LOCAL = "{data.paddock_data}/run3b/phase1_local/targets-v2"
SEED = 20261125
N_PART = 20
N_PART_005 = 3
W = 6
BIN = ("hit", "offroad", "left_route", "stop", "wrong_way")        # bits 0..4; bit 5 red == 1, bit 6 red known
CONT = ("closeness", "cutin", "lane")
FACTS = BIN + ("red",) + CONT
DS_CODE = {"navsim": 0, "lead": 2}
CMD = ["left", "straight", "right", "unknown"]


def load_r3b():
    spec = importlib.util.spec_from_file_location("r3b_data", f"{R3B_DIR}/data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r3b_data"] = mod
    spec.loader.exec_module(mod)
    mod.PACK = "{data.paddock_data}/run3b/pack_v2"  # as Part 0 / Run3BData2 (NAVSIM files in pack_v2 link to pack/)
    return mod


def scene_list(R, ds):
    meta = R.Pack(ds).meta
    if ds == "navsim":
        index = json.load(open(f"{TARGETS_LOCAL}/index.json"))
        tok = [e["token"] for e in index if e["source"] == "navsim" and not e["heldout"]]
        pos = {m["token"]: i for i, m in enumerate(meta)}
        return [pos[t] for t in tok if t in pos]
    return [i for i, m in enumerate(meta) if not m["heldout"]]


# ------------------------------------------------------------------------------------------------------------- extract
def _extract_chunk(args):
    ds, c, idx = args
    R = load_r3b()
    pack = R.Pack(ds)
    scenes = scene_list(R, ds)
    ids, bits, cont, n = [], [], [], []
    nan_ttc = 0
    for i in idx:
        o = pack.blob(scenes[i])
        ap = np.asarray(o["anchor_pool"], np.int16)
        b = np.zeros((len(ap), 8), np.uint8)
        for f, k in enumerate(BIN):
            b |= (np.asarray(o[k][1:], bool).astype(np.uint8) << f)
        red = np.asarray(o["red"][1:])
        b |= ((red == 1).astype(np.uint8) << 5)
        b |= ((red >= 0).astype(np.uint8) << 6)
        ttc = np.asarray(o["ttc"][1:], np.float32)
        nan_ttc += int(np.isnan(ttc).sum())
        clo = np.minimum(np.nan_to_num(ttc, nan=4.0, posinf=4.0), 4.0) / 4.0
        cut = np.minimum(np.nan_to_num(np.asarray(o["cutin_brake"][1:], np.float32), nan=0.0, posinf=8.0), 8.0) / 8.0
        lan = np.minimum(np.abs(np.asarray(o["lane_off"][1:], np.float32)), 2.0) / 2.0
        ids.append(ap)
        bits.append(b)
        cont.append(np.stack([clo, cut, lan], -1).astype(np.float32))
        n.append(len(ap))
    p = f"{TMP}/{ds}_{c:02d}.npz"
    np.savez(p, ids=np.concatenate(ids), bits=np.concatenate(bits), cont=np.concatenate(cont).astype(np.float16),
             n=np.asarray(n, np.int32), idx=np.asarray(idx, np.int64), nan_ttc=nan_ttc)
    return p


def extract(ds):
    os.makedirs(TMP, exist_ok=True)
    R = load_r3b()
    scenes = scene_list(R, ds)
    chunks = np.array_split(np.arange(len(scenes)), 24)
    t0 = time.time()
    with Pool(W) as pool:
        files = pool.map(_extract_chunk, [(ds, c, ch) for c, ch in enumerate(chunks)])
    # one memmap per array, scene order
    parts = [np.load(f) for f in files]
    n = np.concatenate([p["n"] for p in parts])
    assert (np.concatenate([p["idx"] for p in parts]) == np.arange(len(scenes))).all()
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    tot = int(off[-1])
    ids = np.lib.format.open_memmap(f"{TMP}/{ds}_ids.npy", "w+", np.int16, (tot,))
    bits = np.lib.format.open_memmap(f"{TMP}/{ds}_bits.npy", "w+", np.uint8, (tot, 8))
    cont = np.lib.format.open_memmap(f"{TMP}/{ds}_cont.npy", "w+", np.float16, (tot, 8, 3))
    s = 0
    nan_ttc = 0
    for p in parts:
        k = len(p["ids"])
        ids[s:s + k], bits[s:s + k], cont[s:s + k] = p["ids"], p["bits"], p["cont"]
        nan_ttc += int(p["nan_ttc"])
        s += k
    ids.flush(); bits.flush(); cont.flush()
    np.save(f"{TMP}/{ds}_off.npy", off)
    for f in files:
        os.remove(f)
    print(f"EXTRACT_DONE {ds} scenes {len(scenes)} rows {tot} nan_ttc {nan_ttc} {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------------------------------------------- pairs
def ego(ds):
    sys.path.insert(0, "{runs}/run3c/part0/stats")
    import aggregate as AG
    _, per, _, _, _ = AG.load_pass(ds)
    o = np.argsort(per["i"])
    assert (per["i"][o] == np.arange(len(o))).all()
    return per["speed"][o], per["yaw05"][o], per["cmd"][o], per["group"][o]


def draw_partners(ds):
    sp, yw, cmd, grp = ego(ds)
    n = len(sp)
    cand_n = np.zeros(n, np.int64)
    parts = np.full((n, N_PART), -1, np.int64)
    for c in np.unique(cmd):
        idx = np.where(cmd == c)[0]
        o = idx[np.argsort(sp[idx], kind="stable")]
        s, y, g = sp[o], yw[o], grp[o]
        lo = np.searchsorted(s, s - 0.5, "left")
        hi = np.searchsorted(s, s + 0.5, "right")
        for a in range(len(o)):
            win = np.arange(lo[a], hi[a])
            m = (np.abs(y[win] - y[a]) <= 0.05) & (g[win] != g[a])
            cand = o[win[m]]
            i = o[a]
            cand_n[i] = len(cand)
            if len(cand):
                rng = np.random.default_rng([SEED, DS_CODE[ds], int(i)])
                pick = rng.choice(cand, min(N_PART, len(cand)), replace=False)
                parts[i, :len(pick)] = pick
    return parts, cand_n, cmd


def nonzero_pairs_int(d):
    """d (N, 8) int8 in {-1, 0, 1} -> pairs with differing rows."""
    N = len(d)
    if N < 2:
        return 0, 0
    code = ((d.astype(np.int32) + 1) * (3 ** np.arange(8))).sum(1)
    _, cnt = np.unique(code, return_counts=True)
    tot = N * (N - 1) // 2
    return tot, tot - int((cnt * (cnt - 1) // 2).sum())


def nonzero_pairs_float(d):
    N = len(d)
    if N < 2:
        return 0, 0
    d = np.ascontiguousarray(d.astype(np.float32) + np.float32(0.0))
    v = d.view(np.dtype((np.void, d.dtype.itemsize * d.shape[1]))).ravel()
    _, cnt = np.unique(v, return_counts=True)
    tot = N * (N - 1) // 2
    return tot, tot - int((cnt * (cnt - 1) // 2).sum())


def gt005_pairs(d):
    N = len(d)
    if N < 2:
        return 0
    d = d.astype(np.float32)
    m = (np.abs(d[:, None, :] - d[None, :, :]) > 0.05).any(-1)
    return int(np.triu(m, 1).sum())


_G = {}


def _init(ds):
    _G["ids"] = np.load(f"{TMP}/{ds}_ids.npy", mmap_mode="r")
    _G["bits"] = np.load(f"{TMP}/{ds}_bits.npy", mmap_mode="r")
    _G["cont"] = np.load(f"{TMP}/{ds}_cont.npy", mmap_mode="r")
    _G["off"] = np.load(f"{TMP}/{ds}_off.npy")


def _scene(i):
    a, b = _G["off"][i], _G["off"][i + 1]
    return np.asarray(_G["ids"][a:b]), np.asarray(_G["bits"][a:b]), np.asarray(_G["cont"][a:b])


def _pairs_chunk(args):
    samples, parts = args
    nf = len(FACTS)
    rows = []
    for s, ps in zip(samples, parts):
        ia_ids, ia_bits, ia_cont = _scene(s)
        for j, p in enumerate(ps):
            if p < 0:
                break
            ib_ids, ib_bits, ib_cont = _scene(p)
            _, ia, ib = np.intersect1d(ia_ids, ib_ids, assume_unique=True, return_indices=True)
            N = len(ia)
            ba, bb = ia_bits[ia], ib_bits[ib]
            tot = np.zeros(nf, np.int64)
            nz = np.zeros(nf, np.int64)
            g5 = np.full(len(CONT), -1, np.int64)
            for f in range(len(BIN)):
                d = ((ba >> f) & 1).astype(np.int8) - ((bb >> f) & 1).astype(np.int8)
                tot[f], nz[f] = nonzero_pairs_int(d)
            known = (((ba >> 6) & 1).all(1)) & (((bb >> 6) & 1).all(1))
            dr = ((ba[known] >> 5) & 1).astype(np.int8) - ((bb[known] >> 5) & 1).astype(np.int8)
            fr = len(BIN)
            tot[fr], nz[fr] = nonzero_pairs_int(dr)
            ca, cb = ia_cont[ia].astype(np.float32), ib_cont[ib].astype(np.float32)
            for q in range(len(CONT)):
                d = ca[:, :, q] - cb[:, :, q]
                tot[fr + 1 + q], nz[fr + 1 + q] = nonzero_pairs_float(d)
                if j < N_PART_005:
                    g5[q] = gt005_pairs(d)
            rows.append((s, p, j, N, int(known.sum()), tot, nz, g5))
    if not rows:
        return None
    return dict(sample=np.array([r[0] for r in rows], np.int32), partner=np.array([r[1] for r in rows], np.int32),
                slot=np.array([r[2] for r in rows], np.int8), n_shared=np.array([r[3] for r in rows], np.int16),
                n_red_known=np.array([r[4] for r in rows], np.int16), tot=np.stack([r[5] for r in rows]).astype(np.int32),
                nz=np.stack([r[6] for r in rows]).astype(np.int32), gt005=np.stack([r[7] for r in rows]).astype(np.int32))


def pairs(ds):
    t0 = time.time()
    parts, cand_n, cmd = draw_partners(ds)
    print(f"{ds} partners drawn {time.time() - t0:.0f}s; samples with >=1 {int((cand_n > 0).sum())} / {len(cand_n)}", flush=True)
    n = len(parts)
    chunks = np.array_split(np.arange(n), 600)
    if len(sys.argv) > 3:  # smoke: first K samples only
        chunks = np.array_split(np.arange(int(sys.argv[3])), 12)
    out, npairs = [], 0
    with Pool(W, initializer=_init, initargs=(ds,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_pairs_chunk, [(ch, parts[ch]) for ch in chunks])):
            if r is not None:
                out.append(r)
                npairs += len(r["sample"])
            if k % 50 == 0:
                print(f"{ds} {k + 1}/{len(chunks)} chunks, {npairs} pairs, {(time.time() - t0) / 60:.1f} min", flush=True)
    res = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    order = np.lexsort((res["slot"], res["sample"]))
    res = {k: v[order] for k, v in res.items()}
    tag = "" if len(sys.argv) <= 3 else f"_smoke{sys.argv[3]}"
    np.savez_compressed(f"{OUT}/{ds}_pairs{tag}.npz", facts=np.array(FACTS), cont=np.array(CONT), cand_n=cand_n, cmd=cmd, **res)
    print(f"PAIRS_DONE {ds}{tag} {npairs} pairs {(time.time() - t0) / 60:.1f} min", flush=True)


# -------------------------------------------------------------------------------------------------------------- report
def pct(a, q=(10, 50, 90)):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return [round(float(x), 4) for x in np.percentile(a, q)] if len(a) else None


def report():
    res = {}
    for ds in ("navsim", "lead"):
        z = np.load(f"{OUT}/{ds}_pairs.npz")
        cmd, cand_n = z["cmd"], z["cand_n"]
        s = z["sample"]
        pc = cmd[s]
        tot, nz, g5, N = z["tot"].astype(np.float64), z["nz"].astype(np.float64), z["gt005"].astype(np.float64), z["n_shared"]
        facts = [str(x) for x in z["facts"]]
        r = {"samples": int(len(cand_n)), "pairs": int(len(s)), "by_cmd": {}}
        for c in list(range(4)) + ["all"]:
            sel_s = np.ones(len(cand_n), bool) if c == "all" else (cmd == c)
            if not sel_s.any():
                continue
            sel = np.ones(len(s), bool) if c == "all" else (pc == c)
            drawn = np.minimum(cand_n[sel_s], N_PART)
            e = dict(samples=int(sel_s.sum()), share_ge1_partner=round(float((cand_n[sel_s] >= 1).mean()), 4),
                     candidates_p10_50_90=pct(cand_n[sel_s]), drawn_p10_50_90=pct(drawn), pairs=int(sel.sum()),
                     n_shared_p10_50_90=pct(N[sel]), share_pairs_n_shared_lt2=round(float((N[sel] < 2).mean()), 4),
                     anchor_pairs_p10_50_90=pct(tot[sel, 0]), red_known_shared_p10_50_90=pct(z["n_red_known"][sel]), facts={})
            for f, k in enumerate(facts):
                ok = sel & (tot[:, f] > 0)
                sh = nz[ok, f] / tot[ok, f]
                fe = dict(pairs_with_ge2_anchors=int(ok.sum()), share_nonzero_p10_50_90=pct(sh),
                          share_nonzero_pooled=round(float(nz[ok, f].sum() / max(tot[ok, f].sum(), 1)), 4),
                          scene_pairs_with_any_nonzero=round(float((nz[ok, f] > 0).mean()), 4) if ok.any() else None)
                if k in CONT:
                    q = list(CONT).index(k)
                    ok5 = ok & (g5[:, q] >= 0)
                    sh5 = g5[ok5, q] / tot[ok5, f]
                    fe.update(gt005_pairs=int(ok5.sum()), share_gt005_p10_50_90=pct(sh5),
                              share_gt005_pooled=round(float(g5[ok5, q].sum() / max(tot[ok5, f].sum(), 1)), 4))
                e["facts"][k] = fe
            r["by_cmd"][CMD[c] if c != "all" else "all"] = e
        res[ds] = r
    json.dump(res, open(f"{OUT}/item1.json", "w"), indent=1)
    print("REPORT_DONE", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "extract":
        extract(sys.argv[2])
    elif what == "pairs":
        _ds = sys.argv[2]
        pairs(_ds)
    elif what == "report":
        report()

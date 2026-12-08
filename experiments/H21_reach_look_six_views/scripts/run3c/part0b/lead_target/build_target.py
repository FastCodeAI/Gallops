"""Run 3C Part 0b item 4: LEAD loss-B target, offline, for every pack_v2 row (expert + pool), aligned to pack_v2.

target = progress share x leaderboard multipliers (statistics_manager.py:23-27, 35; Part 0 item 6):
  progress share = clip(M / E, 0, 1), M = the row's labelled metres over 4 s (sum of facts['metres'], signed per step),
                   E = the expert's metres over 4 s (sum of rec['expert_metres'] = pack expert_metres[-1]); E < 0.5 m -> 1
                   (nothing to gain, T4's 0.5 m tolerance; counted in the summary)
  x 0.5 per pedestrian, 0.6 per vehicle or cyclist (bicycles are vehicle.* in CARLA), 0.65 per static object contacted:
                   every (row, object) entry of facts['contacts'] (any box contact within 4 s, i0; excluded-behind, contact at
                   time 0 and contact while stopped included, as the collision sensor counts them), each object once
  x 0.7 if red light (red == 1 at some step), x 0.8 if stop sign (stop at some step)
  x (1 - share of the 8 waypoints with offroad_b2d)
Debris = every object whose type_id starts with static.prop.dirtdebris (Run 3B's pack_v2 rule; types from the route's box files,
run3b/debris_v2/count_hits.route_types imported unchanged). target_main leaves debris contacts out; target_debris counts them as
static. A third number, counted contacts only (ic >= 0, not debris = the stored hit rule), goes into the summary only.
Mapping: pack_v2 sample = the label record with the same (token, shifted) (lead_inputs_v2 record's label_file); pack row j =
record row j + 1 (row 0 of the record is not in the pack). Checked per sample: n_rows, metres, anchor_pool.
Scenario timeout and emergency-vehicle yield are not path facts: left out.
Phase 2: NAVSIM stored EPDMS (run3a-facts/navtrain/logs facts.today[:, 12]) histogram on the same bins, training side.
Out: {data.paddock_data}/run3c/part0b/lead_target/ (targets.npz, summary.json).
    python build_target.py WORKERS"""
import glob
import gzip
import json
import os
import pickle
import sys
import time
import zlib
from collections import Counter, defaultdict
from multiprocessing import get_context

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "{runs}/run3b/debris_v2")
import count_hits as CH  # noqa: E402  (route_types, unchanged)

OUT = "{data.paddock_data}/run3c/part0b/lead_target"
V2 = "{data.paddock_data}/lead_inputs_v2/routes"
PACK_BIN, PACK_META = "{data.paddock_data}/run3b/pack_v2/lead.bin", "{data.paddock_data}/run3b/pack_v2/lead_meta.pkl"
NAV_LOGS = "{data.paddock_data}/run3a-facts/navtrain/logs/*.pkl"
MULT_CLS = np.array([0.6, 0.5, 0.6, 0.65])  # cls 0 vehicle, 1 pedestrian, 2 cyclist, 3 static
RED, STOP, E_MIN = 0.7, 0.8, 0.5
BINS = np.linspace(0, 1, 21)


def tasks():
    meta = pickle.load(open(PACK_META, "rb"))["meta"]
    pos = {(m["token"], bool(m["shifted"])): i for i, m in enumerate(meta)}
    ov = json.load(open("{runs}/run3a/facts/lead/carla/lead360_overlap.json"))["routes"]
    zrel = {k.split("/")[-1][:-4]: k for k in ov}
    by = defaultdict(dict)
    zr = {}
    for fn in sorted(glob.glob(f"{V2}/*.pkl.gz")):
        for r in pickle.load(gzip.open(fn))["records"]:
            key = (r["token"], bool(r["shifted"]))
            if key in pos:
                by[r["label_file"]][key] = pos[key]
                zr[r["label_file"]] = zrel[r["route"]]
    return [(lf, zr[lf], want) for lf, want in sorted(by.items())], len(meta)


def penalty(con, N, deb_tok, toks, which):
    """product of contact multipliers per row. which: 'main' (all contacts, debris out), 'debris' (debris counted as static),
    'counted' (ic >= 0 and not debris)."""
    m = np.ones(N)
    if not len(con["p"]):
        return m, np.zeros((N, 4), np.int16)
    deb = np.array([toks[o] in deb_tok for o in con["obj"]], bool)
    if which == "main":
        keep = ~deb
    elif which == "debris":
        keep = np.ones(len(deb), bool)
    else:
        keep = (np.asarray(con["ic"]) >= 0) & ~deb
    cls = np.asarray(con["cls"]).astype(np.int64)
    if which == "debris":
        cls = np.where(deb, 3, cls)
    pairs = np.unique(np.stack([np.asarray(con["p"])[keep], np.asarray(con["obj"])[keep], cls[keep]], 1), axis=0)
    per = np.zeros((N, 4), np.int16)
    if len(pairs):
        np.multiply.at(m, pairs[:, 0], MULT_CLS[pairs[:, 2]])
        np.add.at(per, (pairs[:, 0], pairs[:, 2]), 1)
    return m, per


def do_file(args):
    lf, zrel, want = args
    try:
        types = CH.route_types(zrel)
    except Exception as e:  # noqa: BLE001
        return dict(error=f"{lf}: route types: {e!r}")
    dall = frozenset(t for t, ty in types.items() if ty.startswith("static.prop.dirtdebris"))
    d = pickle.load(gzip.open(lf))
    fh = open(PACK_BIN, "rb")
    meta = do_file.meta
    out, errs, chk = [], [], Counter()
    seen = set()
    for r in d["records"]:
        key = (r["token"], bool(r.get("shifted", False)))
        if key not in want:
            continue
        seen.add(key)
        pi = want[key]
        f = r["facts"]
        N = len(f["hit"])
        mt = meta[pi]
        fh.seek(mt["offset"])
        o = pickle.loads(zlib.decompress(fh.read(mt["nbytes"])))
        ok = (N - 1 == len(o["a"])) and np.allclose(np.asarray(f["metres"][1:], np.float32), o["metres"]) \
            and np.array_equal(np.asarray(r["anchor"][2:]), o["anchor_pool"])
        chk["checked"] += 1
        chk["mapping_ok"] += int(ok)
        if not ok:
            errs.append((key, "mapping"))
            continue
        M = np.asarray(f["metres"], np.float64).sum(1)
        E = float(np.sum(r["expert_metres"]))
        prog = np.ones(N) if E < E_MIN else np.clip(M / E, 0.0, 1.0)
        toks = np.asarray(f["objects"]["tokens"], dtype=object)
        con = f["contacts"]
        pm, per = penalty(con, N, dall, toks, "main")
        pd, _ = penalty(con, N, dall, toks, "debris")
        pc, _ = penalty(con, N, dall, toks, "counted")
        red = (np.asarray(f["red"]) == 1).any(1)
        stop = np.asarray(f["stop"]).any(1)
        offs = np.asarray(f["offroad_b2d"], bool).mean(1)
        rule = np.where(red, RED, 1.0) * np.where(stop, STOP, 1.0) * (1.0 - offs)
        rows = slice(1, None)  # pack rows
        out.append(dict(pi=pi, prog=prog[rows].astype(np.float32), t_main=(prog * pm * rule)[rows].astype(np.float32),
                        t_debris=(prog * pd * rule)[rows].astype(np.float32), t_counted=(prog * pc * rule)[rows].astype(np.float32),
                        contact_any=(per[rows].sum(1) > 0), per_cls=(per[rows] > 0), red=red[rows], stop=stop[rows],
                        off=(offs[rows] > 0), e_small=E < E_MIN, ntg=bool(o["nothing_to_gain"]), heldout=bool(mt["heldout"])))
    for key in set(want) - seen:
        errs.append((key, "not in label file"))
    return dict(out=out, errs=errs, chk=chk)


def nav_file(fn):
    h_pool = np.zeros(len(BINS) - 1, np.int64)
    h_exp = np.zeros(len(BINS) - 1, np.int64)
    c = Counter()
    for r in pickle.load(open(fn, "rb"))["records"]:
        if r.get("heldout"):
            continue
        e = np.asarray(r["facts"]["today"], np.float64)[:, 12]
        pool, ex = e[2:], e[1:2]
        h_pool += np.histogram(np.clip(pool, 0, 1), BINS)[0]
        h_exp += np.histogram(np.clip(ex, 0, 1), BINS)[0]
        c["pool"] += len(pool)
        c["pool_eq0"] += int((pool == 0).sum())
        c["pool_eq1"] += int((pool == 1).sum())
        c["exp"] += 1
        c["exp_eq0"] += int((ex == 0).sum())
        c["exp_eq1"] += int((ex == 1).sum())
        c["scenes"] += 1
    return h_pool, h_exp, c


def dist(v):
    v = np.asarray(v, np.float64)
    p = np.percentile(v, [10, 25, 50, 75, 90])
    return dict(n=int(len(v)), p10=round(float(p[0]), 4), p25=round(float(p[1]), 4), p50=round(float(p[2]), 4),
                p75=round(float(p[3]), 4), p90=round(float(p[4]), 4), mean=round(float(v.mean()), 4),
                share_eq0=round(float((v == 0).mean()), 4), share_eq1=round(float((v == 1).mean()), 4),
                hist_0_1_20bins=np.histogram(np.clip(v, 0, 1), BINS)[0].tolist())


def main():
    W = int(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    assert not os.path.exists(f"{OUT}/targets.npz"), "never overwrite"
    T, n_pack = tasks()
    do_file.meta = pickle.load(open(PACK_META, "rb"))["meta"]
    print(len(T), "label files,", n_pack, "pack samples", flush=True)
    t0 = time.time()
    res, errs, chk = {}, [], Counter()
    with get_context("fork").Pool(W, maxtasksperchild=50) as pool:
        for i, r in enumerate(pool.imap_unordered(do_file, T, chunksize=4)):
            if "error" in r:
                errs.append(r["error"])
                continue
            for x in r["out"]:
                res[x["pi"]] = x
            errs += r["errs"]
            chk.update(r["chk"])
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(T)} files, {len(res)} samples, {len(errs)} errors, {time.time() - t0:.0f}s", flush=True)
    meta = do_file.meta
    n_rows = np.array([m["n_rows"] for m in meta], np.int64)
    offsets = np.r_[0, np.cumsum(n_rows)]
    tot = int(offsets[-1])
    arrs = {k: np.full(tot, np.nan, np.float32) for k in ("t_main", "t_debris", "prog")}
    have = np.zeros(len(meta), bool)
    for pi, x in res.items():
        s, e = offsets[pi], offsets[pi + 1]
        for k in arrs:
            arrs[k][s:e] = x[k]
        have[pi] = True
    np.savez(f"{OUT}/targets.npz", offsets=offsets, have=have, target_main=arrs["t_main"], target_debris=arrs["t_debris"],
             progress_share=arrs["prog"].astype(np.float16),
             token=np.array([m["token"] for m in meta]), shifted=np.array([bool(m["shifted"]) for m in meta]),
             heldout=np.array([bool(m["heldout"]) for m in meta]))
    # summary, training side
    tr = [x for x in res.values() if not x["heldout"]]
    cat = lambda k, rows: np.concatenate([x[k][rows] for x in tr])  # noqa: E731
    P, X = slice(1, None), slice(0, 1)
    S = dict(label_files=len(T), pack_samples=n_pack, samples_done=len(res), training_samples=len(tr), mapping=dict(chk),
             errors=len(errs), error_examples=[str(e) for e in errs[:10]],
             expert_metres_lt_0_5m=int(sum(x["e_small"] for x in tr)),
             expert_small_vs_pack_nothing_to_gain=dict(both=int(sum(x["e_small"] and x["ntg"] for x in tr)),
                                                       small_only=int(sum(x["e_small"] and not x["ntg"] for x in tr)),
                                                       ntg_only=int(sum(x["ntg"] and not x["e_small"] for x in tr))))
    for name, rows in (("pool", P), ("expert", X)):
        S[name] = dict(target_main=dist(cat("t_main", rows)), target_debris=dist(cat("t_debris", rows)),
                       target_counted_contacts_only=dist(cat("t_counted", rows)), progress_share=dist(cat("prog", rows)),
                       share_any_contact=round(float(cat("contact_any", rows).mean()), 4),
                       share_contact_by_class={n: round(float(cat("per_cls", rows)[:, k].mean()), 4)
                                               for k, n in enumerate(("vehicle", "pedestrian", "cyclist", "static"))},
                       share_red=round(float(cat("red", rows).mean()), 4), share_stop=round(float(cat("stop", rows).mean()), 4),
                       share_offroad_b2d_any=round(float(cat("off", rows).mean()), 4))
    # NAVSIM stored EPDMS on the same bins
    hp = np.zeros(len(BINS) - 1, np.int64)
    he = np.zeros(len(BINS) - 1, np.int64)
    c = Counter()
    with get_context("fork").Pool(W) as pool:
        for a, b, cc in pool.imap_unordered(nav_file, sorted(glob.glob(NAV_LOGS)), chunksize=4):
            hp += a
            he += b
            c.update(cc)
    S["navsim_epdms_training"] = dict(scenes=c["scenes"], pool_rows=c["pool"], pool_share_eq0=round(c["pool_eq0"] / c["pool"], 4),
                                      pool_share_eq1=round(c["pool_eq1"] / c["pool"], 4), pool_hist_0_1_20bins=hp.tolist(),
                                      expert_share_eq0=round(c["exp_eq0"] / c["exp"], 4), expert_share_eq1=round(c["exp_eq1"] / c["exp"], 4),
                                      expert_hist_0_1_20bins=he.tolist(),
                                      part0_pool=dict(p10=0.0, p50=0.3866, p90=1.0, mean=0.4582, share_eq0=0.4776))
    S["bins"] = BINS.tolist()
    S["seconds"] = round(time.time() - t0)
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
    print("LEAD_TARGET_DONE", json.dumps({k: v for k, v in S.items() if k not in ("pool", "expert", "navsim_epdms_training")}), flush=True)


if __name__ == "__main__":
    main()

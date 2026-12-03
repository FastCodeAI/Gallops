"""Run 3C v3.3 Part 3 step 1: calibration offsets of OFF ROAD and WRONG WAY in hazard form ("has it happened by step t"),
by Part 0b item 5's method on Part 0 item 3's sources, with the labels turned into by-t form (running max along the 8 steps):
  pi_draw = Run 3B's training pool draw (stats_pass.py: same scenes, same draw rng, same sampling weights), known-cell-weighted
            mean of the per-step weighted shares;
  pi_test = Run 3B final's 32 proposals on the held-out eval draw (heldout_meta.npz, prop_ok), failing cells / known cells.
  offset = logit(pi_draw) - logit(pi_test), pooled over steps 1-8.
For comparison the same numbers in the old per-step state form are recomputed beside them (must equal Part 0b's offsets.json).
-> {data.paddock_data}/run3c/part3_v33/offsets/offsets_haz.json (new file; Part 0b's offsets.json untouched)."""
import importlib.util
import json
import math
import sys
from multiprocessing import Pool

import numpy as np

SP = "{runs}/run3c/part0/stats/stats_pass.py"
OUT = "{data.paddock_data}/run3c/part3_v33/offsets/offsets_haz.json"
HM = "{data.paddock_data}/enc6v_check/heldout_meta.npz"
FACTS = ("offroad", "wrong_way")
NCH = 12


def load_sp():
    spec = importlib.util.spec_from_file_location("stats_pass", SP)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stats_pass"] = mod
    spec.loader.exec_module(mod)
    return mod


def chunk(args):
    ds, c = args
    S = load_sp()
    R3B = S.R3B if hasattr(S, "R3B") else S.load_r3b()
    nav = ds == "navsim"
    pack = R3B.Pack(ds)
    meta = pack.meta
    a8, a9 = R3B.anchors()
    anch = a8 if nav else a9
    if nav:
        index = json.load(open(f"{S.TARGETS_LOCAL}/index.json"))
        p1 = [e["token"] for e in index if e["source"] == "navsim" and not e["heldout"]]
        pos = {m["token"]: i for i, m in enumerate(meta)}
        scenes = [pos[t] for t in p1 if t in pos]
    else:
        scenes = [i for i, m in enumerate(meta) if not m["heldout"]]
    my = np.array_split(np.arange(len(scenes)), NCH)[c]
    C = {f"{form}|{k}": np.zeros((4, 8)) for form in ("haz", "state") for k in FACTS}   # rows: fail, known, fail_w, known_w
    for i in my:
        j = scenes[i]
        m = meta[j]
        o = pack.blob(j)
        if nav:
            w = 2.0 if m["stop_both"] else 1.0
            rng = np.random.default_rng([0, int(i)])
        else:
            w = (2.0 if m["stop_both"] else 1.0) * (4.0 if m["vru_path"] else 1.0)
            rng = np.random.default_rng([0, int(i) + 10 ** 7])
        rows = R3B.draw(o, anch, rng, nav)
        for k in FACTS:
            f, kn = S.fail_known(o, k, rows)
            for form, ff in (("state", f), ("haz", np.maximum.accumulate(f.astype(bool), axis=-1))):
                a = C[f"{form}|{k}"]
                a[0] += (ff & kn).sum(0); a[1] += kn.sum(0); a[2] += w * (ff & kn).sum(0); a[3] += w * kn.sum(0)
    return ds, {k: v.tolist() for k, v in C.items()}


def logit(p):
    return math.log(p / (1 - p))


def main():
    S = load_sp()
    if not hasattr(S, "R3B"):
        S.R3B = S.load_r3b()
    jobs = [(ds, c) for ds in ("navsim", "lead") for c in range(NCH)]
    with Pool(6) as pool:
        res = pool.map(chunk, jobs)
    tot = {ds: {} for ds in ("navsim", "lead")}
    for ds, C in res:
        for k, v in C.items():
            tot[ds][k] = tot[ds].get(k, 0) + np.asarray(v)
    hm = np.load(HM)
    old = json.load(open("{data.paddock_data}/run3c/part0b/disc_offsets/offsets.json"))
    out = {}
    for ds, code in (("navsim", 0), ("lead", 2)):
        sel = (hm["ds"] == code) & hm["prop_ok"]
        for k in FACTS:
            lab = hm[f"prop_{k}"][sel] > 0.5                                     # (n, 32, 8)
            for form in ("haz", "state"):
                a = tot[ds][f"{form}|{k}"]
                fail_w, known_w, known = a[2], a[3], a[1]
                pdw_step = fail_w / np.maximum(known_w, 1)
                pdw = float((pdw_step * known).sum() / known.sum())
                L = np.maximum.accumulate(lab, axis=-1) if form == "haz" else lab
                pt = float(L.sum() / L.size)
                out[f"{ds}|{k}|{form}"] = dict(pi_draw=pdw, pi_test=pt, offset=logit(pdw) - logit(pt), draw_known_cells=int(known.sum()),
                                               test_fail_cells=int(L.sum()), test_cells=int(L.size),
                                               pi_draw_per_step=pdw_step.tolist(), pi_test_per_step=L.mean((0, 1)).tolist())
            out[f"{ds}|{k}|partb_offsets_json"] = old[f"{ds}|{k}"]["offset"]
            print(ds, k, "haz", round(out[f"{ds}|{k}|haz"]["offset"], 4), "state (recomputed)", round(out[f"{ds}|{k}|state"]["offset"], 4),
                  "Part 0b", round(old[f"{ds}|{k}"]["offset"], 4), flush=True)
    json.dump(out, open(OUT, "x"), indent=1)


if __name__ == "__main__":
    main()

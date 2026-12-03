"""Run 3C V15 (spec v3 Part 3b): computed comfort vs NAVSIM's comfort function on 500 expert paths. Own script: the GPU
labeller spawns worker processes, so everything runs under the __main__ guard.   $PY run3c/tests/test_v15_comfort.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN3C = os.path.join(HERE, "..")
for p in ("{runs}/run3b/r3b", "{runs}/run3b/gpulab", RUN3C):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    from train import load_data_module
    DATA = load_data_module()
    ds = DATA.Run3CData("train")
    res = {}

    def record(vid, ok, num):
        res[vid] = dict(passed=bool(ok), number=num)
        print(f"{'PASS' if ok else 'FAIL'}  {vid}  {num}", flush=True)
    # ------------------------------------------------------------------------------------------------------------------ V15
    import service
    lab_ = service.GPULabeller(4, 1, mem_gb=2.0)
    navi = [i for i in range(len(ds.sc[DATA.NAV]["pack_i"]))]
    rng = np.random.default_rng(20261125)
    pick = rng.choice(len(navi), 500, replace=False)
    metas, poses, stored = [], [], []
    for s in pick:
        j = int(ds.sc[DATA.NAV]["pack_i"][s])
        m = ds.packs[DATA.NAV].meta[j]
        o = ds.packs[DATA.NAV].blob(j)
        metas.append(dict(ds=DATA.NAV, token=m["token"], mc=f"{DATA.MC_ROOT}/{m['log']}/unknown/{m['token']}/metric_cache.pkl"))
        poses.append(np.asarray(o["human"], np.float32)[None])
        stored.append(np.asarray(o["comfort_step"][0], bool))
    got_all, errs_all = {}, {}
    for s0 in range(0, 500, 50):
        lab_.prep(s0, metas[s0:s0 + 50])
        lab_.label(s0, metas[s0:s0 + 50], np.stack(poses[s0:s0 + 50]))
        got, errs = lab_.collect(s0, len(metas[s0:s0 + 50]))
        got_all.update({s0 + k: v for k, v in got.items()})
        errs_all.update({s0 + k: v for k, v in errs.items()})
    lab_.close()
    eq_cells, n_cells, eq_rows = 0, 0, 0
    for k, g in got_all.items():
        live = np.asarray(g["comfort_step"][0], bool)
        eq_cells += int((live == stored[k]).sum())
        n_cells += live.size
        eq_rows += int((live == stored[k]).all())
    record("V15", n_cells > 0 and eq_cells == n_cells and not errs_all,
           dict(note="computed comfort = the labeller's NAVSIM comfort rule on the path joined to the ego's history (comfort_step, per step), "
                     "vs the stored labels of the same expert paths (NAVSIM's comfort function in the fact pipeline); flags, not continuous values",
                samples=len(got_all), errors=len(errs_all), cells_equal=f"{eq_cells}/{n_cells}", paths_equal=f"{eq_rows}/{len(got_all)}"))


    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "test_v15_comfort.json"), "w"), indent=1, default=str)
    return 0 if all(v["passed"] for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

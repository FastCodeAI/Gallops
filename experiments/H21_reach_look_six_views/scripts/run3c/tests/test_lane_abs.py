"""26 Nov (Navvrat, v3.3 lane-offset fix): the lane-offset fact loss trains the softplus head on |label|. Fixture: left and right
offsets of equal size (+d, -d). The target is the same for both and never negative: the same prediction gives the same loss for
+d and -d; the loss is exactly 0 at prediction |d| for both signs; its gradient at prediction |d| is 0; and a prediction of 0 is
not a minimum for -d (the old signed target would have pulled the softplus head to 0 for right-side offsets)."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import losses3c as L  # noqa: E402

B, P = 1, 2
ok_all = True
for d in (0.3, 0.7, 1.5):
    raw = {k: torch.zeros(B, P, 8) for k in L.HAZ}
    tg = {k: torch.zeros(B, P, 8) for k in L.HAZ}
    tg["red_known"] = torch.ones(B, P, 8, dtype=torch.bool)
    tg.update(ttc=torch.full((B, P, 8), 4.0), cutin_brake=torch.zeros(B, P, 8))
    tg["lane_off"] = torch.stack([torch.full((8,), d), torch.full((8,), -d)])[None]          # path 0 left +d, path 1 right -d
    res = {}
    for pred in (0.0, d, 2 * d):
        fv = dict(ttc=torch.full((B, P, 8), 4.0), cutin_brake=torch.zeros(B, P, 8))
        lane = torch.full((B, P, 8), pred, requires_grad=True)
        fv["lane_off"] = lane
        per = []
        for i in range(P):                                                                    # each path alone
            valid = torch.zeros(B, P, dtype=torch.bool)
            valid[0, i] = True
            per.append(L.facts(raw, fv, tg, valid)["fact_lane_off"])
        res[pred] = [float(v) for v in per]
        if pred == d:
            g = torch.autograd.grad(per[0] + per[1], lane)[0]
            res["grad_at_d"] = float(g.abs().max())
    same = all(abs(res[p][0] - res[p][1]) < 1e-9 for p in (0.0, d, 2 * d))
    zero_at_d = res[d][0] == 0.0 and res[d][1] == 0.0 and res["grad_at_d"] == 0.0
    not_min_at_0 = res[0.0][1] > 0.0
    ok = same and zero_at_d and not_min_at_0
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'}  d {d}: loss (+d, -d) at pred 0 {res[0.0]}, at |d| {res[d]}, at 2|d| {res[2 * d]}; grad at |d| {res['grad_at_d']}")
print("PASS" if ok_all else "FAIL")
raise SystemExit(0 if ok_all else 1)

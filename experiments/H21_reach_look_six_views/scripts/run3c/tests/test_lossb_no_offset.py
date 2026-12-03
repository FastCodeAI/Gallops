"""26 Nov (Navvrat): loss B reads the pool facts WITHOUT the calibration offset, i.e. the facts the score sees at test.
Tiny random weights, batch 2, CPU, as test_wiring_model.py. Checks:
 a) the pool fact loss with a large offset (L.facts, as train.py calls it) leaves the head outputs and values untouched, bitwise;
    loss A after it too;
 b) loss B's scores on those values equal the scores from a fresh eval-mode read (test time), bitwise;
 c) sensitivity: scores built from offset-shifted logits differ (so (b) would catch an offset reaching loss B);
 d) train.py: the only offset use is the pool L.facts call; loss_b gets fv_pool, which nothing reassigns in between."""
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "model"), "{runs}/run3b/r3b"):
    if p not in sys.path:
        sys.path.insert(0, p)
import _fixtures as FX  # noqa: E402
import losses3c as L  # noqa: E402
import run3c_model as RM  # noqa: E402


def randomise(m, std=0.02, seed=1):
    """as test_wiring_model.randomise (copied: importing that file runs its tests and exits)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return m


torch.use_deterministic_algorithms(True, warn_only=True)
torch.manual_seed(0)
cfg = RM.Cfg()
mr = randomise(RM.Run3C(None, cfg)).eval()
x = FX.inputs(B=2)
B, P = 2, 129
with torch.no_grad():
    feat, atlas = mr.neck(x["tokens"], x["rays"], x["slice_ok"], x["slice_partial"])
    ego = mr.ego(x["ego_status"][:, -1])
    paths = torch.randn(B, P, 8, 3) * 5
    raw, fv = mr.read_fixed(paths, atlas, x["cp"], x["slice_ok"], ego)
raw0 = {k: v.clone() for k, v in raw.items()}
fv0 = {k: v.clone() for k, v in fv.items()}
tg = {k: (torch.rand(B, P, 8) > 0.7).float() for k in ("hit", "offroad", "wrong_way", "left_route", "red", "stop", "comfort")}
tg.update(red_known=torch.ones(B, P, 8, dtype=torch.bool), ttc=torch.rand(B, P, 8) * 4, cutin_brake=torch.rand(B, P, 8) * 8,
          lane_off=torch.rand(B, P, 8), metres_sofar=torch.cumsum(torch.rand(B, P, 8) * 3, -1))
valid = torch.ones(B, P, dtype=torch.bool)
offset = {f: torch.full((B, P), 3.0) for f in L.HAZ + L.STATE}            # large, as a pool offset of logit 3
y = torch.rand(B, P)
R = torch.cumsum(torch.ones(B, 8) * 3, -1)
is_nav = torch.tensor([True, False])
_ = L.facts(raw, fv, tg, valid, None, offset, prefix="pool")
slots = torch.zeros(B, 4, dtype=torch.long); slots[:, 1] = 1
_ = L.loss_a(fv, tg, valid, slots, torch.tensor([2, 2]), [(0, 1)])
ok_a = all(torch.equal(raw[k], raw0[k]) for k in raw) and all(torch.equal(fv[k], fv0[k]) for k in fv)
_, S_train = L.loss_b(mr.score, fv, tg, valid, y, R, is_nav, 0.1)
with torch.no_grad():
    _, fv_test = mr.read_fixed(paths, atlas, x["cp"], x["slice_ok"], ego)                  # test-time read, no offset anywhere
_, S_test = L.loss_b(mr.score, fv_test, tg, valid, y, R, is_nav, 0.1)
ok_b = torch.equal(S_train, S_test)
raw_off = {k: (v + offset[k][..., None] if k in offset else v) for k, v in raw0.items()}
fv_off = RM.facts_values(raw_off)
_, S_off = L.loss_b(mr.score, fv_off, tg, valid, y, R, is_nav, 0.1)
dc = float((S_off - S_test).abs().max())
src = open(os.path.join(HERE, "..", "train.py")).read().splitlines()
off_lines = [l.strip() for l in src if re.search(r"\boffset\b", l) and "L.facts(" in l]
lb_lines = [l.strip() for l in src if "L.loss_b(" in l]
reassign = [l.strip() for l in src if re.match(r"\s*(raw_pool, )?fv_pool\s*=", l) or re.match(r"\s*raw_pool, fv_pool\s*=", l)]
ok_d = off_lines == ['Ls.update(L.facts(raw_pool, fv_pool, pool_tgt, pool_valid, w_rule, offset, prefix="pool"))'] \
    and all("L.loss_b(net.score, fv_pool," in l for l in lb_lines) and len(reassign) == 1 and "read_fixed" in reassign[0]
print(f"{'PASS' if ok_a else 'FAIL'}  a  pool fact loss (offset 3.0) + loss A leave head outputs and values bitwise unchanged: {ok_a}")
print(f"{'PASS' if ok_b else 'FAIL'}  b  loss B scores == eval-mode (test-time) scores, bitwise: {ok_b}")
print(f"{'PASS' if dc > 1e-3 else 'FAIL'}  c  scores with the offset in the logits differ by up to {dc:.3f} (the check is sensitive)")
print(f"{'PASS' if ok_d else 'FAIL'}  d  train.py offset only in {off_lines}; loss B calls {lb_lines}; fv_pool assigned only by {reassign}")
print("PASS" if (ok_a and ok_b and dc > 1e-3 and ok_d) else "FAIL")

"""25 Nov sync-free rewrite: the new imitation / loss A / loss C / loss B give the same values (and gradients) as the
versions before the rewrite (run3c/before_syncfix/), on identical random inputs. CPU, float32 as in training, atol 1e-5 on values,
1e-5 on gradients; matches must be identical. Writes tests/results/test_syncfix_equiv.json."""
import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUN3C = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(RUN3C, "model"))
import losses3c as NEW  # noqa: E402
import maths as MNEW  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# the old modules import 'maths' by name: give them the old maths
MOLD = load("maths_old", os.path.join(RUN3C, "before_syncfix", "maths.py"))
sys.modules["maths"] = MOLD
OLD = load("losses_old", os.path.join(RUN3C, "before_syncfix", "losses3c.py"))
sys.modules["maths"] = MNEW
res = {}
ATOL = 1e-5


def record(k, ok, num):
    res[k] = dict(passed=bool(ok), number=num)
    print(f"{'PASS' if ok else 'FAIL'}  {k}  {num}", flush=True)


g = torch.Generator().manual_seed(0)
# imitation
dmax, gmax, same_m = 0.0, 0.0, True
for trial in range(40):
    B = 6
    props = [(torch.randn(B, 32, 8, 3, generator=g) * 4).requires_grad_(True) for _ in range(4)]
    exp = torch.randn(B, 8, 3, generator=g) * 4
    T = torch.randn(B, 4, 8, 3, generator=g) * 4
    nt = torch.randint(0, 5, (B,), generator=g)
    clean = torch.rand(B, generator=g) > 0.3
    lo, _, mo = OLD.imitation(props, exp, T, nt, clean)
    go = torch.autograd.grad(lo, props)
    ln, _, mn = NEW.imitation(props, exp, T, nt, clean)
    gn = torch.autograd.grad(ln, props)
    dmax = max(dmax, abs(float(lo) - float(ln)))
    gmax = max(gmax, max(float((a - b).abs().max()) for a, b in zip(go, gn)))
    same_m &= mo == mn
record("imitation", dmax <= ATOL and gmax <= ATOL and same_m, f"max |loss diff| {dmax:.2e}, max |grad diff| {gmax:.2e}, matches identical {same_m} (40 random batches)")

# loss A
dmax, gmax = 0.0, 0.0
keys = ("hit", "ttc", "cutin_brake", "offroad", "wrong_way", "lane_off", "left_route", "red", "stop")
for trial in range(30):
    B = 8
    fv = {k: torch.rand(B, 129, 8, generator=g).requires_grad_(True) for k in keys}
    tgt = {k: (torch.rand(B, 129, 8, generator=g) > 0.7).float() for k in keys}
    for k in ("ttc", "cutin_brake", "lane_off"):
        tgt[k] = torch.rand(B, 129, 8, generator=g) * 5
    tgt["red_known"] = torch.rand(B, 129, 8, generator=g) > 0.2
    valid = torch.rand(B, 129, generator=g) > 0.1
    ns = torch.randint(0, 40, (B,), generator=g)
    slots = torch.full((B, 64), -1, dtype=torch.long)
    for b in range(B):
        slots[b, :int(ns[b])] = torch.arange(1, 1 + int(ns[b]))
    pairs = [(i, i ^ 1) for i in range(0, B, 2)]
    lo, _ = OLD.loss_a(fv, tgt, valid, slots, ns, pairs)
    ln, _ = NEW.loss_a(fv, tgt, valid, slots, ns, pairs)
    go = torch.autograd.grad(lo, [fv[k] for k in keys], allow_unused=True)
    gn = torch.autograd.grad(ln, [fv[k] for k in keys], allow_unused=True)
    dmax = max(dmax, abs(float(lo) - float(ln)))
    gmax = max(gmax, max(float((a - b).abs().max()) for a, b in zip(go, gn) if a is not None))
record("loss_a", dmax <= ATOL and gmax <= ATOL, f"max |loss diff| {dmax:.2e}, max |grad diff| {gmax:.2e} (30 random batches)")

# loss C
dmax, gmax = 0.0, 0.0
for trial in range(40):
    B = 6
    P4 = (torch.randn(B, 32, 8, 3, generator=g) * 4).requires_grad_(True)
    T = torch.randn(B, 4, 8, 3, generator=g) * 4
    bad = torch.randn(B, 4, 8, 3, generator=g) * 4
    nb = torch.randint(0, 5, (B,), generator=g)
    m4 = []
    for b in range(B):
        k = int(torch.randint(0, 5, (1,), generator=g))
        perm = torch.randperm(32, generator=g)[:k].tolist()
        m4.append({j: perm[j] for j in range(k)})
    pairs = [(i, i ^ 1) for i in range(0, B, 2)]
    lo, _ = OLD.loss_c_teacher(P4, T, m4, bad, nb, pairs, 0.5)
    ln, _ = NEW.loss_c_teacher(P4, T, m4, bad, nb, pairs, 0.5)
    go = torch.autograd.grad(lo, P4, allow_unused=True)[0]
    gn = torch.autograd.grad(ln, P4, allow_unused=True)[0]
    go = torch.zeros_like(P4) if go is None else go
    gn = torch.zeros_like(P4) if gn is None else gn
    dmax = max(dmax, abs(float(lo) - float(ln)))
    gmax = max(gmax, float((go - gn).abs().max()))
record("loss_c", dmax <= ATOL and gmax <= ATOL, f"max |loss diff| {dmax:.2e}, max |grad diff| {gmax:.2e} (40 random batches)")

# loss B (maths)
dmax = 0.0
for trial in range(50):
    s = torch.randn(4, 20, generator=g)
    y = torch.rand(4, 20, generator=g)
    v = torch.rand(4, 20, generator=g) > (0.5 if trial % 5 else 0.99)
    dmax = max(dmax, abs(float(MOLD.loss_b(s, y, 0.1, v)[0]) - float(MNEW.loss_b(s, y, 0.1, v)[0])))
record("loss_b", dmax <= ATOL, f"max |loss diff| {dmax:.2e} (50 random, incl. rows with < 2 valid)")

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "test_syncfix_equiv.json"), "w"), indent=1)
n_fail = sum(not v["passed"] for v in res.values())
print(f"\n{len(res) - n_fail}/{len(res)} passed")
raise SystemExit(1 if n_fail else 0)

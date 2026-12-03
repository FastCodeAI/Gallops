"""Run 3C v3.1 wiring tests V20-V23 (spec v3.1 Part 3b). V20 on the model with tiny random weights (CPU, deterministic); V21, V22,
V23 on real batches from the loader (+ the expert flag against the stored pack labels on 1,000 training scenes).
Writes tests/results/test_v31.json. A failing test is reported, never edited to pass.   $PY run3c/tests/test_v31.py"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUN3C = os.path.join(HERE, "..")
for p in (HERE, os.path.join(RUN3C, "model"), "{runs}/run3b/r3b", "{runs}/enc6v_check",
          "{runs}/views360", "{runs}/run3b/v2/model",
          "{data.drivejepa_tree}/navsim_v2", "{runs}/run3a-adapted"):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, RUN3C)
import _fixtures as FX  # noqa: E402
import losses3c as L  # noqa: E402
import maths as MA  # noqa: E402
import run3c_model as RM  # noqa: E402
from train import load_data_module  # noqa: E402

torch.use_deterministic_algorithms(True, warn_only=True)
torch.set_num_threads(8)
res = {}
ALPHA = 0.5


def record(vid, ok, num):
    res[vid] = dict(passed=bool(ok), number=num)
    print(f"{'PASS' if ok else 'FAIL'}  {vid}  {num}", flush=True)


def gates_fail_independent(o, row):
    """independent of data.fails_gate: Run 3B's T4 penalty facts (r3b/score.py PEN) at one pack row."""
    return bool(np.asarray(o["hit"])[row].any() or np.asarray(o["offroad"])[row].any() or np.asarray(o["left_route"])[row].any()
                or np.asarray(o["stop"])[row].any() or (np.asarray(o["red"])[row] == 1).any())


# ------------------------------------------------------------------------------------------------------------------ V20
cfg = RM.Cfg()
g = torch.Generator().manual_seed(1)
mr = RM.Run3C(None, cfg)
with torch.no_grad():
    for p_ in mr.parameters():
        p_.copy_(torch.randn(p_.shape, generator=g) * 0.02)
mr.train()
x = FX.inputs(B=2)
feat, atlas = mr.neck(x["tokens"], x["rays"], x["slice_ok"], x["slice_partial"])
out = mr.plan(atlas, x["cp"], x["slice_ok"], x["ego_status"])
pool_paths = (torch.randn(2, 129, 8, 3, generator=g) * 3).requires_grad_(True)
raw_pool, fv_pool = mr.read_fixed(pool_paths, atlas, x["cp"], x["slice_ok"], out["ego"])
P4 = out["poses"][3]
k = 3
teachers = torch.zeros(2, 4, 8, 3)
bad = torch.zeros(2, 4, 8, 3)
with torch.no_grad():
    for b in range(2):
        for j in range(k):                                     # teachers 3 m from slot 5j
            teachers[b, j] = P4[b, 5 * j].float() + torch.tensor([3.0, 3.0, 0.0])
_, _, matches = L.imitation(out["poses"], torch.zeros(2, 8, 3), teachers, torch.tensor([k, k]))
match4 = matches[3]
slots = [sorted(set(m.values())) for m in match4]
# setup (spec v3.1 V20, Navvrat): each bad path sits 0.1 m on the far side of its matched slot from the teacher (bad, slot, teacher in
# that order, per waypoint in x, y), so every matched slot's hinge is active and moving toward the teacher also moves away from it
with torch.no_grad():
    U = torch.zeros(2, 4, 8, 2)                                 # per matched teacher j: unit direction slot -> teacher, per waypoint
    for b in range(2):
        for j, s_ in match4[b].items():
            d_ = teachers[b, j, :, :2] - P4[b, s_, :, :2].float()
            U[b, j] = d_ / d_.norm(dim=-1, keepdim=True)
            bad[b, j] = P4[b, s_].float()
            bad[b, j, :, :2] = P4[b, s_, :, :2].float() - 0.1 * U[b, j]
nbad = torch.tensor([k, k])


def grad_of(P_used):
    lc_, _ = L.loss_c_teacher(P_used, teachers, match4, bad, nbad, [(0, 1)], ALPHA)
    return lc_


lc = grad_of(P4)
grads = torch.autograd.grad(lc, list(out["poses"]) + [pool_paths], allow_unused=True, retain_graph=True)
g4 = grads[3]
on_slots = all(float(g4[b, s].abs().max()) > 0 for b in range(2) for s in slots[b])
# "pointing toward its teacher": the descent direction -grad has a positive dot product with (teacher - slot)
toward = all(float(-(g4[b, s, :, :2].float() * (teachers[b, j, :, :2] - P4[b, s, :, :2].float())).sum()) > 0
             for b in range(2) for j, s in match4[b].items())
others = max(float(g4[b, [s for s in range(32) if s not in slots[b]]].abs().max()) for b in range(2))
r13 = [0.0 if gr is None else float(gr.abs().max()) for gr in grads[:3]]
gpool = 0.0 if grads[4] is None else float(grads[4].abs().max())


def moved_case(j_, target_xy):
    """move the slot of teacher j_ in sample 0 to target_xy (8, 2) by a constant shift (the gradient still reaches P4); -> (hinge
    value at that slot, its gradient max |.|, min over the other matched slots of their gradient max |.|)."""
    s_ = match4[0][j_]
    with torch.no_grad():
        shift = torch.zeros_like(P4)
        shift[0, s_, :, :2] = target_xy - P4[0, s_, :, :2].float()
    Pm = P4 + shift
    with torch.no_grad():
        sl = Pm[0, s_][None].float()
        hinge = float(ALPHA * MA.l1_xy(teachers[0, j_][None, None], bad[0, :k][None]).amin(1)[0]
                      + MA.l1_xy(sl, teachers[0, j_][None])[0] - MA.l1_xy(sl[:, None], bad[0, :k][None]).amin(1)[0])
    gm = torch.autograd.grad(grad_of(Pm), P4, allow_unused=True, retain_graph=True)[0]
    return dict(slot=int(s_), hinge_value=hinge, grad=float(gm[0, s_].abs().max()),
                min_grad_other_matched_slots=min(float(gm[0, s].abs().max()) for s in slots[0] if s != s_))


# case 2: a matched slot moved far from its bad path (hinge off): past its teacher, away from the bad path
T0 = teachers[0, 0, :, :2]
far = moved_case(0, T0 + 10.0 * (T0 - bad[0, 0, :, :2]))
# case 3: a slot with the bad path between it and its teacher (slot, bad, teacher): 1 m behind its slot position, away from the teacher
j3 = 1
s3 = match4[0][j3]
between = moved_case(j3, P4[0, s3, :, :2].detach().float() - 1.0 * U[0, j3])
ok20 = (float(lc) > 0 and on_slots and toward and others == 0.0 and max(r13) == 0.0 and gpool == 0.0
        and far["hinge_value"] < 0 and far["grad"] == 0.0 and far["min_grad_other_matched_slots"] > 0
        and between["grad"] == 0.0 and between["min_grad_other_matched_slots"] > 0)
record("V20", ok20, dict(loss_c=float(lc), matched_slots=slots, nonzero_on_every_matched_slot=on_slots, descent_toward_teacher=toward,
                         max_grad_other_proposals=others, max_grad_rounds_1_3=r13, max_grad_pool_and_expert_paths=gpool,
                         case_far_hinge_off=far, case_bad_between_slot_and_teacher=between))

# ------------------------------------------------------------------------------------------------------- real batches
DATA = load_data_module()
ds = DATA.Run3CData("train")
sam = DATA.PairBatchSampler(ds, 10, seed=0)
t0 = time.time()
batches = [DATA.collate([ds[d] for d in sam.batch(b)]) for b in (0, 1)]
# + pairs whose primary scene's expert fails a gate (real scenes, partner = the next scene with a different log / route), so V23 sees
# failing experts even when the two sampled batches have none
rng = np.random.default_rng(20261125)
extra = []
for code in (DATA.NAV, DATA.LEAD):
    fail_idx = np.where(~ds.expert_clean[code])[0]
    for i in rng.choice(fail_idx, 4, replace=False):
        extra.append((code, int(i), int((i + 1) % len(ds.expert_clean[code])), None, 900000 + int(i)))
batches.append(DATA.collate([ds[d] for d in extra]))
print(f"loaded {len(batches)} batches in {time.time() - t0:.0f} s", flush=True)

# ------------------------------------------------------------------------------------------------------------------ V21
v21_n, v21_maxloss, v21_maxgrad = 0, 0.0, 0.0
for bb in batches:
    B = len(bb["meta"])
    T = bb["teachers"].float()
    nt = bb["n_teach"]
    P4r = torch.zeros(B, 32, 8, 3)
    m4 = []
    for b in range(B):
        kk = int(nt[b])
        P4r[b, :kk] = T[b, :kk]                                 # matched slots set to the teachers
        P4r[b, kk:] = torch.randn(32 - kk, 8, 3) * 5
        m4.append({j: j for j in range(kk)})
    P4r.requires_grad_(True)
    pairs = [(i, i ^ 1) for i in range(0, B, 2)]
    lc, _ = L.loss_c_teacher(P4r, T, m4, bb["bad_paths"].float(), bb["n_bad"], pairs, ALPHA)
    gr = torch.autograd.grad(lc, P4r, allow_unused=True)[0]
    v21_n += int(((bb["n_bad"] > 0) & (nt > 0)).sum())
    v21_maxloss = max(v21_maxloss, float(lc))
    v21_maxgrad = max(v21_maxgrad, 0.0 if gr is None else float(gr.abs().max()))
record("V21", v21_n > 0 and v21_maxloss == 0.0 and v21_maxgrad == 0.0,
       dict(scenes_with_bad_paths_and_teachers=v21_n, max_loss_c=v21_maxloss, max_grad=v21_maxgrad, alpha=ALPHA))

# ------------------------------------------------------------------------------------------------------------------ V22
n_bad_tot, n_never_ok, n_bad_ok, n_scenes, n_paths_ok = 0, 0, 0, 0, 0
viol = []
for bb in batches:
    for s, (meta, bi) in enumerate(zip(bb["meta"], bb["bad_info"])):
        code = meta["ds"]
        o = ds.packs[code].blob(int(meta["pack_i"]))
        a = np.asarray(o["anchor_pool"], np.int64)
        row_of = {int(v): r + 1 for r, v in enumerate(a)}
        bad = set(bi["bad_anchors"])
        n_scenes += 1
        for an in bi["partner_anchors"]:
            r = row_of.get(int(an))
            should = r is not None and gates_fail_independent(o, r)
            if int(an) in bad:
                n_bad_tot += 1
                n_bad_ok += int(should)
                if not should:
                    viol.append((meta["token"], int(an), "in bad set but unlabelled or clean in this scene"))
            else:
                n_never_ok += int(not should)
                if should:
                    viol.append((meta["token"], int(an), "fails in this scene but missing from the bad set"))
        anch = ds.a8 if code == DATA.NAV else ds.a9
        nb = int(bb["n_bad"][s])
        n_paths_ok += int(torch.equal(bb["bad_paths"][s, :nb], torch.as_tensor(anch[np.asarray(bi["bad_anchors"], np.int64)]).float())
                          if nb else True)
        assert set(bi["bad_anchors"]) <= set(bi["partner_anchors"])
record("V22", not viol and n_bad_tot > 0 and n_paths_ok == n_scenes,
       dict(scenes=n_scenes, bad_paths=n_bad_tot, bad_paths_failing_here=n_bad_ok, violations=viol[:10],
            bad_paths_equal_anchor_paths=f"{n_paths_ok}/{n_scenes}"))

# ------------------------------------------------------------------------------------------------------------------ V23
# (a) the loader's flag (index, computed once) vs the stored expert facts (pack row 0), 500 + 500 training scenes
agree, n_chk = 0, 0
for code in (DATA.NAV, DATA.LEAD):
    for i in rng.choice(len(ds.expert_clean[code]), 500, replace=False):
        o = ds.packs[code].blob(int(ds.sc[code]["pack_i"][i]))
        agree += int(bool(ds.expert_clean[code][i]) == (not gates_fail_independent(o, 0)))
        n_chk += 1
# (b) gradient and weights on real batches, one round (so the per-sample terms are exact)
grad_fail0, grad_clean_pos, w_ok, n_fail_s, n_clean_s = True, True, True, 0, 0
for bb in batches:
    B = len(bb["meta"])
    props = (torch.randn(B, 32, 8, 3, generator=g) * 5)
    expert = bb["expert"].float().clone().requires_grad_(True)
    T, nt, clean = bb["teachers"].float(), bb["n_teach"], bb["expert_clean"].bool()
    loss, parts, mt = L.imitation([props], expert, T, nt, clean)
    ge = torch.autograd.grad(loss, expert)[0]
    for b in range(B):
        if clean[b]:
            n_clean_s += 1
            grad_clean_pos &= float(ge[b].abs().max()) > 0
        else:
            n_fail_s += 1
            grad_fail0 &= float(ge[b].abs().max()) == 0.0
    # the same loss rebuilt by hand with teacher weight 0.5 (clean) / 1.0 (fails)
    man = 0.0
    for b in range(B):
        e = float(torch.linalg.norm(props[b] - expert[b, None].detach(), dim=-1, ord=1).mean(-1).min())
        man += e if clean[b] else 0.0
        kk = int(nt[b])
        if kk:
            cost = torch.linalg.norm(props[b, None] - T[b, :kk, None], dim=-1, ord=1).mean(-1)
            m = mt[0][b]
            tm = float(cost[list(m.keys()), list(m.values())].mean())
            man += (0.5 if clean[b] else 1.0) * tm
    w_ok &= abs(man / B - float(loss)) < 1e-5
record("V23", agree == n_chk and grad_fail0 and grad_clean_pos and w_ok and n_fail_s > 0 and n_clean_s > 0,
       dict(flag_matches_stored_expert_facts=f"{agree}/{n_chk}", failing_expert_samples=n_fail_s, clean_expert_samples=n_clean_s,
            no_expert_gradient_where_expert_fails=grad_fail0, expert_gradient_where_clean=grad_clean_pos,
            loss_equals_hand_formula_teacher_weights_0p5_clean_1p0_fail=w_ok))

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "test_v31.json"), "w"), indent=1, default=str)
n_fail = sum(not v["passed"] for v in res.values())
print(f"\n{len(res) - n_fail}/{len(res)} passed")
raise SystemExit(1 if n_fail else 0)

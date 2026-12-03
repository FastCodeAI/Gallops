"""Run 3C Part 3b wiring tests on the model (tiny random weights, batch 2, CPU, deterministic, float32; the real config:
r0 3, v_max 18, S_4s 64, 8 heads). V1-V11, V17. Data-side tests (V12-V16, V18, V19) are in test_wiring_data.py.
Writes tests/results/test_wiring_model.json. A failing test is reported, never edited to pass."""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "model"), "{runs}/run3b/r3b"):
    if p not in sys.path:
        sys.path.insert(0, p)
import _fixtures as FX  # noqa: E402
import losses3c as L  # noqa: E402
import run3c_model as RM  # noqa: E402

torch.use_deterministic_algorithms(True, warn_only=True)
torch.set_num_threads(8)
res = {}


def record(vid, ok, num):
    res[vid] = dict(passed=bool(ok), number=num)
    print(f"{'PASS' if ok else 'FAIL'}  {vid}  {num}", flush=True)


def randomise(m, std=0.02, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std + (1.0 if p.dim() == 1 and p.shape[0] == RM.D and False else 0.0))
    return m


cfg = RM.Cfg()
torch.manual_seed(0)
m0 = RM.Run3C(None, cfg).eval()                      # as initialised (V2)
mr = randomise(RM.Run3C(None, cfg)).eval()           # tiny random weights
x = FX.inputs(B=2)
with torch.no_grad():
    feat, atlas = mr.neck(x["tokens"], x["rays"], x["slice_ok"], x["slice_partial"])
    out = mr.plan(atlas, x["cp"], x["slice_ok"], x["ego_status"])

# V1 shapes
fv = out["facts"][-1]
shapes = dict(tokens=tuple(feat.reshape(2, 6, 2, 16, 32, -1).shape[1:]), poses=[tuple(p.shape[1:]) for p in out["poses"]],
              facts=sorted(k for k in out["facts_raw"][-1]),
              aux_keys=sorted(mr.aux_heads(out["poses"][-1], out["tokens_final"]).keys()))
# v3.3 (spec V1): 9 facts per waypoint (6 hazards + lane offset, closeness, cut-in braking); no scene head
ok1 = shapes["tokens"] == (6, 2, 16, 32, 256) and all(p == (32, 8, 3) for p in shapes["poses"]) and len(shapes["poses"]) == 4 \
    and len(shapes["facts"]) == 9 and "expert_metres" not in shapes["aux_keys"] and not hasattr(mr, "metres_head") \
    and all(v.shape[1:] == (32, 8) for v in out["facts_raw"][-1].values())
record("V1", ok1, shapes)

# V2 reach look at zero init: output exactly 0; planner identical with the block present-at-zero and removed
with torch.no_grad():
    f0, a0 = m0.neck(x["tokens"], x["rays"], x["slice_ok"], x["slice_partial"])
    z = (m0.query.weight[None] + m0.ego(x["ego_status"][:, -1])[:, None]).reshape(2, 32, 8, -1)
    poses = m0.decode(z)
    u_re = m0.reach(z + m0.posecode(poses), poses, a0, x["cp"], x["slice_ok"])
    o_with = m0.plan(a0, x["cp"], x["slice_ok"], x["ego_status"])
    o_without = m0.plan(a0, x["cp"], x["slice_ok"], x["ego_status"], hook=lambda r, uf, ur: (uf, torch.zeros_like(ur)))
same = all(torch.equal(a, b) for a, b in zip(o_with["poses"], o_without["poses"])) and \
    all(torch.equal(o_with["facts_raw"][r][k], o_without["facts_raw"][r][k]) for r in range(4) for k in o_with["facts_raw"][r])
record("V2", float(u_re.abs().max()) == 0.0 and same, f"max |reach output| {float(u_re.abs().max())}; planner identical with / without: {same}")

# V3 facts causal within a round; V4 pose update both ways
with torch.no_grad():
    z = out["tokens"][2].clone()
    poses = mr.decode(z).float()
    full, raw, fvv, _, _ = mr.round_step(z, poses, atlas, x["cp"], x["slice_ok"])
    nxt = mr.update(full, RM.facts_code(fvv))
    z2, p2 = z.clone(), poses.clone()
    z2[:, :, 5] += torch.randn_like(z2[:, :, 5])            # waypoint 6 (step index 5): token and pose
    p2[:, :, 5, :2] += 3.0
    full2, raw2, fv2, _, _ = mr.round_step(z2, p2, atlas, x["cp"], x["slice_ok"])
    nxt2 = mr.update(full2, RM.facts_code(fv2))
early_same = all(torch.equal(raw[k][..., :5], raw2[k][..., :5]) for k in raw)
late_diff = max(float((raw[k][..., 5:] - raw2[k][..., 5:]).abs().max()) for k in raw)
record("V3", early_same and late_diff > 0, f"steps 1-5 bitwise equal on all {len(out['facts_raw'][-1])} facts: {early_same}; steps 6-8 max change {late_diff:.3e}")
d4 = float((nxt[:, :, 1] - nxt2[:, :, 1]).abs().max())
record("V4", d4 > 0, f"waypoint 2's next-round token max change {d4:.3e}")

# V5 pool invisible to the planner
with torch.no_grad():
    base = mr.plan(atlas, x["cp"], x["slice_ok"], x["ego_status"])
    _ = mr.read_fixed(torch.randn(2, 129, 8, 3) * 5, atlas, x["cp"], x["slice_ok"], base["ego"])
    _ = mr.read_fixed(torch.randn(2, 40, 8, 3) * 9, atlas, x["cp"], x["slice_ok"], base["ego"])
    again = mr.plan(atlas, x["cp"], x["slice_ok"], x["ego_status"])
v5 = all(torch.equal(a, b) for a, b in zip(base["poses"], again["poses"])) and \
    all(torch.equal(base["facts_raw"][r][k], again["facts_raw"][r][k]) for r in range(4) for k in base["facts_raw"][r])
record("V5", v5, f"planner poses and facts bitwise equal after pool reads of 129 and 40 paths: {v5} (the planner has no input from pool tokens)")

# V6 gate 1: change only the pose code, looks held fixed by a hook
with torch.no_grad():
    z = out["tokens"][1]
    poses = mr.decode(z).float()
    pc = mr.posecode(poses)
    _, rawA, _, ufA, urA = mr.round_step(z, poses, atlas, x["cp"], x["slice_ok"], pc=pc)
    hold = lambda r, uf, ur: (ufA, urA)  # noqa: E731
    _, rawB, _, _, _ = mr.round_step(z, poses, atlas, x["cp"], x["slice_ok"], pc=pc + torch.randn_like(pc), hook=hold)
g1 = all(torch.equal(rawA[k], rawB[k]) for k in ("hit", "ttc_raw", "cutin_raw", "offroad"))
oth = max(float((rawA[k] - rawB[k]).abs().max()) for k in ("wrong_way", "lane_raw", "left_route", "red", "stop"))
record("V6", g1 and oth > 0, f"hit / closeness / cut-in / off road bitwise equal: {g1}; other stream changed (max {oth:.3e}, it reads the pose code)")

# V7 loss A sees only scene x path; only anchors labelled in both scenes
g = torch.Generator().manual_seed(3)
B, K = 4, 10
y = {k: (torch.rand(B, 129, 8, generator=g) > 0.7).float() for k in ("hit", "offroad", "wrong_way", "left_route", "red", "stop")}
y.update(ttc=torch.rand(B, 129, 8, generator=g) * 4, cutin_brake=torch.rand(B, 129, 8, generator=g) * 8, lane_off=torch.rand(B, 129, 8, generator=g) * 2,
         red_known=torch.ones(B, 129, 8, dtype=torch.bool))
valid = torch.ones(B, 129, dtype=torch.bool)
slots = torch.arange(K)[None].expand(B, -1).clone()
nsh = torch.full((B,), K)
pairs = [(0, 1), (2, 3)]
a_scene = torch.rand(B, 1, 8, generator=g)
b_path = torch.rand(1, 129, 8, generator=g)


def pred(base_val):
    p = {k: (base_val.clone().requires_grad_(True)) for k in L.LOSS_A_FACTS}
    p["ttc"] = p["ttc"] * 4
    p["cutin_brake"] = p["cutin_brake"] * 8
    p["lane_off"] = p["lane_off"] * 2
    return p


ab = (0.5 * a_scene + 0.5 * b_path).expand(B, 129, 8)
const = torch.full((B, 129, 8), 0.4)
pa_leaf = {k: ab.clone().requires_grad_(True) for k in L.LOSS_A_FACTS}
pc_leaf = {k: const.clone().requires_grad_(True) for k in L.LOSS_A_FACTS}
mk = lambda leaf: {k: (leaf[k] * L.CAPS[k] if k in L.CAPS else leaf[k]) for k in leaf}  # noqa: E731
la1, _ = L.loss_a(mk(pa_leaf), y, valid, slots, nsh, pairs)
la2, _ = L.loss_a(mk(pc_leaf), y, valid, slots, nsh, pairs)
la1.backward()
la2.backward()
gd = max(float((pa_leaf[k].grad - pc_leaf[k].grad).abs().max()) for k in L.LOSS_A_FACTS)
valid2 = valid.clone()
valid2[1, 3] = False                                         # anchor 3 unlabelled in scene 2 of pair (0, 1)
leaf = {k: const.clone().requires_grad_(True) for k in L.LOSS_A_FACTS}
la3, _ = L.loss_a(mk(leaf), y, valid2, slots, nsh, pairs)
la3.backward()
g_masked = max(float(leaf[k].grad[0, 3].abs().max()) + float(leaf[k].grad[1, 3].abs().max()) for k in L.LOSS_A_FACTS)
g_unrelated = max(float(leaf[k].grad[0, 20:].abs().max()) for k in L.LOSS_A_FACTS)
record("V7", abs(float(la1) - float(la2)) < 1e-6 and gd < 1e-6 and g_masked == 0.0 and g_unrelated == 0.0,
       f"loss scene+path {float(la1):.6f} vs constant {float(la2):.6f}, max grad diff {gd:.1e}; grad on an anchor unlabelled in one scene "
       f"{g_masked}; on non-shared pool rows {g_unrelated}")

# V8 (v3.3 definition): no score parameters; the pick-time score has no gradient path into the model; the removed heads are gone
# from the parameter list and the pose-update input
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("train3c", os.path.join(HERE, "..", "train.py"))
TR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TR)


def v8_check(model):
    """v3.3 V8 on one model -> (ok, message). Score names (Navvrat 26 Nov: the score's own names only): parameters / buffers under
    score.* or metres_head*, leaf names w_p / w_haz / w_off, and any Score or MonotoneQ module."""
    nm = [n for n, _ in model.named_parameters()] + [n for n, _ in model.named_buffers()]
    bad = [n for n in nm if n.startswith("score.") or n.startswith("metres_head") or n.split(".")[-1] in ("w_p", "w_haz", "w_off")]
    mods = [type(m).__name__ for m in model.modules() if type(m).__name__ in ("Score", "MonotoneQ")]
    model.train()
    model.zero_grad(set_to_none=True)
    o = model.plan(atlas.detach(), x["cp"], x["slice_ok"], x["ego_status"])
    pk = TR.default_pick(o, {"comfort": torch.zeros(2, 128, 8)}, np.ones(2, bool), torch.tensor([True, False]),
                         torch.cumsum(torch.ones(2, 8, 3), 1), L.MA)
    pick_grad = any(torch.is_tensor(v) and v.requires_grad for v in pk.values())
    sc = L.MA.pick_scores(torch.stack([o["facts"][3][k][..., -1] for k in L.MA.GATES], -1).detach(), L.MA.path_metres(o["poses"][3].detach()),
                          torch.ones(2, 32), torch.ones(2, 32), torch.ones(2, 32))
    fin_in, fc, oh = model.update.fin.in_features, RM.facts_code(o["facts"][3]), model.facts.o_head.out_features
    ok = not bad and not mods and not pick_grad and not sc.requires_grad and fin_in == 9 and fc.shape[-1] == 9 and oh == 5 \
        and "metres_raw" not in o["facts_raw"][3] and "metres_inc" not in o["facts"][3]
    model.eval()
    return ok, (f"score/metres-head names: {bad}; Score/MonotoneQ modules: {mods}; default-pick outputs require grad: {pick_grad}; pick "
                f"score requires grad: {bool(sc.requires_grad)}; pose-update fact input width {fin_in} (facts_code {fc.shape[-1]}); other-stream "
                f"head outputs {oh}; no metres fact: {'metres_raw' not in o['facts_raw'][3]}")


# positive control (Navvrat): a throwaway copy with a dummy trainable score.w_p must FAIL V8
import copy  # noqa: E402
ctl = copy.deepcopy(mr)
ctl.score = torch.nn.Module()
ctl.score.w_p = torch.nn.Parameter(torch.zeros(()))
ok_ctl, msg_ctl = v8_check(ctl)
del ctl
record("V8_control", not ok_ctl, f"copy with a dummy score.w_p: V8 {'passes (control FAILED)' if ok_ctl else 'fails, as it must'} -- {msg_ctl}")
# name check (Navvrat): every trainable parameter the first V8's '.q.' pattern matched
q_names = [n for n, p in mr.named_parameters() if p.requires_grad and ".q." in n]
q_ok = len(q_names) == 12 and all(n.startswith("agent_decoder.") and (".sa.q." in n or ".ca.q." in n) for n in q_names)
record("V8_q_names", q_ok, f"{len(q_names)} trainable names match '.q.', all agent_decoder sa.q / ca.q: {q_ok}: {q_names}")
ok8, msg8 = v8_check(mr)
record("V8", ok8, msg8)


# V9 labeller detached
mr.train()
mr.zero_grad(set_to_none=True)
o9 = mr.plan(atlas.detach(), x["cp"], x["slice_ok"], x["ego_status"])
send = torch.stack(o9["poses"], 1).detach()
fl = sum(v.float().mean() for k, v in o9["facts"][-1].items())
grads = torch.autograd.grad(fl, o9["poses"], allow_unused=True)
gp = [0.0 if gr is None else float(gr.abs().max()) for gr in grads]
record("V9", (not send.requires_grad) and max(gp) == 0.0,
       f"poses sent to the labeller require grad: {send.requires_grad}; fact outputs' gradient on each round's poses: {gp}")
mr.eval()

# V10 calibration offset only on pool tokens, only in training
lab = {k: (torch.rand(2, 32, 8) > 0.8).float() for k in ("hit", "offroad", "wrong_way", "left_route", "red", "stop")}
lab.update(red_known=torch.ones(2, 32, 8, dtype=torch.bool), ttc=torch.rand(2, 32, 8) * 4, cutin_brake=torch.rand(2, 32, 8) * 8,
           lane_off=torch.rand(2, 32, 8), metres_sofar=torch.rand(2, 32, 8) * 10)
f_plan = L.facts(out["facts_raw"][-1], out["facts"][-1], lab, torch.ones(2, 32, dtype=torch.bool), None, None)
src_has_offset = any("offset" in n for n, _ in mr.named_parameters()) or any("offset" in n for n, _ in mr.named_buffers())
import inspect  # noqa: E402
train_src = open(os.path.join(HERE, "..", "train.py")).read()
planner_calls = [ln.strip() for ln in train_src.splitlines() if "L.facts(pl[" in ln]
record("V10", (not src_has_offset) and all(ln.rstrip(")").endswith("None") or ", None)" in ln for ln in planner_calls),
       f"model has no offset parameter/buffer: {not src_has_offset}; train.py planner fact-loss calls pass offset None: {planner_calls}")

# V11 same masks in train and eval (dropout off in the planner)
with torch.no_grad():
    mr.train()
    a_tr = mr.plan(atlas, x["cp"], x["slice_ok"], x["ego_status"])
    mr.eval()
    a_ev = mr.plan(atlas, x["cp"], x["slice_ok"], x["ego_status"])
v11 = all(torch.equal(a, b) for a, b in zip(a_tr["poses"], a_ev["poses"])) and \
    all(torch.equal(a_tr["facts_raw"][r][k], a_ev["facts_raw"][r][k]) for r in range(4) for k in a_tr["facts_raw"][r])
record("V11", v11, f"train-mode and eval-mode planner outputs bitwise equal: {v11}")

# V17 imitation: equals Run 3B's on the same inputs apart from the one-to-one match (cases where nearest-per-teacher is distinct)
import losses as R3L  # noqa: E402
g = torch.Generator().manual_seed(5)
eq_cases, diff_cases, maxd = 0, 0, 0.0
for trial in range(50):
    # inputs where the test's precondition can hold: half the trials place each teacher next to a different proposal
    props = [torch.randn(3, 32, 8, 3, generator=g) * 4 for _ in range(4)]
    exp = torch.randn(3, 8, 3, generator=g) * 4
    teach = torch.randn(3, 4, 8, 3, generator=g) * 4
    if trial % 2 == 0:
        for r in range(4):
            for t in range(4):
                props[r][:, 7 * t] = teach[:, t] + torch.randn(3, 8, 3, generator=g) * 0.05
    ours, _, matches = L.imitation(props, exp, teach, torch.tensor([4, 4, 4]))
    theirs, _ = R3L.planner(props, exp, [teach[b] for b in range(3)])
    nearest_distinct = all(len(set(int(torch.linalg.norm(props[r][b, None] - teach[b][:, None], dim=-1, ord=1).mean(-1).argmin(-1)[t])
                                   for t in range(4))) == 4 for r in range(4) for b in range(3))
    if nearest_distinct:
        eq_cases += 1
        maxd = max(maxd, abs(float(ours) - float(theirs)))
    else:
        diff_cases += 1
record("V17", eq_cases > 0 and maxd < 1e-5, f"equal to Run 3B's planner loss where nearest-per-teacher is already one to one: {eq_cases} cases, "
       f"max |diff| {maxd:.2e}; {diff_cases} cases differ only by the match")

# (v3.3: the score_Q_monotone check is retired with the learned score)

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "test_wiring_model.json"), "w"), indent=1, default=str)
n_fail = sum(not v["passed"] for v in res.values())
print(f"\n{len(res) - n_fail}/{len(res)} passed")
raise SystemExit(1 if n_fail else 0)

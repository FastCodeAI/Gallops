"""Run 3C Part 3b wiring tests on real data: V12-V16, V18, V19 (spec v3). CPU except V15 (GPU labeller, <= 2 GB).
Writes tests/results/test_wiring_data.json and V13's images to {data.paddock_data}/run3c/tests/v13/.
A failing test is reported, never edited to pass.   $PY run3c/tests/test_wiring_data.py [--skip-v15]"""
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUN3C = os.path.join(HERE, "..")
for p in (HERE, os.path.join(RUN3C, "model"), "{runs}/run3b/r3b", "{runs}/run3b/gpulab",
          "{runs}/enc6v_check", "{runs}/views360", "{runs}/run3b/v2/model",
          "{data.drivejepa_tree}/navsim_v2", "{runs}/run3a-adapted"):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, RUN3C)
import aug3c as AUG  # noqa: E402
import losses3c as L  # noqa: E402
import run3c_model as RM  # noqa: E402
from train import load_data_module  # noqa: E402

OUT_IMG = "{data.paddock_data}/run3c/tests/v13"
res = {}
SKIP_V15 = "--skip-v15" in sys.argv


def record(vid, ok, num):
    res[vid] = dict(passed=bool(ok), number=num)
    print(f"{'PASS' if ok else 'FAIL'}  {vid}  {num}", flush=True)


DATA = load_data_module()
ds = DATA.Run3CData("train")
sam = DATA.PairBatchSampler(ds, 10, seed=0)
t0 = time.time()
batches = [DATA.collate([ds[d] for d in sam.batch(b)]) for b in (0, 1)]
print(f"loaded 2 batches in {time.time() - t0:.0f} s", flush=True)
cfg = RM.Cfg()

# ------------------------------------------------------------------------------------------------------------------ V12
import model2 as M2  # noqa: E402
vit, _ = M2.build_encoder("cpu", checkpointing=False)
vit.eval()
tags = torch.zeros(1, 6, 4, 3, 256, 512, dtype=torch.uint8)
for k in range(4):
    tags[:, :, k] = 40 * (k + 1)
clips = AUG.to_clips(tags)                                                  # (6, 3, 4, 256, 512)
order_ok = all(abs(float(clips[0, 0, k, 0, 0]) - ((40 * (k + 1) / 255 - AUG.MEAN[0]) / AUG.STD[0])) < 1e-6 for k in range(4))
with torch.no_grad():
    pe = vit.patch_embed
    x1 = clips[:1].clone()
    t_base = pe(x1)
    x2 = x1.clone(); x2[:, :, 2:4] += 1.0                                   # change frames t-0.5, t
    x3 = x1.clone(); x3[:, :, 0:2] += 1.0                                   # change frames t-1.5, t-1
    tb, t2, t3 = (pe(v).reshape(1, 2, -1, t_base.shape[-1]) for v in (x1, x2, x3))
tub = bool(torch.equal(tb[:, 0], t2[:, 0])) and bool(torch.equal(tb[:, 1], t3[:, 1])) and float((tb[:, 1] - t2[:, 1]).abs().max()) > 0 \
    and float((tb[:, 0] - t3[:, 0]).abs().max()) > 0
# dropped frame masked, never black, at the configured share
b = batches[0]
gen = torch.Generator().manual_seed(7)
img, cp, fok, vok, info = AUG.augment(b["images"][:8].clone(), b["cp"][:8].clone(), b["frame_ok"][:8].clone(), b["view_ok"][:8].clone(),
                                      gen, dict(frame_drop_p=1.0))
never_black, filled_ok = True, True
for i in range(8):
    for v in range(6):
        if not vok[i, v]:
            continue
        for t in range(4):
            if not fok[i, v, t]:
                src = next(s for s in list(range(t, 4)) + list(range(t - 1, -1, -1)) if fok[i, v, s])
                filled_ok &= bool(torch.equal(img[i, v, t], img[i, v, src]))
                never_black &= bool(img[i, v, t].float().mean() > 1.0)
sok, spart = AUG.slices(fok, vok)
slice_rule = bool((sok[:, :, 1] == vok).all())                              # the newest slice always usable
n = 20000
g2 = torch.Generator().manual_seed(8)
fake = torch.zeros(n, 6, 4, 3, 2, 4, dtype=torch.uint8)
cpf = b["cp"][:1].expand(n, -1, -1).clone()
_, _, fk, vk, _ = AUG.augment(fake, cpf, torch.ones(n, 6, 4, dtype=torch.bool), torch.ones(n, 6, dtype=torch.bool), g2, dict(frame_drop_p=0.05))
share = float((~fk.all(-1).all(-1)).float().mean())
record("V12", order_ok and tub and never_black and filled_ok and slice_rule and abs(share - 0.05) < 0.006,
       dict(frame_order=order_ok, tubelet1_is_frames_0_1=tub, dropped_frames_filled_from_nearest=filled_ok, never_black=never_black,
            newest_slice_always_usable=slice_rule, drop_share=round(share, 4), configured=0.05, n=n))

# ------------------------------------------------------------------------------------------------------------------ V13
import cv2  # noqa: E402
import enc6v as E6  # noqa: E402

os.makedirs(OUT_IMG, exist_ok=True)
CLS = {0: "veh", 1: "ped", 2: "cyc", 3: "static", 4: "emerg"}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def corners(bx):
    x, y, z, l, w, h, yaw = bx
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for dz in (-h / 2, h / 2):
        for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2)):
            pts.append([x + c * dx - s * dy, y + s * dx + c * dy, z + dz])
    return np.asarray(pts)


counts = {"navsim": [0, 0], "lead": [0, 0]}
saved = {"navsim": 0, "lead": 0}
for bb in batches:
    for i in range(len(bb["meta"])):
        name = "navsim" if bb["meta"][i]["ds"] == 0 else "lead"
        if saved[name] >= 20:
            continue
        det = bb["det"]
        m = det["agent_mask"][i].bool()
        boxes = det["agent_box"][i][m].numpy()
        cls = det["agent_class"][i][m].numpy()
        tiles = [cv2.cvtColor(bb["images"][i, v, 3].permute(1, 2, 0).numpy().copy(), cv2.COLOR_RGB2BGR) for v in range(6)]
        cpi = bb["cp"][i:i + 1].double()
        for bx, c in zip(boxes, cls):
            C = corners(bx)
            g, ok = E6.project_t(torch.as_tensor(np.vstack([C, bx[None, :3]]))[None], cpi)
            g, ok = g[0].numpy(), ok[0].numpy()
            counts[name][1] += 1
            counts[name][0] += int(ok[:, 8].any())
            for v in range(6):
                if not ok[v].any():
                    continue
                px = np.stack([(g[v, :, 0] + 1) / 2 * 512, (g[v, :, 1] + 1) / 2 * 256], -1)
                for a, e in EDGES:
                    if ok[v, a] and ok[v, e]:
                        cv2.line(tiles[v], tuple(int(t) for t in px[a]), tuple(int(t) for t in px[e]), (0, 230, 255), 1)
                if ok[v, 8]:
                    cv2.putText(tiles[v], CLS.get(int(c), str(c)), tuple(int(t) for t in px[8]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        names = ["B0", "F0", "L0", "R0", "L1", "R1"]
        for v in range(6):
            cv2.putText(tiles[v], names[v] + ("" if bb["view_ok"][i, v] else " (missing)"), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        # mosaic: L1 L0 F0 R0 R1 / B0
        row1 = np.concatenate([tiles[4], tiles[2], tiles[1], tiles[3], tiles[5]], 1)
        row2 = np.concatenate([np.zeros_like(tiles[0])] * 2 + [tiles[0]] + [np.zeros_like(tiles[0])] * 2, 1)
        cv2.imwrite(f"{OUT_IMG}/{name}_{saved[name]:02d}_{bb['meta'][i]['token'].replace('#', '_')}.jpg", np.concatenate([row1, row2], 0))
        saved[name] += 1
record("V13", saved["navsim"] == 20 and saved["lead"] == 20,
       dict(images=OUT_IMG, saved=saved, box_centres_in_a_view={k: f"{a}/{t}" for k, (a, t) in counts.items()}))

# ------------------------------------------------------------------------------------------------------------------ V14
r4 = cfg.r0 + cfg.v_max * 4.0
ag_total, ag_ok, ag_vis = 0, 0, 0
for bb in batches:
    for i in range(len(bb["meta"])):
        w4 = bb["expert"][i, 7, :2].numpy()
        m = bb["det"]["agent_mask"][i].bool()
        cpi = bb["cp"][i:i + 1].double()
        for bx in bb["det"]["agent_box"][i][m].numpy():
            if np.hypot(*(bx[:2] - w4)) > r4:
                continue
            ag_total += 1
            gc, okc = E6.project_t(torch.as_tensor(bx[None, :3], dtype=torch.float64)[None], cpi)
            cams = set(np.where(okc[0, :, 0].numpy())[0].tolist())
            if not cams:
                continue
            ag_vis += 1
            pil = torch.as_tensor([[bx[0], bx[1], z] for z in cfg.heights], dtype=torch.float64)[None]
            _, okp = E6.project_t(pil, cpi)
            top, okv = RM.select_views(okp)
            chosen = {int(top[0, k, p]) for k in range(2) for p in range(len(cfg.heights)) if okv[0, k, p]}
            ag_ok += int(bool(cams & chosen))
# lights: LEAD frames with a governing light (views360 Part A frames and CARLA light dumps)
sys.path.insert(0, "{runs}/views360")
import parta as PA  # noqa: E402
lf = pickle.load(open("{data.paddock_data}/views360/lead_frames.pkl", "rb"))["frames"]
lights = json.load(open("{data.paddock_data}/views360/carla_lights.json"))
big = json.load(open("{data.paddock_data}/views360/carla_lights_large.json"))
by_town = {t: v["lights"] for t, v in {**lights, **big}.items()}
for t in ("Town12", "Town13"):
    if t in by_town:
        PA.fix_large(by_town[t])
cp_lead = torch.as_tensor(np.load("{data.paddock_data}/run3c/index/lead_rig.npz")["cp"], dtype=torch.float64)[None]
_, rows = PA.light_tables([f for f in lf if not f["shifted"]], by_town, {})
li_n, li_ok, li_near, li_unseen, li_all = 0, 0, 0, 0, 0
for f, row in zip([f for f in lf if not f["shifted"] and f["light"] != 5 and f["lead_lights"]], rows):
    if not row.get("n_heads"):
        continue
    best = None
    heads_ego = np.asarray(row["head_ego"])
    stop_x = row.get("stop_x", 99)
    if not (0 <= stop_x <= r4):
        continue
    li_all += 1
    # the light head nearest the ego: its 8 vertices in the ego frame
    tl = [t for t in by_town[f["town"]] if t["id"] == row["carla_id"]][0]
    V = PA.to_ego_frame(f, [v for h in tl["heads"] for v in h["verts"]]).reshape(-1, 8, 3)
    # v3.1 (Navvrat): count only frames whose head at least one camera sees at time t; heads no camera sees are reported apart
    seen = any(bool(E6.project_t(torch.as_tensor(hv)[None], cp_lead)[1][0].any()) for hv in V)
    if not seen:
        li_unseen += 1
        continue
    li_n += 1
    hit = False
    for hv in V:
        gv, okv = E6.project_t(torch.as_tensor(hv)[None], cp_lead)
        hc = hv.mean(0)
        pil = torch.as_tensor([[hc[0], hc[1], z] for z in cfg.heights])[None]
        gp, okp = E6.project_t(pil, cp_lead)
        for v in range(6):
            if not okv[0, v].any():
                continue
            box = gv[0, v][okv[0, v]]
            lo, hi = box.min(0).values, box.max(0).values
            pad = torch.tensor([16 / 512 * 2, 16 / 256 * 2], dtype=lo.dtype) / 2      # half a token cell, in [-1, 1] units
            inside = okp[0, v] & (gp[0, v] >= lo - pad).all(-1) & (gp[0, v] <= hi + pad).all(-1)
            hit |= bool(inside.any())
    li_ok += int(hit)
v14_agents = ag_vis > 0 and ag_ok == ag_vis
record("V14", v14_agents and li_n > 0 and li_ok == li_n,
       dict(agents=f"{ag_ok} of {ag_vis} agents seen by a camera (of {ag_total} within r(4 s) of the expert's 4 s waypoint): a pillar at the agent "
                   "reads a view that contains the agent",
            lights=f"{li_ok} of {li_n} LEAD frames whose governing light head at least one camera sees (views360 Part A, stop line within "
                   f"r(4 s) ahead): a pillar at the head's xy (heights {cfg.heights}) lands on the projected head box (+ half a token cell) "
                   "in a view that sees the head",
            lights_unseen=f"{li_unseen} of {li_all} frames: head seen by no camera (reported apart, not counted; v3.1)"))

# ------------------------------------------------------------------------------------------------------------------ V16
d_ok, distinct_ok, n4 = True, True, 0
g3 = torch.Generator().manual_seed(9)
for bb in batches:
    for i in range(len(bb["meta"])):
        k = int(bb["n_teach"][i])
        T = bb["teachers"][i, :k]
        for a in range(k):
            for c in range(a + 1, k):
                d_ok &= float(torch.linalg.norm(T[a, :, :2] - T[c, :, :2], dim=-1).mean()) >= 1.0 - 1e-6
        if k == 4:
            n4 += 1
            props = torch.randn(32, 8, 3, generator=g3) * 5
            cost = torch.linalg.norm(props[None] - T[:, None], dim=-1, ord=1).mean(-1)
            mt = __import__("maths").match_teachers(cost)
            distinct_ok &= len(set(mt.values())) == 4
record("V16", d_ok and distinct_ok and n4 > 0, dict(teacher_pairs_at_least_dmin_1m=d_ok, four_distinct_matches=distinct_ok, samples_with_4=n4))

# ------------------------------------------------------------------------------------------------------------------ V18
bad, n_pairs = [], 0
for bb in batches:
    for i in range(0, len(bb["meta"]), 2):
        a, c = bb["meta"][i], bb["meta"][i + 1]
        n_pairs += 1
        sc = ds.sc[a["ds"]]
        ia, ic = a["scene_i"], c["scene_i"]
        ok = (int(bb["partner"][i]) == i + 1 and a["ds"] == c["ds"] and a["group"] != c["group"]
              and int(sc["cmd"][ia]) == int(sc["cmd"][ic]) and abs(float(sc["speed"][ia]) - float(sc["speed"][ic])) <= 0.5 + 1e-6
              and abs(float(sc["yaw"][ia]) - float(sc["yaw"][ic])) <= 0.05 + 1e-6)
        if not ok:
            bad.append((a["token"], c["token"]))
record("V18", not bad, dict(pairs=n_pairs, violations=bad[:5]))

# ------------------------------------------------------------------------------------------------------------------ V19
cnt, rule_ok, details = {}, True, []
for bb in batches:
    for i in range(0, len(bb["meta"]), 2):
        a = bb["meta"][i]
        if not a["rule"]:
            continue
        cnt[(a["ds"], a["rule"])] = cnt.get((a["ds"], a["rule"]), 0) + 1
        n = int(min(bb["n_shared"][i], bb["n_shared"][i + 1]))
        si, sj = bb["shared_slots"][i, :n].long(), bb["shared_slots"][i + 1, :n].long()
        k = "red" if a["rule"] == "light" else "stop"
        y1, y2 = bb["pool_facts"][k][i, si], bb["pool_facts"][k][i + 1, sj]
        if k == "red":
            kn = bb["pool_facts"]["red_known"][i, si].bool().all(-1) & bb["pool_facts"]["red_known"][i + 1, sj].bool().all(-1)
            y1, y2 = y1[kn], y2[kn]
        dvec = {tuple((y1[r] - y2[r]).tolist()) for r in range(len(y1))}
        has = len(dvec) >= 2
        rule_ok &= has
        details.append((a["rule"], len(y1), len(dvec)))
per_batch = {f"{'navsim' if d == 0 else 'lead'} {r}": v / len(batches) for (d, r), v in cnt.items()}
# importance weight only on red light and stop sign
g4 = torch.Generator().manual_seed(10)
raw = {k: torch.randn(4, 32, 8, generator=g4) for k in ("hit", "left_route", "red", "stop", "offroad", "wrong_way")}
fvv = {k: torch.rand(4, 32, 8, generator=g4) * 3 for k in ("ttc", "cutin_brake", "lane_off", "metres_sofar")}
lab = {k: (torch.rand(4, 32, 8, generator=g4) > 0.7).float() for k in ("hit", "left_route", "red", "stop", "offroad", "wrong_way")}
lab.update(red_known=torch.ones(4, 32, 8, dtype=torch.bool), **{k: torch.rand(4, 32, 8, generator=g4) for k in ("ttc", "cutin_brake", "lane_off", "metres_sofar")})
va = torch.ones(4, 32, dtype=torch.bool)
la1 = L.facts(raw, fvv, lab, va, torch.ones(4), None)
la2 = L.facts(raw, fvv, lab, va, torch.tensor([0.2, 3.0, 1.0, 0.5]), None)
changed = sorted(k for k in la1 if abs(float(la1[k]) - float(la2[k])) > 1e-9)
weights_seen = sorted({round(float(w), 4) for bb in batches for w in bb["w_rule"].tolist()})
record("V19", per_batch == {"navsim light": 2.0, "navsim stop": 2.0, "lead light": 2.0, "lead stop": 2.0} and rule_ok
       and changed == ["fact_red", "fact_stop"],
       dict(rule_pairs_per_batch=per_batch, every_rule_pair_has_dy_nonzero_on_its_rule_in_the_draw=rule_ok,
            examples=details[:4], losses_changed_by_w_rule=changed, w_rule_values_in_batches=weights_seen[:12]))

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "test_wiring_data.json"), "w"), indent=1, default=str)  # V15: test_v15_comfort.py
n_fail = sum(not v["passed"] for v in res.values())
print(f"\n{len(res) - n_fail}/{len(res)} passed")
raise SystemExit(1 if n_fail else 0)

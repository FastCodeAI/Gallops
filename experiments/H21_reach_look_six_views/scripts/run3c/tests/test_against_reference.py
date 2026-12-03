"""Run 3C Part 3a item 2: our implementation (run3c/model/maths.py, torch float64) against the reference
(tests/run3c_reference.py, numpy) on the same inputs, atol 1e-5. M1-M14 of the spec. Prints one line per ID with the number
behind it and writes tests/results/test_against_reference.json. Run: $PY run3c/tests/test_against_reference.py"""
import json
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import maths as M  # noqa: E402
import run3c_reference as R  # noqa: E402

ATOL = 1e-5
rng = np.random.default_rng(20261125)
res = {}


def t(x):
    return torch.as_tensor(np.asarray(x, np.float64))


def record(mid, ok, num):
    res[mid] = dict(passed=bool(ok), number=num)
    print(f"{'PASS' if ok else 'FAIL'}  {mid}  {num}", flush=True)


# M1 hazard -> P(by t)
H = rng.uniform(0, 1, (1000, 8))
d = float(np.abs(M.cumulative_from_hazard(t(H)).numpy() - R.cumulative_from_hazard(H)).max())
record("M1", d <= ATOL, f"max |diff| {d:.2e} over 1000 x 8")

# M2 joint survival; per-fact first occurrence
d1 = d2 = 0.0
for _ in range(500):
    F = int(rng.integers(1, 5))
    hz = rng.uniform(0, 0.6, (F, 8))
    d1 = max(d1, float(np.abs(M.survival(t(hz)).numpy() - R.survival(hz)).max()))
    d2 = max(d2, float(np.abs(M.p_first(t(hz)).numpy() - R.p_first(hz)).max()))
record("M2", max(d1, d2) <= ATOL, f"survival {d1:.2e}, p_first {d2:.2e} over 500 random sets")

# M3 path score and step values, incl. R3's numbers
cases = [([1.0] * 8, [[0, 0, 0, 0, 0.9, 0, 0, 0]], [2.0], 2.235), ([0.5] * 8, [[0] * 8], [2.0], 2.563),
         ([1.0] * 8, [[0] * 8], [2.0], 5.126), ([0.0] * 8, [[0] * 8], [2.0], 0.0)]
dm, ours = 0.0, []
for prog, hz, w, want in cases:
    s, sv = M.path_score(t(prog), t(hz), w)
    rs, rsv = R.path_score(prog, hz, w)
    dm = max(dm, abs(float(s) - rs), float(np.abs(sv.numpy() - rsv).max()))
    ours.append(round(float(s), 3))
for _ in range(500):
    F = int(rng.integers(1, 5))
    prog, hz, w = rng.uniform(0, 1.2, 8), rng.uniform(0, 0.5, (F, 8)), rng.uniform(0.1, 3, F)
    q, poff = rng.uniform(0, 1, 8), rng.uniform(0, 1, 8)
    wp, woff = float(rng.uniform(0.2, 2)), float(rng.uniform(0, 2))
    s, sv = M.path_score(t(prog), t(hz), t(w), t(q), t(poff), wp, woff)
    rs, rsv = R.path_score(prog, hz, w, q, poff, wp, woff)
    dm = max(dm, abs(float(s) - rs), float(np.abs(sv.numpy() - rsv).max()))
record("M3", dm <= ATOL and ours == [2.235, 2.563, 5.126, 0.0], f"R3 scores {ours}; max |diff| {dm:.2e} (4 + 500 random)")

# M4 monotone, 1,000 random cases
ok_h = ok_p = True
for _ in range(1000):
    prog, hz, w = rng.uniform(0, 1.2, 8), rng.uniform(0, 0.4, (3, 8)), rng.uniform(0.1, 3, 3)
    base = float(M.path_score(t(prog), t(hz), t(w))[0])
    f, s_ = int(rng.integers(3)), int(rng.integers(8))
    hz2 = hz.copy(); hz2[f, s_] = min(1.0, hz2[f, s_] + 0.2)
    ok_h &= float(M.path_score(t(prog), t(hz2), t(w))[0]) <= base + 1e-9
    p2 = prog.copy(); p2[s_] += 0.3
    ok_p &= float(M.path_score(t(p2), t(hz), t(w))[0]) >= base - 1e-9
record("M4", ok_h and ok_p, f"falls with hazard {ok_h}, rises with progress {ok_p} (1000 cases)")

# M5 loss B and p_true
dl = dp = 0.0
for sc, y in [([2.0, 2.5, 0.0], [0.95, 0.80, 0.20]), ([3.0, 2.0, 0.0], [0.95, 0.80, 0.20])]:
    lo, pt = M.loss_b(t([sc]), t([y]))
    rl, rpt = R.loss_b(sc, y)
    dl, dp = max(dl, abs(float(lo) - rl)), max(dp, float(np.abs(pt.numpy()[0] - rpt).max()))
for _ in range(300):
    n = int(rng.integers(2, 40))
    sc, y, T_ = rng.normal(0, 2, n), rng.uniform(0, 1, n), float(rng.uniform(0.05, 1))
    lo, pt = M.loss_b(t([sc]), t([y]), T_)
    rl, rpt = R.loss_b(sc, y, T_)
    dl, dp = max(dl, abs(float(lo) - rl)), max(dp, float(np.abs(pt.numpy()[0] - rpt).max()))
record("M5", max(dl, dp) <= ATOL, f"loss max |diff| {dl:.2e}, p_true {dp:.2e} (worked example 0.934 / 0.533 + 300 random)")

# M6 best-k regret, loss C
dr = dc = 0.0
for _ in range(500):
    vals, best, k = rng.uniform(0, 1, 32), float(rng.uniform(0.5, 1.2)), int(rng.integers(1, 9))
    dr = max(dr, abs(float(M.mean_regret_best_k(t(vals), t(best), k)) - R.mean_regret_best_k(vals, best, k)))
    r = rng.uniform(0, 1, 4); m = float(rng.uniform(0, 1))
    dc = max(dc, abs(float(M.loss_c(*[t(x) for x in r], m)) - R.loss_c(*r, m)))
record("M6", max(dr, dc) <= ATOL, f"regret {dr:.2e}, loss C {dc:.2e} (500 random)")

# M7 calibration offset
do = 0.0
for _ in range(500):
    a, b = rng.uniform(0.001, 0.999, 2)
    do = max(do, abs(float(M.calibration_offset(t(a), t(b))) - float(R.calibration_offset(a, b))))
record("M7", do <= ATOL, f"max |diff| {do:.2e} (500 random)")

# M8 teacher matching
same = True
for _ in range(300):
    n_t = int(rng.integers(1, 5))
    cost = rng.uniform(0, 5, (n_t, 32))
    same &= M.match_teachers(t(cost)) == R.match_teachers(cost)
cost = np.array([[0.1, 0.2, 5, 5, 5], [0.15, 0.25, 5, 5, 5], [5, 5, 0.3, 0.4, 5], [5, 5, 0.35, 0.3, 5]])
mt = M.match_teachers(t(cost))
record("M8", same and len(set(mt.values())) == 4, f"equal on 300 random; R8 case {mt}")

# M9 reach points
dpts, inside = 0.0, True
for _ in range(500):
    tt, r0, vm = float(rng.uniform(0.5, 4)), float(rng.uniform(0, 5)), float(rng.uniform(8, 24))
    S = int(rng.integers(8, 65))
    rho0, th0, drh, dth = rng.uniform(0, 1, S), rng.uniform(-np.pi, np.pi, S), rng.normal(0, 3, S), rng.normal(0, 3, S)
    pxy = rng.uniform(-30, 30, 2)
    ours_p = M.reach_points(t(pxy), tt, r0, vm, t(rho0), t(th0), t(drh), t(dth)).numpy()
    ref_p = R.reach_points(pxy, tt, r0, vm, rho0, th0, drh, dth)
    dpts = max(dpts, float(np.abs(ours_p - ref_p).max()))
    inside &= bool(np.all(np.linalg.norm(ours_p - pxy, axis=1) <= R.reach_radius(tt, r0, vm) + 1e-9))
record("M9", dpts <= ATOL and inside, f"max |diff| {dpts:.2e}, all inside r(t) {inside} (500 random)")

# M10 validity: pinhole vs reference; NAVSIM through project() (enc6v.project_t vs views360 geom.project + in_image)
K = np.array([[256.0, 0, 256], [0, 256.0, 128], [0, 0, 1]])
pc = np.concatenate([rng.uniform([-40, -20, -10], [40, 20, 60], (5000, 3)), [[0, 0, 10.0], [0, 0, -5.0], [30.0, 0, 5.0], [0, 0, 0.05]]])
same_pin = bool((M.pinhole_valid(t(pc), t(K), 512, 256).numpy() == R.pinhole_valid(pc, K, 512, 256)).all())
nav_note = "NAVSIM: skipped (no calibration file)"
same_nav = True
try:
    sys.path.insert(0, "{runs}/enc6v_check")
    sys.path.insert(0, "{runs}/views360")
    import geom as G
    import enc6v as E6
    calib = pickle.load(open("{data.paddock_data}/enc6v_check/nav/nav_calib.pkl", "rb"))["frames"]  # enc6v train6.py:48
    tok = sorted(calib)[0]
    c = calib[tok]
    cams = [G.navsim_cam(c["cams"][k], c["lidar2ego"]) for k in E6.NAV_CAMS]
    cp = np.stack([E6.cam_params(cam, "nav") for cam in cams]).astype(np.float64)
    P = rng.uniform([-60, -60, -3], [60, 60, 8], (20000, 3))
    grid, ok = E6.project_t(torch.as_tensor(P)[None], torch.as_tensor(cp)[None])
    n_diff = 0
    for v, cam in enumerate(cams):
        u, vv, z, okp = G.project(P, cam, True)
        S6 = E6.SHAPES["nav"]
        cam2 = dict(cam, W=S6["W"], rows=S6["rows"])
        ref_ok = G.in_image(u, vv, okp, cam2)
        n_diff += int((ok[0, v].numpy() != ref_ok).sum())
    same_nav = n_diff == 0
    nav_note = f"NAVSIM project_t vs geom.project+in_image: {n_diff} of {6 * len(P)} (point, camera) flags differ (token {tok})"
except Exception as e:  # noqa: BLE001
    nav_note = f"NAVSIM check error: {e!r}"
    same_nav = False
record("M10", same_pin and same_nav, f"pinhole equal on {len(pc)} points: {same_pin}; {nav_note}")

# M11 double difference and loss A, per step
dd = dla = 0.0
for _ in range(500):
    p, y = rng.uniform(0, 1, (5, 2, 2, 8)), (rng.uniform(0, 1, (5, 2, 2, 8)) > 0.6).astype(float)
    ours_d = M.double_difference(t(p[..., 0, 0, :]), t(p[..., 0, 1, :]), t(p[..., 1, 0, :]), t(p[..., 1, 1, :])).numpy()
    ref_d = R.double_difference(p[..., 0, 0, :], p[..., 0, 1, :], p[..., 1, 0, :], p[..., 1, 1, :])
    dd = max(dd, float(np.abs(ours_d - ref_d).max()))
    ours_l, _ = M.loss_a(t(p), t(y), torch.ones(p.shape, dtype=torch.bool))
    dla = max(dla, abs(float(ours_l) - R.loss_a(p, y, per_step=True)))
y2 = np.array([[1.0, 0.0], [0.0, 0.0]])
l_shape = float(M.loss_a(t([[0.3, 0.1], [0.3, 0.1]]), t(y2))[0])
l_see = float(M.loss_a(t([[0.9, 0.1], [0.1, 0.05]]), t(y2))[0])
record("M11", max(dd, dla) <= ATOL and abs(l_shape - 1.0) < 1e-9 and abs(l_see - 0.0625) < 1e-9,
       f"Δ {dd:.2e}, per-step loss {dla:.2e} (500 random); R11 shape-only {l_shape:.4f}, seeing {l_see:.4f}")

# M12 loss C v3.1 (teacher swap): 500 random sets of slots, teachers and bad paths, alpha in [0, 1]; n = 0 included
rng12 = np.random.default_rng(12)
d12, n_zero_bad = 0.0, 0
for _ in range(500):
    k, n = int(rng12.integers(1, 5)), int(rng12.integers(0, 5))
    n_zero_bad += n == 0
    Tr = rng12.normal(0, 5, (k, 8, 2)); Nr = rng12.normal(0, 5, (n, 8, 2)); Pr = rng12.normal(0, 5, (k, 8, 2))
    a_ = float(rng12.uniform(0, 1))
    ours = float(M.loss_c_teacher(t(Pr), t(Tr), t(Nr), a_))
    d12 = max(d12, abs(ours - R.loss_c_teacher(Pr, Tr, Nr, a_)))
# the R12 worked cases through our function
T12 = np.zeros((1, 8, 2)); T12[0, :, 1] = np.linspace(1, 8, 8)
N12 = np.zeros((1, 8, 2)); N12[0, :, 1] = np.linspace(2, 16, 8)
dd12 = float(R.path_l1(T12[0], N12[0]))
w12 = [float(M.loss_c_teacher(t(T12), t(T12), t(N12), 0.5)), float(M.loss_c_teacher(t(N12), t(T12), t(N12), 0.5)),
       float(M.loss_c_teacher(t((T12 + N12) / 2), t(T12), t(N12), 0.5))]
ok12 = abs(w12[0]) < 1e-12 and abs(w12[1] - 1.5 * dd12) < 1e-9 and abs(w12[2] - 0.5 * dd12) < 1e-9
record("M12", d12 <= ATOL and ok12, f"max |diff| {d12:.2e} over 500 random sets (alpha in [0, 1], {n_zero_bad} with no bad paths); "
       f"R12 cases: teacher {w12[0]:.3g}, on bad path {w12[1]:.4f} (= 1.5 d {1.5 * dd12:.4f}), halfway {w12[2]:.4f} (= 0.5 d {0.5 * dd12:.4f})")

# M13 progress ratio v3.2: 500 random metres and expert metres (incl. waiting steps and negative metres), and the path score built on it
rng13 = np.random.default_rng(13)
d13r = d13s = 0.0
n_wait = n_cap = 0
for _ in range(500):
    em = rng13.uniform(0, 3, 8)
    em[rng13.uniform(0, 1, 8) < 0.2] = rng13.uniform(0, 0.25)          # some steps where the expert waits
    mm = rng13.uniform(-0.5, 30, 8)
    floor = float(rng13.choice([0.25, 0.1, 0.5]))
    ours = M.progress_ratio(t(mm), t(em), floor).numpy()
    ref = R.progress_ratio(mm, em, floor)
    d13r = max(d13r, float(np.abs(ours - ref).max()))
    n_wait += int((em < floor).sum()); n_cap += int(((em >= floor) & (mm > em)).sum())
    hz = rng13.uniform(0, 0.3, (3, 8)); w = rng13.uniform(0.1, 3, 3); q = rng13.uniform(0, 1, 8); po = rng13.uniform(0, 1, 8)
    wp, wo = float(rng13.uniform(0.1, 2)), float(rng13.uniform(0, 2))
    so, svo = M.path_score(t(ours), t(hz), t(w), t(q), t(po), wp, wo)
    sr, svr = R.path_score(ref, hz, w, q, po, wp, wo)
    d13s = max(d13s, abs(float(so) - sr), float(np.abs(svo.numpy() - svr).max()))
# R13's worked cases through our function
e13 = np.array([2.0, 2.0, 0.1, 0.0, 2.0, 2.0, 0.2, 2.0])
c13 = [M.progress_ratio(t([6.0] * 8), t(e13)).numpy().tolist(), M.progress_ratio(t([0.0] * 8), t(e13)).numpy().tolist(),
       float(M.progress_ratio(t([1.0] * 8), t([2.0] * 8)).numpy()[0])]
ok13 = c13[0] == [1.0] * 8 and c13[1] == [0, 0, 1, 1, 0, 0, 1, 0] and abs(c13[2] - 0.5) < 1e-12
record("M13", d13r <= ATOL and d13s <= ATOL and ok13,
       f"ratio max |diff| {d13r:.2e}, score + step values {d13s:.2e} (500 random; {n_wait} waiting steps, {n_cap} capped); "
       f"R13 cases: faster {c13[0][:2]}..., stop {c13[1]}, half {c13[2]}")

# M14 v3.3 pick-time score and pick: 500 random sets (facts, metres, m in [0, 1], w >= 0, both rulers, veto on and off)
rng14 = np.random.default_rng(14)
d14 = {k: 0.0 for k in ("path_metres", "gate_product", "progress_best_safe", "progress_fixed", "pick_scores")}
pick_eq, n_pick, n_all1 = 0, 0, 0
for _ in range(500):
    K = int(rng14.integers(2, 33))
    poses = np.cumsum(rng14.normal(0, 1.5, (K, 8, 2)) + np.array([0.0, float(rng14.uniform(0, 3))]), 1)
    if rng14.uniform() < 0.15:
        poses = poses * 0.05                                          # a scene where nothing makes d_min (every path 1)
    pf = rng14.uniform(0, 1, (K, 6)) * (rng14.uniform(0, 1, (K, 6)) < 0.5)
    mm = rng14.uniform(0, 1, 6); ww = rng14.uniform(0, 5, 4) + 1e-3
    to, lo, co = (rng14.uniform(0, 1, K) < 0.8).astype(float), (rng14.uniform(0, 1, K) < 0.8).astype(float), (rng14.uniform(0, 1, K) < 0.9).astype(float)
    mt_r = R.path_metres(poses); mt_o = M.path_metres(t(poses)).numpy()
    d14["path_metres"] = max(d14["path_metres"], float(np.abs(mt_r - mt_o).max()))
    g_r = R.gate_product(pf, mm); g_o = M.gate_product(t(pf), tuple(mm)).numpy()
    d14["gate_product"] = max(d14["gate_product"], float(np.abs(g_r - g_o).max()))
    dmin = float(rng14.choice([0.0, 2.5, 5.0, 10.0])); dref = float(rng14.choice([30.0, 45.0, 60.0]))
    pb_r = R.progress_best_safe(mt_r, g_r, dmin); pb_o = M.progress_best_safe(t(mt_r), t(g_r), dmin).numpy()
    n_all1 += int(np.all(pb_r == 1.0))
    d14["progress_best_safe"] = max(d14["progress_best_safe"], float(np.abs(pb_r - pb_o).max()))
    d14["progress_fixed"] = max(d14["progress_fixed"], float(np.abs(R.progress_fixed(mt_r, dref) - M.progress_fixed(t(mt_r), dref).numpy()).max()))
    for ruler in ("best", "fixed"):
        s_r = R.pick_scores(pf, mt_r, to, lo, co, m=mm, w=ww, ruler=ruler, d_min=dmin, d_ref=dref)
        s_o = M.pick_scores(t(pf), t(mt_r), t(to), t(lo), t(co), m=tuple(mm), w=tuple(ww), ruler=ruler, d_min=dmin, d_ref=dref).numpy()
        d14["pick_scores"] = max(d14["pick_scores"], float(np.abs(s_r - s_o).max()))
        ph = rng14.uniform(0, 1, K)
        for tau in (None, 0.1, 0.3, 0.5, 0.0):
            n_pick += 1
            pick_eq += int(R.pick(s_r, ph, tau) == int(M.pick(t(s_r), t(ph), tau)))
# the R14 worked cases through our functions
z6 = np.zeros(6); p70 = z6.copy(); p70[0] = 0.7; pr = z6.copy(); pr[3] = 0.95
c1 = M.pick_scores(t([p70, z6]), t([20.0, 10.0]), t([1.0, 1.0]), t([1.0, 1.0]), t([1.0, 1.0])).numpy()
c2 = M.pick_scores(t([z6, pr, pr]), t([0.0, 20.0, 15.0]), t(np.ones(3)), t(np.ones(3)), t(np.ones(3))).numpy()
c3 = [int(M.pick(t([0.9, 0.5]), t([0.6, 0.0]), 0.3)), int(M.pick(t([0.9, 0.5]), t([0.6, 0.4]), 0.3))]
ok14 = max(d14.values()) <= ATOL and pick_eq == n_pick and c1[1] > c1[0] and int(np.argmax(c2)) == 0 and c3 == [1, 1]
record("M14", ok14, f"max |diff| {', '.join(f'{k} {v:.1e}' for k, v in d14.items())} (500 random, both rulers, {n_all1} ruler-A sets all 1); "
       f"pick equal {pick_eq}/{n_pick} (veto off and tau 0, 0.1, 0.3, 0.5); R14 cases: slow clean {np.round(c1, 3).tolist()}, red light "
       f"{np.round(c2, 3).tolist()}, veto {c3}")

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "test_against_reference.json"), "w"), indent=1)
n_fail = sum(not v["passed"] for v in res.values())
print(f"\n{len(res) - n_fail}/{len(res)} passed")
raise SystemExit(1 if n_fail else 0)

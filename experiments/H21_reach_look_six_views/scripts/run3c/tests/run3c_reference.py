"""Run 3C reference maths and self-tests (numpy only, CPU).

Purpose: give the coding agent exact reference values for every formula in
claude/run3c-spec.md, so its implementation can be checked number for number.

Run:   python -I run3c_reference.py        (prints each test and PASS/FAIL)
Use:   import these functions in a test next to the real implementation and
       compare outputs on the same inputs (tolerance 1e-5 unless stated).

Conventions
- Steps t = 1..8 (0.5 s apart). Arrays have a last axis of length 8.
- Hazard h[t] = P(first occurrence at step t | nothing before).
- gamma = 0.9 as in Run 3B.
"""
import numpy as np

GAMMA = 0.9
T = 8


# ---------------------------------------------------------------- hazards
def cumulative_from_hazard(h):
    """P(event by step t) = 1 - prod_{tau<=t} (1 - h_tau)."""
    h = np.asarray(h, dtype=np.float64)
    return 1.0 - np.cumprod(1.0 - h, axis=-1)


def survival(hazards):
    """Surv_t = prod over hazard facts and steps <= t of (1 - h).
    hazards: array (F, 8) or list of 8-vectors, one per hazard fact."""
    hz = np.atleast_2d(np.asarray(hazards, dtype=np.float64))
    per_step_clean = np.prod(1.0 - hz, axis=0)          # all facts clean at step t
    return np.cumprod(per_step_clean)                   # (8,)


def p_first(hazards):
    """P_first,f(t) = h_{f,t} * prod_{tau<t} (1 - h_{f,tau}): each fact with its OWN
    survival, not the joint one. Returns (F, 8).

    Why not the joint survival: with Surv_{t-1} (all facts) a cheap early event
    (a stop sign at 1 s) would shrink the chance of an expensive later one (a hit
    at 3 s) and could RAISE the score. Test R4 catches that. With each fact's own
    survival, more hazard always moves its first occurrence earlier, so with
    discounting the cost can only grow."""
    hz = np.atleast_2d(np.asarray(hazards, dtype=np.float64))
    own = np.cumprod(1.0 - hz, axis=-1)
    own_prev = np.concatenate([np.ones((hz.shape[0], 1)), own[:, :-1]], axis=-1)
    return own_prev * hz


# ---------------------------------------------------------------- score
def path_score(prog, hazards, w_hazard, q=None, p_off=None, w_p=1.0, w_off=0.0,
               gamma=GAMMA):
    """S = sum_t gamma^t [ Surv_t * w_p * prog_t * Q_t
                           - sum_f w_f * P_first,f(t) - w_off * P_off(t) ]
    prog: (8,) metres gained / expert's metres per step.
    hazards: (F, 8); w_hazard: (F,) weights >= 0.
    q: (8,) quality in [0, 1] (default 1). p_off: (8,) off-road prob (default 0)."""
    prog = np.asarray(prog, dtype=np.float64)
    hz = np.atleast_2d(np.asarray(hazards, dtype=np.float64))
    w = np.asarray(w_hazard, dtype=np.float64).reshape(-1, 1)
    q = np.ones(T) if q is None else np.asarray(q, dtype=np.float64)
    p_off = np.zeros(T) if p_off is None else np.asarray(p_off, dtype=np.float64)
    g = gamma ** np.arange(1, T + 1)
    s = survival(hz)
    cost = (w * p_first(hz)).sum(axis=0)
    step_value = g * (s * w_p * prog * q - cost - w_off * p_off)
    return step_value.sum(), step_value


def progress_ratio(metres, expert_metres, floor=0.25):
    """v3.2 progress per step, as fed to path_score:
    prog_t = min(1, metres_t / expert_t)  where the expert moves at least `floor` m in step t;
    prog_t = 1 for every path            where it moves less (waiting, queueing): progress then
                                          ranks nobody and the facts decide, as NAVSIM's EP and our
                                          LEAD target do.
    Without the cap a path driving on while the expert waits got 20-2,000x progress (smoke run, 26 Nov)."""
    m = np.asarray(metres, dtype=np.float64); e = np.asarray(expert_metres, dtype=np.float64)
    moving = e >= floor
    ratio = np.minimum(1.0, np.maximum(m, 0.0) / np.where(moving, e, 1.0))
    return np.where(moving, ratio, 1.0)


# ---------------------------------------------------------------- v3.3 pick-time score (no training)
GATES = ("hit", "off_road", "wrong_way", "red_light", "stop_sign", "left_route")
DEFAULT_M = np.array([0.0, 0.0, 0.0, 0.0, 0.8, 0.0])   # from the rulebooks: NAVSIM zeroes, B2D stop sign x0.8
DEFAULT_W = np.array([5.0, 5.0, 2.0, 2.0])               # progress, TTC ok, lane ok, comfort (NAVSIM's weights)


def path_metres(poses_xy):
    """Metres a path travels: arc length from the ego (origin) through its 8 waypoints. (K, 8, 2) -> (K,)."""
    p = np.asarray(poses_xy, dtype=np.float64)
    p = np.concatenate([np.zeros(p.shape[:-2] + (1, 2)), p], axis=-2)
    return np.linalg.norm(np.diff(p, axis=-2), axis=-1).sum(axis=-1)


def gate_product(p_fail, m=DEFAULT_M):
    """Expected multiplier: prod_f (1 - (1 - m_f) * P_f). p_fail: (K, 6) chance of each failure within 4 s;
    m_f in [0, 1] = what that failure leaves of the score (0: zeroes it, 1: harmless)."""
    p = np.asarray(p_fail, dtype=np.float64); m = np.asarray(m, dtype=np.float64)
    return np.prod(1.0 - (1.0 - m) * p, axis=-1)


def progress_best_safe(metres, gate, d_min=5.0):
    """Ruler A: metres / max_j(metres_j * gate_j), capped at 1. If no path can be expected to make d_min metres
    while staying clean (red light, queue, everything dangerous), progress ranks nobody: every path gets 1."""
    mt = np.asarray(metres, dtype=np.float64); g = np.asarray(gate, dtype=np.float64)
    norm = np.max(mt * g)
    if norm < d_min:
        return np.ones_like(mt)
    return np.minimum(1.0, mt / norm)


def progress_fixed(metres, d_ref):
    """Ruler B: metres / a constant, capped at 1."""
    return np.minimum(1.0, np.asarray(metres, dtype=np.float64) / d_ref)


def pick_scores(p_fail, metres, ttc_ok, lane_ok, comfort, m=DEFAULT_M, w=DEFAULT_W, ruler="best", d_min=5.0, d_ref=60.0):
    """score_k = gate_k * (w_p prog_k + w_t ttc_ok_k + w_l lane_ok_k + w_c comfort_k) / sum(w)."""
    g = gate_product(p_fail, m)
    prog = progress_best_safe(metres, g, d_min) if ruler == "best" else progress_fixed(metres, d_ref)
    w = np.asarray(w, dtype=np.float64)
    q = (w[0] * prog + w[1] * np.asarray(ttc_ok) + w[2] * np.asarray(lane_ok) + w[3] * np.asarray(comfort)) / w.sum()
    return g * q


def pick(scores, p_hit_early=None, tau=None):
    """Highest score. Optional veto: drop paths whose early hit chance > tau; if all are dropped, take the
    lowest early hit chance (fallback)."""
    s = np.asarray(scores, dtype=np.float64)
    if tau is None or p_hit_early is None:
        return int(np.argmax(s))
    ph = np.asarray(p_hit_early, dtype=np.float64)
    ok = ph <= tau
    if not ok.any():
        return int(np.argmin(ph))
    return int(np.argmax(np.where(ok, s, -np.inf)))


# ---------------------------------------------------------------- loss B (retired in v3.3, kept for R5)
def softmax(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def loss_b(scores, y_true, temp=0.1):
    """Listwise: -sum_i p_true_i log softmax_i(S_i), p_true = softmax(y_true / T)."""
    p_true = softmax(np.asarray(y_true) / temp)
    log_q = np.log(softmax(scores))
    return float(-(p_true * log_q).sum()), p_true


# ---------------------------------------------------------------- loss C
def mean_regret_best_k(path_values, best_clean_value, k):
    """R(s, P): mean regret of the best k paths of a set, under scene s's labels.
    path_values: true scores of the 32 proposals under scene s."""
    v = np.sort(np.asarray(path_values, dtype=np.float64))[::-1][:k]
    return float(np.mean(best_clean_value - v))


def loss_c(r11, r22, r12, r21, margin):
    """RETIRED in v3.1 (Part 3 report: R comes from the detached live labeller, so this
    has no gradient in the model). Kept so R6 still documents the idea.
    max(0, m + R(s1,P1) + R(s2,P2) - R(s1,P2) - R(s2,P1))."""
    return max(0.0, margin + r11 + r22 - r12 - r21)


def path_l1(a, b):
    """Distance between paths: mean over waypoints and x, y of |a - b| (imitation's L1).
    a, b: (..., 8, 2)."""
    return np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)), axis=(-2, -1))


def loss_c_teacher(slots, teachers, bad, alpha=0.5):
    """Loss C v3.1, one scene s of a matched pair.
    slots:    (k, 8, 2) the k proposals the imitation loss matched to s's k teachers, in teacher order
    teachers: (k, 8, 2) s's rebuilt teachers
    bad:      (n, 8, 2) the PARTNER scene's teachers that FAIL a gate in s (labelled in s); n may be 0
    Per slot j:  own_j = L1(slot_j, T_j);  cross_j = min_n L1(slot_j, bad_n);
                 margin_j = alpha * min_n L1(T_j, bad_n)
    loss = mean_j max(0, margin_j + own_j - cross_j).   0 when n = 0.
    With alpha <= 1 the teachers themselves pay 0, so this never pulls against imitation."""
    slots = np.asarray(slots, dtype=np.float64); teachers = np.asarray(teachers, dtype=np.float64)
    bad = np.asarray(bad, dtype=np.float64).reshape(-1, *teachers.shape[-2:])
    if bad.shape[0] == 0 or slots.shape[0] == 0:
        return 0.0
    own = path_l1(slots, teachers)                                        # (k,)
    cross = np.min(path_l1(slots[:, None], bad[None]), axis=1)            # (k,)
    margin = alpha * np.min(path_l1(teachers[:, None], bad[None]), axis=1)
    return float(np.mean(np.maximum(0.0, margin + own - cross)))


# ---------------------------------------------------------------- loss A
def double_difference(v11, v12, v21, v22):
    """Delta = v(s1,k1) - v(s1,k2) - v(s2,k1) + v(s2,k2) = (gap in scene 1) - (gap in scene 2).
    Anything that depends only on the scene (a) or only on the path (b) cancels."""
    return np.asarray(v11) - np.asarray(v12) - np.asarray(v21) + np.asarray(v22)


def loss_a(p, y, per_step=False):
    """L_A = mean of (Delta p - Delta y)^2 over sets (and steps).
    p, y: predicted probability (or value) and label for the same two anchors in two
    matched scenes, shaped (..., 2, 2) = [scene, anchor], or (..., 2, 2, 8) with per_step=True."""
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if per_step:
        p = np.moveaxis(p, -1, 0); y = np.moveaxis(y, -1, 0)      # step first, then [..., 2, 2]
    dp = double_difference(p[..., 0, 0], p[..., 0, 1], p[..., 1, 0], p[..., 1, 1])
    dy = double_difference(y[..., 0, 0], y[..., 0, 1], y[..., 1, 0], y[..., 1, 1])
    return float(np.mean((dp - dy) ** 2))


# ---------------------------------------------------------------- calibration offset
def logit(p):
    p = np.asarray(p, dtype=np.float64)
    return np.log(p / (1.0 - p))


def calibration_offset(pi_draw, pi_test):
    """Added to the logit for POOL paths in training only (prior shift):
    log-odds(pi_draw) - log-odds(pi_test). Dropped at test."""
    return logit(pi_draw) - logit(pi_test)


# ---------------------------------------------------------------- teachers
def match_teachers(cost):
    """One-to-one match of teachers (rows) to proposals (cols), min total cost."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(np.asarray(cost))
    return dict(zip(r.tolist(), c.tolist()))


# ---------------------------------------------------------------- reach look geometry
def reach_radius(t_sec, r0, v_max):
    return r0 + v_max * t_sec


def reach_points(p_xy, t_sec, r0, v_max, rho0, theta0, d_rho, d_theta):
    """Points inside the disc: rho = clip(rho0 + tanh(d_rho), 0, 1),
    theta = theta0 + pi * tanh(d_theta). Returns (S, 2)."""
    r = reach_radius(t_sec, r0, v_max)
    rho = np.clip(np.asarray(rho0) + np.tanh(d_rho), 0.0, 1.0)
    th = np.asarray(theta0) + np.pi * np.tanh(d_theta)
    return np.asarray(p_xy)[None, :] + r * rho[:, None] * np.stack([np.cos(th), np.sin(th)], -1)


def pinhole_valid(points_cam, K, width, height, min_depth=0.1):
    """points_cam: (N, 3) in camera frame (z forward). Valid if depth > 0.1 m and
    the pixel lands inside the crop. NAVSIM must use project() with distortion;
    this pinhole version is only for the unit test."""
    pc = np.asarray(points_cam, dtype=np.float64)
    z = pc[:, 2]
    uv = (K @ pc.T).T
    u, v = uv[:, 0] / np.maximum(z, 1e-9), uv[:, 1] / np.maximum(z, 1e-9)
    return (z > min_depth) & (u >= 0) & (u < width) & (v >= 0) & (v < height)


# ================================================================= self-tests
def _close(a, b, tol=1e-3):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol)


def run_tests():
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    # R1 hazard -> cumulative, monotone, 'stays crashed'
    h = [0, 0, 0, 0, 0.9, 0, 0, 0]
    cum = cumulative_from_hazard(h)
    check("R1 hazard to cumulative", _close(cum, [0, 0, 0, 0, 0.9, 0.9, 0.9, 0.9]), np.round(cum, 3))
    rng = np.random.default_rng(0)
    hr = rng.uniform(0, 0.3, size=(1000, 8))
    check("R1b cumulative never decreases", np.all(np.diff(cumulative_from_hazard(hr), axis=-1) >= -1e-12))

    # R2 survival and first-occurrence with two hazard facts
    hz = np.array([[0, 0.5, 0, 0, 0, 0, 0, 0], [0, 0, 0.5, 0, 0, 0, 0, 0]])
    s = survival(hz)
    pf = p_first(hz)
    check("R2 survival", _close(s, [1, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]), np.round(s, 3))
    check("R2 first occurrence, each fact on its own", _close(pf[0], [0, 0.5, 0, 0, 0, 0, 0, 0]) and _close(pf[1], [0, 0, 0.5, 0, 0, 0, 0, 0]))
    # R2b the trap the joint version falls into: a cheap early event must never
    # make a path score higher than the same path without it
    w2 = [0.1, 5.0]                      # cheap event, expensive event
    late_hit = np.array([[0] * 8, [0, 0, 0, 0, 0, 0.9, 0, 0]])
    plus_cheap = late_hit.copy(); plus_cheap[0, 1] = 0.9
    a, _ = path_score([1.0] * 8, late_hit, w2)
    b, _ = path_score([1.0] * 8, plus_cheap, w2)
    check("R2b cheap early event never helps", b <= a + 1e-12, f"{a:.3f} vs {b:.3f}")

    # R3 score: the worked example on the page (w_p = 1, w_hit = 2, Q = 1)
    hit_keep = [0, 0, 0, 0, 0.9, 0, 0, 0]
    none = [0] * 8
    s_keep_car, sv = path_score([1.0] * 8, [hit_keep], [2.0])
    s_slow_car, _ = path_score([0.5] * 8, [none], [2.0])
    s_keep_free, _ = path_score([1.0] * 8, [none], [2.0])
    s_stop, _ = path_score([0.0] * 8, [none], [2.0])
    check("R3 keep lane, car braking = 2.235", _close(s_keep_car, 2.235), round(s_keep_car, 3))
    check("R3 step value at 2.5 s = -1.004", _close(sv[4], -1.004), round(sv[4], 3))
    check("R3 slow down = 2.563", _close(s_slow_car, 2.563), round(s_slow_car, 3))
    check("R3 keep lane, free road = 5.126", _close(s_keep_free, 5.126), round(s_keep_free, 3))
    check("R3 stop = 0", _close(s_stop, 0.0))
    check("R3 pick flips between scenes", (s_slow_car > s_keep_car) and (s_keep_free > s_slow_car))

    # R4 monotone: more hazard never raises S; more progress never lowers S
    ok_h, ok_p = True, True
    for _ in range(500):
        prog = rng.uniform(0, 1.2, 8)
        hzs = rng.uniform(0, 0.4, (3, 8))
        w = rng.uniform(0.1, 3, 3)
        base, _ = path_score(prog, hzs, w)
        f, t = rng.integers(3), rng.integers(8)
        hz2 = hzs.copy(); hz2[f, t] = min(1.0, hz2[f, t] + 0.2)
        ok_h &= path_score(prog, hz2, w)[0] <= base + 1e-9
        p2 = prog.copy(); p2[t] += 0.3
        ok_p &= path_score(p2, hzs, w)[0] >= base - 1e-9
    check("R4 score falls with hazard", ok_h)
    check("R4 score rises with progress", ok_p)

    # R5 loss B worked example (T = 0.1)
    yb = [0.95, 0.80, 0.20]
    lb_bad, p_true = loss_b([2.0, 2.5, 0.0], yb)
    lb_good, _ = loss_b([3.0, 2.0, 0.0], yb)
    check("R5 p_true", _close(p_true, [0.8172, 0.1823, 0.0005], 1e-4), np.round(p_true, 4))
    check("R5 loss, B on top = 0.934", _close(lb_bad, 0.934), round(lb_bad, 3))
    check("R5 loss, A on top = 0.533", _close(lb_good, 0.533), round(lb_good, 3))
    check("R5 invariant to adding a constant to all scores", _close(loss_b([5.0, 5.5, 3.0], yb)[0], lb_bad))

    # R6 loss C: blind generator can't meet the margin; seeing one can
    m = 0.5
    check("R6 blind pair = margin", _close(loss_c(0.20, 0.15, 0.20, 0.15, m), m))
    check("R6 seeing pair = 0", _close(loss_c(0.10, 0.05, 0.60, 0.30, m), 0.0))
    vals = np.array([0.9, 0.8, 0.85, 0.1] + [0.0] * 28)
    check("R6 mean regret of best 3", _close(mean_regret_best_k(vals, 0.95, 3), np.mean([0.05, 0.10, 0.15])))

    # R11 loss A: the worked example, and shape-only or scene-only predictions can't lower it
    y = np.array([[1.0, 0.0], [0.0, 0.0]])            # [scene, anchor]: keep lane hits only in scene 1
    check("R11 loss A, shape-only scorer = 1", _close(loss_a(np.array([[0.3, 0.1], [0.3, 0.1]]), y), 1.0))
    check("R11 loss A, seeing scorer = 0.0625", _close(loss_a(np.array([[0.9, 0.1], [0.1, 0.05]]), y), 0.0625))
    ok_add = True
    for _ in range(500):
        a = rng.uniform(-1, 1, 2); b = rng.uniform(-1, 1, 2)
        p_add = a[:, None] + b[None, :]                # any a(scene) + b(path)
        ok_add &= abs(float(double_difference(p_add[0, 0], p_add[0, 1], p_add[1, 0], p_add[1, 1]))) < 1e-12
    check("R11 any scene-part + path-part prediction gives Delta = 0", ok_add)
    yt = np.zeros((2, 2, 8)); yt[0, 0, 4:] = 1.0      # per step: hit from step 5 on, scene 1, anchor 1
    check("R11 per-step: Delta y is 0 before contact, 1 from contact on",
          _close(double_difference(yt[0, 0], yt[0, 1], yt[1, 0], yt[1, 1]), [0, 0, 0, 0, 1, 1, 1, 1]))
    check("R11 per-step loss, perfect prediction = 0", _close(loss_a(yt, yt, per_step=True), 0.0))
    check("R11 per-step loss, shape-only prediction = 0.5", _close(loss_a(np.zeros((2, 2, 8)) + 0.3, yt, per_step=True), 0.5))

    # R12 loss C v3.1 (teacher swap): never fights imitation, pays when the slot is not on its teacher
    T = np.zeros((1, 8, 2)); T[0, :, 1] = np.linspace(1, 8, 8)            # short path, stops before the car
    N = np.zeros((1, 8, 2)); N[0, :, 1] = np.linspace(2, 16, 8)           # partner's long path: crashes here
    d = float(path_l1(T[0], N[0]))
    check("R12 teacher itself pays 0 (alpha 0.5)", _close(loss_c_teacher(T, T, N, 0.5), 0.0))
    check("R12 teacher itself pays 0 (alpha 1)", _close(loss_c_teacher(T, T, N, 1.0), 0.0))
    check("R12 alpha above 1 would fight imitation", loss_c_teacher(T, T, N, 1.5) > 0.0, round(loss_c_teacher(T, T, N, 1.5), 3))
    check("R12 slot on the bad path pays (alpha+1)*d", _close(loss_c_teacher(N, T, N, 0.5), 1.5 * d), round(d, 3))
    check("R12 blind slot halfway pays alpha*d", _close(loss_c_teacher((T + N) / 2, T, N, 0.5), 0.5 * d))
    check("R12 no bad partner paths: 0", _close(loss_c_teacher(N, T, np.zeros((0, 8, 2)), 0.5), 0.0))
    ok_zero, ok_mono = True, True
    for _ in range(500):
        k, n = rng.integers(1, 5), rng.integers(1, 5)
        Tr = rng.normal(0, 5, (k, 8, 2)); Nr = rng.normal(0, 5, (n, 8, 2)); Pr = rng.normal(0, 5, (k, 8, 2))
        a_ = rng.uniform(0, 1)
        ok_zero &= loss_c_teacher(Tr, Tr, Nr, a_) <= 1e-12
        eps = rng.uniform(0.01, 1)
        ok_mono &= loss_c_teacher(Pr + eps * (Tr - Pr), Tr, Nr, a_) <= loss_c_teacher(Pr, Tr, Nr, a_) + 1e-9
    check("R12 teachers pay 0 for any alpha <= 1 (500 random)", ok_zero)
    check("R12 moving a slot toward its teacher never raises the loss (500 random)", ok_mono)

    # R13 progress ratio (v3.2): capped at 1, no ranking while the expert waits, bounded score
    e = np.array([2.0, 2.0, 0.1, 0.0, 2.0, 2.0, 0.2, 2.0])
    check("R13 faster than the expert is capped at 1", _close(progress_ratio([6.0] * 8, e)[[0, 1, 4, 5, 7]], 1.0))
    check("R13 expert waiting: every path gets 1", _close(progress_ratio([0.0] * 8, e)[[2, 3, 6]], 1.0) and _close(progress_ratio([9.0] * 8, e)[[2, 3, 6]], 1.0))
    check("R13 stopping while the expert moves gets 0", _close(progress_ratio([0.0] * 8, e)[[0, 1, 4, 5, 7]], 0.0))
    check("R13 half the expert's metres = 0.5", _close(progress_ratio([1.0] * 8, [2.0] * 8), 0.5))
    ok_b, ok_m = True, True
    for _ in range(500):
        em = rng.uniform(0, 3, 8); mm = rng.uniform(0, 30, 8)
        pr = progress_ratio(mm, em)
        ok_b &= np.all((pr >= 0) & (pr <= 1))
        ok_m &= np.all(progress_ratio(mm + rng.uniform(0, 1, 8), em) >= pr - 1e-12)
        sc, _ = path_score(pr, rng.uniform(0, 0.3, (3, 8)), [1.0, 1.0, 1.0])
        ok_b &= sc <= np.sum(GAMMA ** np.arange(1, 9)) + 1e-9
    check("R13 ratio in [0, 1] and score progress part bounded by sum of gamma^t (500 random)", ok_b)
    check("R13 more metres never lowers the ratio (500 random)", ok_m)

    # R14 v3.3 pick-time score: gates multiply, progress from the paths themselves
    z6 = np.zeros(6)
    check("R14 no failure chance: gate 1", _close(gate_product(z6), 1.0))
    p70 = z6.copy(); p70[0] = 0.7
    check("R14 70% hit, m 0: gate 0.3", _close(gate_product(p70), 0.3))
    ps = z6.copy(); ps[4] = 1.0
    check("R14 certain stop-sign violation, m 0.8: gate 0.8", _close(gate_product(ps), 0.8))
    check("R14 path metres of a straight 2 m/step path = 16", _close(path_metres(np.stack([np.zeros(8), 2.0 * np.arange(1, 9)], -1)[None]), [16.0]))
    one = np.ones(2)
    # the example from the chat: A drives on 20 m with 70% hit, B slows to 10 m clean
    sA_B = pick_scores(np.array([p70, z6]), np.array([20.0, 10.0]), one, one, one)
    check("R14 slow clean path beats fast 70%-hit path", sA_B[1] > sA_B[0], np.round(sA_B, 3))
    # free road: stop (0 m, clean) vs drive (20 m, clean)
    s_free = pick_scores(np.array([z6, z6]), np.array([0.0, 20.0]), one, one, one)
    check("R14 free road: driving beats stopping", s_free[1] > s_free[0], np.round(s_free, 3))
    # red light: moving paths almost surely run it, the stop path doesn't
    pr = z6.copy(); pr[3] = 0.95
    s_red = pick_scores(np.array([z6, pr, pr]), np.array([0.0, 20.0, 15.0]), np.ones(3), np.ones(3), np.ones(3))
    check("R14 red light: stopping wins", int(np.argmax(s_red)) == 0, np.round(s_red, 3))
    s_red_b = pick_scores(np.array([z6, pr, pr]), np.array([0.0, 20.0, 15.0]), np.ones(3), np.ones(3), np.ones(3), ruler="fixed")
    check("R14 red light, fixed ruler: stopping wins", int(np.argmax(s_red_b)) == 0, np.round(s_red_b, 3))
    ok_m, ok_b = True, True
    for _ in range(500):
        K = 8
        pf = rng.uniform(0, 1, (K, 6)); mt = rng.uniform(0, 40, K)
        mm = rng.uniform(0, 1, 6); ww = rng.uniform(0, 5, 4) + 1e-3
        args = (np.ones(K), np.ones(K), np.ones(K))
        for ruler in ("best", "fixed"):
            sc = pick_scores(pf, mt, *args, m=mm, w=ww, ruler=ruler)
            ok_b &= np.all((sc >= -1e-12) & (sc <= 1 + 1e-12))
            k, f = rng.integers(K), rng.integers(6)
            pf2 = pf.copy(); pf2[k, f] = min(1.0, pf2[k, f] + 0.2)
            if ruler == "fixed":   # with the fixed ruler a path's score depends only on its own facts
                ok_m &= pick_scores(pf2, mt, *args, m=mm, w=ww, ruler=ruler)[k] <= sc[k] + 1e-12
    check("R14 score in [0, 1] for any m in [0,1], w >= 0 (500 random)", ok_b)
    check("R14 more failure chance never raises a path's score (fixed ruler, 500 random)", ok_m)
    check("R14 veto drops a risky top path", pick([0.9, 0.5], [0.6, 0.0], tau=0.3) == 1)
    check("R14 veto with nothing left falls back to lowest risk", pick([0.9, 0.5], [0.6, 0.4], tau=0.3) == 1)

    # R7 calibration offset: a constant model trained on the balanced draw with the
    # offset recovers the test base rate. Closed form: BCE optimum of (b + off) on
    # draw data is logit(pi_draw), so b = logit(pi_draw) - off = logit(pi_test).
    for pd_, pt_ in [(0.5, 0.05), (0.5, 0.2), (0.3, 0.02)]:
        off = calibration_offset(pd_, pt_)
        b = logit(pd_) - off
        check(f"R7 offset recovers pi_test={pt_}", _close(1 / (1 + np.exp(-b)), pt_, 1e-9))

    # R8 teacher matching: 4 teachers to 4 different proposals
    cost = np.array([[0.1, 0.2, 5, 5, 5], [0.15, 0.25, 5, 5, 5], [5, 5, 0.3, 0.4, 5], [5, 5, 0.35, 0.3, 5]])
    mt = match_teachers(cost)
    check("R8 one-to-one, distinct proposals", len(set(mt.values())) == 4, mt)
    check("R8 nearest-per-teacher would reuse a proposal", int(np.argmin(cost[0])) == int(np.argmin(cost[1])))

    # R9 reach points stay inside the disc for any offsets
    inside = True
    for _ in range(200):
        t = rng.uniform(0.5, 4.0)
        pts = reach_points(np.array([3.0, 1.0]), t, 2.0, 10.0,
                           rho0=rng.uniform(0, 1, 16), theta0=rng.uniform(-np.pi, np.pi, 16),
                           d_rho=rng.normal(0, 3, 16), d_theta=rng.normal(0, 3, 16))
        inside &= np.all(np.linalg.norm(pts - np.array([3.0, 1.0]), axis=1) <= reach_radius(t, 2.0, 10.0) + 1e-9)
    check("R9 reach points inside r(t)", inside)

    # R10 projection validity: behind camera and outside crop are invalid
    K = np.array([[256.0, 0, 256], [0, 256.0, 128], [0, 0, 1]])
    pc = np.array([[0, 0, 10.0], [0, 0, -5.0], [30.0, 0, 5.0], [0, 0, 0.05]])
    check("R10 valid mask", list(pinhole_valid(pc, K, 512, 256)) == [True, False, False, False])

    n_fail = sum(1 for _, ok in results if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return n_fail == 0


if __name__ == "__main__":
    raise SystemExit(0 if run_tests() else 1)

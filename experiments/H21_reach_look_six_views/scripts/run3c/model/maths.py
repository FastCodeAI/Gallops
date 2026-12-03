"""Run 3C maths in torch (spec v3: Score and pick, Part 2 losses). Every function mirrors tests/run3c_reference.py and is checked
against it number for number (tests/test_against_reference.py, M1-M11). Steps on the last axis (8, 0.5 s apart)."""
import math

import numpy as np
import torch

GAMMA = 0.9
T = 8


# ------------------------------------------------------------------------------------------------------------- hazards
def cumulative_from_hazard(h):
    """P(event by step t) = 1 - prod_{tau <= t} (1 - h_tau). h (..., 8)."""
    return 1.0 - torch.cumprod(1.0 - h, dim=-1)


def survival(hz):
    """Joint 'still clean': prod over hazard facts and steps <= t of (1 - h). hz (..., F, 8) -> (..., 8)."""
    return torch.cumprod(torch.prod(1.0 - hz, dim=-2), dim=-1)


def p_first(hz):
    """Each fact's first occurrence from its OWN survival: h_{f,t} prod_{tau < t} (1 - h_{f,tau}). hz (..., F, 8) -> same."""
    own = torch.cumprod(1.0 - hz, dim=-1)
    own_prev = torch.cat([torch.ones_like(own[..., :1]), own[..., :-1]], dim=-1)
    return own_prev * hz


# --------------------------------------------------------------------------------------------------------------- score
def path_score(prog, hz, w_hazard, q=None, p_off=None, w_p=1.0, w_off=0.0, gamma=GAMMA):
    """S = sum_t gamma^t [ Surv_t w_p prog_t Q_t - sum_f w_f P_first,f(t) - w_off P_off(t) ].
    prog (..., 8); hz (..., F, 8); w_hazard (F,) >= 0 (tensor or list); q, p_off (..., 8) or None; w_p, w_off scalars or
    0-d tensors. Returns (S (...), step values (..., 8))."""
    w = torch.as_tensor(w_hazard, dtype=hz.dtype, device=hz.device)
    q = torch.ones_like(prog) if q is None else q
    p_off = torch.zeros_like(prog) if p_off is None else p_off
    g = gamma ** torch.arange(1, prog.shape[-1] + 1, dtype=prog.dtype, device=prog.device)
    cost = (w[:, None] * p_first(hz)).sum(dim=-2)
    step = g * (survival(hz) * w_p * prog * q - cost - w_off * p_off)
    return step.sum(-1), step


def progress_ratio(metres, expert, floor=0.25):
    """v3.2 progress per step (reference progress_ratio): min(1, max(metres_t, 0) / expert_t) where the expert moves >= floor m in
    step t; 1 for every path where it moves less (progress then ranks nobody and the facts decide). metres (..., 8); expert
    broadcastable to it. Result in [0, 1]."""
    moving = expert >= floor
    ratio = torch.clamp(torch.clamp(metres, min=0.0) / torch.where(moving, expert, torch.ones_like(expert)), max=1.0)
    return torch.where(moving, ratio, torch.ones_like(ratio))


# ------------------------------------------------------------------------------------- v3.3 pick-time score (nothing trained)
GATES = ("hit", "offroad", "wrong_way", "red", "stop", "left_route")      # reference GATES order (off_road .. left_route)
DEFAULT_M = (0.0, 0.0, 0.0, 0.0, 0.8, 0.0)                              # rulebooks: NAVSIM zeroes, B2D stop sign x0.8
DEFAULT_W = (5.0, 5.0, 2.0, 2.0)                                        # progress, TTC ok, lane ok, comfort (NAVSIM's weights)
TTC_OK_S = 1.0         # NAVSIM pdm_scorer.py:76 future_collision_horizon_window = 1.0 s: closeness >= 1.0 s at every step = TTC ok
LANE_OK_M = 0.5        # NAVSIM pdm_scorer.py:78 lane_keeping_deviation_limit = 0.5 m: |lane offset| <= 0.5 m at every step = lane ok


def path_metres(poses_xy):
    """arc length from the ego (origin) through the 8 waypoints: (..., 8, >=2) -> (...)."""
    p = poses_xy[..., :2].double() if poses_xy.dtype == torch.float64 else poses_xy[..., :2].float()
    p = torch.cat([torch.zeros_like(p[..., :1, :]), p], -2)
    return torch.linalg.norm(p[..., 1:, :] - p[..., :-1, :], dim=-1).sum(-1)


def gate_product(p_fail, m=DEFAULT_M):
    """prod_f (1 - (1 - m_f) P_f): p_fail (..., 6) chance of each failure within 4 s -> (...)."""
    m = torch.as_tensor(m, dtype=p_fail.dtype, device=p_fail.device)
    return torch.prod(1.0 - (1.0 - m) * p_fail, -1)


def progress_best_safe(metres, gate, d_min=5.0):
    """ruler A over the last axis (the paths of one scene): metres / max_j(metres_j gate_j), capped at 1; every path 1 when that
    max is below d_min. metres, gate (..., K) -> (..., K)."""
    norm = (metres * gate).amax(-1, keepdim=True)
    return torch.where(norm < d_min, torch.ones_like(metres), torch.clamp(metres / norm.clamp(min=1e-12), max=1.0))


def progress_fixed(metres, d_ref):
    """ruler B: metres / d_ref, capped at 1."""
    return torch.clamp(metres / d_ref, max=1.0)


def pick_scores(p_fail, metres, ttc_ok, lane_ok, comfort, m=DEFAULT_M, w=DEFAULT_W, ruler="best", d_min=5.0, d_ref=60.0):
    """score_k = gate_k (w_p prog_k + w_t ttc_ok_k + w_l lane_ok_k + w_c comfort_k) / sum(w). p_fail (..., K, 6); metres, ttc_ok,
    lane_ok, comfort (..., K) -> (..., K). Reference pick_scores."""
    g = gate_product(p_fail, m)
    prog = progress_best_safe(metres, g, d_min) if ruler == "best" else progress_fixed(metres, d_ref)
    w = torch.as_tensor(w, dtype=metres.dtype, device=metres.device)
    q = (w[0] * prog + w[1] * ttc_ok.to(metres.dtype) + w[2] * lane_ok.to(metres.dtype) + w[3] * comfort.to(metres.dtype)) / w.sum()
    return g * q


def pick(scores, p_hit_early=None, tau=None):
    """highest score over the last axis; optional veto: drop paths with p_hit_early > tau, all dropped -> lowest p_hit_early.
    scores (..., K) -> (...) long. Reference pick."""
    if tau is None or p_hit_early is None:
        return scores.argmax(-1)
    ok = p_hit_early <= tau
    vetoed = torch.where(ok, scores, torch.full_like(scores, -float("inf"))).argmax(-1)
    return torch.where(ok.any(-1), vetoed, p_hit_early.argmin(-1))


# -------------------------------------------------------------------------------------------------------------- loss B
def loss_b(scores, y_true, temp=0.1, valid=None):
    """Listwise: -sum_i p_true_i log softmax_i(S_i), p_true = softmax(y_true / T) over the valid candidates of each row.
    scores, y_true (..., N); valid bool (..., N) or None. Returns (mean over rows with >= 2 valid, p_true)."""
    if valid is None:
        valid = torch.ones_like(scores, dtype=torch.bool)
    neg = torch.finfo(scores.dtype).min / 4
    p_true = torch.softmax(torch.where(valid, y_true / temp, torch.full_like(y_true, neg)), -1) * valid
    log_q = torch.log_softmax(torch.where(valid, scores, torch.full_like(scores, neg)), -1)
    per = -(p_true * torch.where(valid, log_q, torch.zeros_like(log_q))).sum(-1)
    rows = (valid.sum(-1) >= 2).to(per.dtype)
    return (per * rows).sum() / rows.sum().clamp(min=1.0), p_true            # mean over rows with >= 2 valid; 0 if none (no host sync)


# -------------------------------------------------------------------------------------------------------------- loss C
def mean_regret_best_k(values, best_clean, k):
    """R(s, P): mean regret of the best k of a set under scene s's labels. values (..., P); best_clean (...)."""
    v = torch.topk(values, k, dim=-1).values
    return (best_clean[..., None] - v).mean(-1)


def loss_c(r11, r22, r12, r21, margin):
    """(retired v3 form, kept for M6) max(0, m + R(s1,P1) + R(s2,P2) - R(s1,P2) - R(s2,P1)); r12 = R(s1, P2)."""
    return torch.clamp(margin + r11 + r22 - r12 - r21, min=0.0)


def l1_xy(a, b):
    """v3.1 loss C distance: mean over waypoints and (x, y) of |a - b|. a, b (..., 8, >=2) -> (...)."""
    return (a[..., :2] - b[..., :2]).abs().mean((-1, -2))


def loss_c_teacher(slots, teachers, bad, alpha=0.5):
    """v3.1 loss C for one scene. slots (k, 8, 3): the round-4 proposals matched to the teachers; teachers (k, 8, 3) in the same
    order; bad (m, 8, 3), m >= 1: the partner's teachers that fail a gate in this scene. own_j = L1(slot_j, T_j);
    cross_j = min_b L1(slot_j, b); margin_j = alpha min_b L1(T_j, b); -> mean_j max(0, margin_j + own_j - cross_j)."""
    if bad.shape[0] == 0 or slots.shape[0] == 0:                   # no bad partner paths (or no matched slots): 0, as the reference
        return slots.sum() * 0.0
    own = l1_xy(slots, teachers)                                   # (k,)
    cross = l1_xy(slots[:, None], bad[None]).amin(1)              # (k,)
    margin = alpha * l1_xy(teachers[:, None], bad[None]).amin(1)  # (k,)
    return torch.clamp(margin + own - cross, min=0.0).mean()


# -------------------------------------------------------------------------------------------------------------- loss A
def double_difference(v11, v12, v21, v22):
    """Delta = v(s1,k1) - v(s1,k2) - v(s2,k1) + v(s2,k2)."""
    return v11 - v12 - v21 + v22


def loss_a(p, y, mask=None):
    """L_A = mean (Delta p - Delta y)^2. p, y (..., 2, 2, *rest) = [scene, anchor, ...]; mask (..., 2, 2, *rest) bool: a set
    counts only where all four entries are valid (labelled in both scenes / colour known in both). Returns (mean, n)."""
    if mask is None:
        dp = double_difference(p[..., 0, 0], p[..., 0, 1], p[..., 1, 0], p[..., 1, 1])
        dy = double_difference(y[..., 0, 0], y[..., 0, 1], y[..., 1, 0], y[..., 1, 1])
        return ((dp - dy) ** 2).mean(), dp.numel()
    dp = double_difference(p[..., 0, 0, :], p[..., 0, 1, :], p[..., 1, 0, :], p[..., 1, 1, :])
    dy = double_difference(y[..., 0, 0, :], y[..., 0, 1, :], y[..., 1, 0, :], y[..., 1, 1, :])
    m = mask[..., 0, 0, :] & mask[..., 0, 1, :] & mask[..., 1, 0, :] & mask[..., 1, 1, :]
    n = int(m.sum())
    if n == 0:
        return p.sum() * 0, 0
    return (((dp - dy) ** 2) * m).sum() / n, n


def loss_a_steps(p, y):
    """the reference's per_step form: p, y (..., 2, 2, 8) -> mean over sets and steps."""
    dp = double_difference(p[..., 0, 0, :], p[..., 0, 1, :], p[..., 1, 0, :], p[..., 1, 1, :])
    dy = double_difference(y[..., 0, 0, :], y[..., 0, 1, :], y[..., 1, 0, :], y[..., 1, 1, :])
    return ((dp - dy) ** 2).mean()


# ------------------------------------------------------------------------------------------------- calibration offset
def logit(p):
    return torch.log(p / (1.0 - p)) if torch.is_tensor(p) else math.log(p / (1.0 - p))


def calibration_offset(pi_draw, pi_test):
    """log-odds(pi_draw) - log-odds(pi_test): added to POOL paths' logits in training only."""
    return logit(pi_draw) - logit(pi_test)


# ------------------------------------------------------------------------------------------------------------ teachers
def match_teachers(cost):
    """One-to-one match of teachers (rows) to proposals (cols), min total cost (Hungarian). cost (n_t, P) numpy/torch ->
    dict teacher -> proposal."""
    from scipy.optimize import linear_sum_assignment
    c = cost.detach().cpu().numpy() if torch.is_tensor(cost) else np.asarray(cost)
    r, k = linear_sum_assignment(c)
    return dict(zip(r.tolist(), k.tolist()))


# ------------------------------------------------------------------------------------------------- reach-look geometry
def reach_radius(t_sec, r0, v_max):
    return r0 + v_max * t_sec


def reach_points(p_xy, t_sec, r0, v_max, rho0, theta0, d_rho, d_theta):
    """Points inside the disc: rho = clip(rho0 + tanh(d_rho), 0, 1), theta = theta0 + pi tanh(d_theta).
    p_xy (..., 2); t_sec scalar or (...,); rho0, theta0 (S,) or broadcastable; d_rho, d_theta (..., S) -> (..., S, 2)."""
    r = reach_radius(torch.as_tensor(t_sec, dtype=p_xy.dtype, device=p_xy.device), r0, v_max)
    rho = torch.clamp(rho0 + torch.tanh(d_rho), 0.0, 1.0)
    th = theta0 + math.pi * torch.tanh(d_theta)
    rr = (r[..., None] if r.dim() > 0 else r) * rho
    return p_xy[..., None, :] + torch.stack([rr * torch.cos(th), rr * torch.sin(th)], -1)


def pinhole_valid(points_cam, K, width, height, min_depth=0.1):
    """points_cam (N, 3) camera frame (z forward); valid if depth > min_depth and the pixel lands inside [0, W) x [0, H)."""
    z = points_cam[:, 2]
    uv = points_cam @ K.T
    zs = torch.clamp(z, min=1e-9)
    u, v = uv[:, 0] / zs, uv[:, 1] / zs
    return (z > min_depth) & (u >= 0) & (u < width) & (v >= 0) & (v < height)

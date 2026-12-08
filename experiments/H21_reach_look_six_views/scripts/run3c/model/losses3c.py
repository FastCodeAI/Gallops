"""Run 3C losses (spec v3.3, Part 2). Each returns a scalar (and parts); train.py weights them (Run 3B's weights where they exist,
1 for new ones) and logs every term and its share.

imitation  Run 3B's (r3b/losses.py planner: per round min over the 32 of the mean-over-steps L1 (x, y, heading) to the expert,
           rounds folded 0.1 x previous + this round) with the teachers matched ONE TO ONE to proposals (Hungarian on the same L1),
           + 0.5 x the mean matched L1 over the sample's teachers (v3.1: expert term only where the expert is clean, teachers 1.0
           where it fails).
facts      v3.3: the 6 gates (hit, off road, wrong way, red light, stop sign, left the route) as hazards: discrete-time hazard
           likelihood on 'by step t' labels (running max of the stored per-step labels): BCE(h_t, 0) before the first yes,
           BCE(h_t*, 1) at the first yes, later steps not counted; numbers (closeness, cut-in braking, |lane offset|): Run 3B's
           smooth L1 on the capped values. Masks: padding, red light of unknown colour (per step). Pool rows only (never the
           expert row, never at test): + the per-fact calibration offset on the hazard logit. Red-light and stop-sign terms
           weighted per sample by w_rule (rule-pair importance weight).
loss A     double difference over pairs of shared anchors of each matched pair, round-4 pool tokens: per (pair, fact, step), with
           e_k = (p(s1,k) - p(s2,k)) - (y(s1,k) - y(s2,k)) over the anchors valid in both scenes, mean over anchor pairs of
           (e_k1 - e_k2)^2 = (n sum e^2 - (sum e)^2) / C(n, 2). Facts: hit, closeness, cut-in braking, off road, wrong way, lane
           offset, left the route, red light (colour known in both), stop sign; P(by t) for the hazards (labels by step t),
           values scaled to [0, 1] by their caps (4 s, 8 m/s^2, 2 m).
loss C     v3.1 teacher swap (loss_c_teacher). Loss B: removed in v3.3 (the score is not trained)."""
import numpy as np
import torch
import torch.nn.functional as F

import maths as MA

HAZ = ("hit", "offroad", "wrong_way", "red", "stop", "left_route")      # v3.3: the 6 gates, hazard form, labels "by step t"
STATE = ()                                                               # v3.3: off road and wrong way moved to HAZ
NUM = ("ttc", "cutin_brake", "lane_off")                                 # v3.3: no metres head
RAW_OF = {k: k for k in HAZ}
LOSS_A_FACTS = ("hit", "ttc", "cutin_brake", "offroad", "wrong_way", "lane_off", "left_route", "red", "stop")
CAPS = dict(ttc=4.0, cutin_brake=8.0, lane_off=2.0)


def by_t(x):
    """per-step 0/1 labels (..., 8) -> "has it happened by step t" (running max along the steps), float."""
    return torch.cummax((x > 0.5).float(), -1).values


# ------------------------------------------------------------------------------------------------------------- imitation
def to_dev(arr, dev, dtype=None):
    """numpy / list -> device tensor through pinned memory, non_blocking (a pageable copy would stall the GPU queue)."""
    t = torch.as_tensor(np.asarray(arr), dtype=dtype)
    if dev is not None and torch.device(dev).type == "cuda":
        return t.pin_memory().to(dev, non_blocking=True)
    return t.to(dev) if dev is not None else t


def imitation(poses_list, expert, teachers, n_teach, expert_clean=None, prev_weight=0.1):
    """poses_list: [(B, 32, 8, 3)] per round; expert (B, 8, 3); teachers (B, 4, 8, 3); n_teach (B,) (CPU); expert_clean (B,) bool
    (v3.1: None = all clean) -> (loss, parts, matches). Per sample: expert clean -> min-L1 to the expert + 0.5 x the matched
    teachers; expert fails a gate -> no expert term, 1.0 x the matched teachers; no teachers and expert fails -> nothing.
    With every expert clean this is the v3 / Run 3B formula (normalised by B as before). Sync-free (25 Nov): the cost matrices of
    every round go to the host in ONE copy for the Hungarian matching; the matched indices come back in one pinned copy."""
    B = expert.shape[0]
    dev = expert.device
    clean_cpu = torch.ones(B, dtype=torch.bool) if expert_clean is None else torch.as_tensor(expert_clean).bool().cpu()
    clean = clean_cpu.to(dev, non_blocking=True)
    w_teach = torch.where(clean, torch.full((B,), 0.5, device=dev), torch.ones(B, device=dev))
    nt = [int(x) for x in torch.as_tensor(n_teach).cpu().tolist()]
    T = teachers.to(dev).float()
    props_l = [p.float() for p in poses_list]
    costs = torch.stack([torch.linalg.norm(p[:, None] - T[:, :, None], dim=-1, ord=1).mean(-1) for p in props_l])   # (R, B, 4, 32)
    have = [b for b in range(B) if nt[b] > 0]
    c_np = costs.detach().cpu().numpy() if have else None                 # the one device -> host copy
    rows_all = []
    matches = []
    for r in range(len(props_l)):
        mr = [{} for _ in range(B)]
        for b in have:
            m = MA.match_teachers(c_np[r, b, :nt[b]])
            mr[b] = m
            for t_, p_ in m.items():
                rows_all.append((r, b, t_, p_, 1.0 / nt[b]))
        matches.append(mr)
    if rows_all:
        ra = np.asarray(rows_all, np.float64)
        idx = to_dev(ra[:, :4].astype(np.int64), dev)
        wk = to_dev(ra[:, 4].astype(np.float32), dev)
        vals = costs[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] * wk * w_teach[idx[:, 1]]
        pseudo_r = torch.zeros(len(props_l), device=dev).index_add(0, idx[:, 0], vals)
    else:
        pseudo_r = torch.zeros(len(props_l), device=dev)
    traj, parts = 0.0, {}
    for r, props in enumerate(props_l):
        ex = torch.linalg.norm(props - expert[:, None].float(), dim=-1, ord=1).mean(-1).amin(1)          # (B,)
        min_loss = (ex * clean.float()).sum() / B + pseudo_r[r] / B
        traj = prev_weight * traj + min_loss
        parts[f"round{r + 1}"] = min_loss.detach()
    parts["expert_clean_share"] = float(clean_cpu.float().mean())
    parts["no_imitation_samples"] = int(((~clean_cpu) & (torch.as_tensor(nt) == 0)).sum())
    return traj, parts, matches


# ------------------------------------------------------------------------------------------------------------------ facts
def hazard_bce(logit, y, mask):
    """logit (..., 8) hazard logits; y (..., 8) 0/1 'by step t' labels (stays yes); mask (..., 8) -> (sum, count)."""
    y = (y > 0.5).float()
    first = (torch.cumsum(y, -1) == 1) & (y > 0.5)                       # the first yes
    before = torch.cumsum(y, -1) == 0                                      # steps before any yes
    use = (before | first) & mask
    bce = F.binary_cross_entropy_with_logits(logit, first.float(), reduction="none")
    return (bce * use).sum(), use.sum()


def facts(raw, fv, tgt, valid, w_rule=None, offset=None, prefix="fact"):
    """raw / fv: head outputs and values (B, P, 8); tgt: dict (B, P, 8) labels incl. red_known; valid (B, P) bool;
    w_rule (B,) importance weights for red / stop (None = 1); offset: dict fact -> (B, P) logit offsets (pool rows) or None.
    -> dict of losses (each a mean over its valid cells)."""
    out = {}
    v = valid[..., None].expand(-1, -1, 8)
    for k in HAZ + STATE:
        lg = raw[RAW_OF[k]].float()
        if offset is not None and k in offset:
            lg = lg + offset[k][..., None]
        m = v & (tgt["red_known"].bool() if k == "red" else torch.ones_like(v))
        if k in HAZ:
            y = by_t(tgt[k])                                       # v3.3: "has it happened by step t" (off road, wrong way latched here)
            first = (torch.cumsum(y, -1) == 1) & (y > 0.5)
            before = torch.cumsum(y, -1) == 0
            use = ((before | first) & m).float()
            bce = F.binary_cross_entropy_with_logits(lg, first.float(), reduction="none")
        else:
            use = m.float()
            bce = F.binary_cross_entropy_with_logits(lg, tgt[k].float(), reduction="none")
        if w_rule is not None and k in ("red", "stop"):
            use = use * w_rule[:, None, None].float()
        out[f"{prefix}_{k}"] = (bce * use).sum() / use.sum().clamp(min=1.0)
    vf = v.float()
    for k in NUM:
        y = tgt[k].float().abs() if k == "lane_off" else tgt[k].float()      # v3.3: the head is softplus (>= 0); labels are signed
        sl = F.smooth_l1_loss(fv[k].float(), y, reduction="none")
        out[f"{prefix}_{k}"] = (sl * vf).sum() / vf.sum().clamp(min=1.0)
    return out


# ----------------------------------------------------------------------------------------------------------------- loss A
def scaled(fv_or_tgt, k, is_label):
    x = fv_or_tgt[k].float()
    if k in CAPS:
        x = torch.clamp(x.abs() if k == "lane_off" else x, 0.0, CAPS[k]) / CAPS[k]
    elif is_label:
        x = by_t(x) if k in HAZ else (x > 0.5).float()                       # v3.3: hazard labels on P(by t)
    return x


def loss_a(pool_fv, pool_tgt, pool_valid, shared_slots, n_shared, pairs):
    """pool_fv / pool_tgt: dicts of (B, 129, 8); pool_valid (B, 129); shared_slots (B, 64) pool rows (-1 pad), same anchor
    order in both samples of a pair; n_shared (B,) (CPU); pairs: list of (i, j). -> (mean loss, info). Sync-free (25 Nov): every
    pair at once, same sums as the per-pair loop (pairs with fewer than 2 shared anchors add nothing)."""
    dev = pool_valid.device
    if not pairs:
        return pool_valid.float().sum() * 0, dict(loss_a_pairs=0)
    I = [i for i, _ in pairs]
    J = [j for _, j in pairs]
    ns = torch.as_tensor(n_shared).cpu()
    nmin = np.minimum(ns[I].numpy(), ns[J].numpy())
    Id, Jd, nd = to_dev(np.asarray(I, np.int64), dev), to_dev(np.asarray(J, np.int64), dev), to_dev(nmin.astype(np.int64), dev)
    S = shared_slots.shape[1]
    pos = torch.arange(S, device=dev)[None] < nd[:, None]                                    # (P, S)
    si = shared_slots[Id].long().clamp(min=0)
    sj = shared_slots[Jd].long().clamp(min=0)
    okr = pool_valid[Id[:, None], si] & pool_valid[Jd[:, None], sj] & pos                  # (P, S)
    tot = torch.zeros((), device=dev)
    n_terms = torch.zeros((), device=dev)
    info = dict(loss_a_pairs=int((nmin >= 2).sum()))
    for k in LOSS_A_FACTS:
        P_ = scaled(pool_fv, k, False)
        Y_ = scaled(pool_tgt, k, True)
        p1, p2 = P_[Id[:, None], si], P_[Jd[:, None], sj]                                    # (P, S, 8)
        y1, y2 = Y_[Id[:, None], si], Y_[Jd[:, None], sj]
        m = okr[..., None].expand(-1, -1, 8)
        if k == "red":
            m = m & pool_tgt["red_known"][Id[:, None], si].bool() & pool_tgt["red_known"][Jd[:, None], sj].bool()
        mf = m.float()
        e = ((p1 - p2) - (y1 - y2)) * mf
        cnt = mf.sum(1)                                                                      # (P, 8)
        s1, s2 = e.sum(1), (e ** 2).sum(1)
        pairs_n = cnt * (cnt - 1) / 2
        ok = pairs_n > 0
        val = torch.where(ok, (cnt * s2 - s1 ** 2) / pairs_n.clamp(min=1.0), torch.zeros_like(pairs_n))
        tot = tot + val.sum()
        n_terms = n_terms + ok.sum()
        info[f"loss_a_{k}"] = (val.detach().sum(), ok.sum())                                 # read once, at the end of the step
    info["loss_a_terms"] = n_terms
    return tot / n_terms.clamp(min=1), info


# ----------------------------------------------------------------------------------------------------------------- loss B
# v3.3: loss_b removed (the score is not trained).

def loss_c_teacher(poses4, teachers, match4, bad, n_bad, pairs, alpha=0.5):
    """v3.1 teacher swap. poses4 (B, 32, 8, 3) round-4 poses (gradient); teachers (B, 4, 8, 3); match4: per sample the imitation
    loss's round-4 one-to-one match {teacher j: slot} (detached); bad (B, 4, 8, 3), n_bad (B,) (CPU): the partner's teachers that fail
    a gate in this scene (stored labels). Per scene s, per matched slot j: own_j = L1(slot_j, T_j), cross_j = min_b L1(slot_j, b),
    margin_j = alpha * min_b L1(T_j, b); l_s = mean_j max(0, margin_j + own_j - cross_j); no bad paths -> 0. L_C = mean over pairs
    of (l_s1 + l_s2). L1 = maths.l1_xy. With alpha <= 1 the teachers themselves pay 0. Sync-free (25 Nov): every scene at once
    (same values as maths.loss_c_teacher per scene, which M12 checks against the reference)."""
    assert 0.0 <= alpha <= 1.0, "alpha must stay <= 1 (spec, R12)"
    B = poses4.shape[0]
    dev = poses4.device
    nb = torch.as_tensor(n_bad).cpu().numpy().astype(np.int64)
    slot = np.zeros((B, 4), np.int64)
    tm = np.zeros((B, 4), bool)
    for b in range(B):
        if nb[b] == 0:
            continue
        for j, s_ in match4[b].items():
            slot[b, j], tm[b, j] = s_, True
    bm = np.arange(4)[None] < nb[:, None]
    slot_d, tm_d, bm_d = to_dev(slot, dev), to_dev(tm, dev), to_dev(bm, dev)
    S_ = poses4[torch.arange(B, device=dev)[:, None], slot_d].float()                          # (B, 4, 8, 3)
    T = teachers.to(poses4).float()
    BD = bad.to(poses4).float()
    BIG = 1.0e6
    own = MA.l1_xy(S_, T)                                                                        # (B, 4)
    cross = MA.l1_xy(S_[:, :, None], BD[:, None]).masked_fill(~bm_d[:, None, :], BIG).amin(-1)   # (B, 4)
    marg = alpha * MA.l1_xy(T[:, :, None], BD[:, None]).masked_fill(~bm_d[:, None, :], BIG).amin(-1)
    h = torch.clamp(marg + own - cross, min=0.0) * tm_d.float()
    cnt = tm_d.float().sum(1)
    per = h.sum(1) / cnt.clamp(min=1.0)                                                          # (B,)
    if pairs:
        Pi = to_dev(np.asarray([i for i, _ in pairs], np.int64), dev)
        Pj = to_dev(np.asarray([j for _, j in pairs], np.int64), dev)
        lc = (per[Pi] + per[Pj]).mean()
    else:
        lc = poses4.sum() * 0
    active = tm.any(1)
    return lc, dict(loss_c_active=float(active.mean()), loss_c_positive=((per.detach() > 0) & to_dev(active, dev)).float().mean(),
                    loss_c_bad_mean=float(nb.mean()))

"""Run 3C model (spec v3, Part 1). One planner that proposes and judges its own 32 x 8 waypoints, with a footprint look and a
reach look on 6 views x 2 time slices, facts per waypoint in every round (two streams, causal along the path), a pose-update
branch that reads the detached facts, and (v3.3) a pick-time score computed from the facts (maths.pick_scores), nothing in it trained. Agent decoder: auxiliary loss only.

Shapes (B samples): tokens (B, 6, 1024, 1024) from the encoder (6 views, 2 tubelets x 16 x 32) -> neck feat (B, 6, 2, 16, 32, D).
Planner: 256 learned queries (32 paths x 8 steps) + the ego projection. Round r = 1..4: decode poses P_r (B, 32, 8, 3) from the
tokens (Run 3B's MLP), pose code from the detached poses, looks per waypoint, facts F_r, pose update -> tokens of round r + 1.
The pick uses P_4, F_4; round 4's update feeds the auxiliary heads only. Pool / expert tokens (training): fixed poses, looks and
facts once, in round 4, through the same weights, never seen by the planner's attention.
View slots 0 B0, 1 F0, 2 L0, 3 R0, 4 L1, 5 R1 (enc6v)."""
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

for _p in ("{runs}/run3b/v2/model", "{runs}/enc6v_check", "{runs}/views360",
           "{data.drivejepa_tree}/navsim_v2", "{runs}/run3a-adapted"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import maths as MA  # noqa: E402

# nn.MultiheadAttention / TransformerEncoderLayer take a fused 'fast path' in eval mode only; it computes the same thing with
# different numerics (~1e-8), so train and eval outputs would not be bitwise equal (V11). Off for the whole process.
torch.backends.mha.set_fastpath_enabled(False)

D = 256
NV, NS, GH, GW = 6, 2, 16, 32
NP, NT = 32, 8                    # paths, steps
STEP_S = 0.5
HAZ = ("hit", "offroad", "wrong_way", "red", "stop", "left_route")   # v3.3: the 6 gates, all hazards (P(by t)), reference GATES order
STATE = ()                                                          # v3.3: off road and wrong way moved to HAZ
NUM = ("ttc", "cutin_brake", "lane_off")                            # v3.3: no metres head
GATE1 = ("hit", "ttc", "cutin_brake", "offroad")     # no pose input
OTHER = ("wrong_way", "lane_off", "left_route", "red", "stop")
CAPS = dict(ttc=4.0, cutin_brake=8.0, lane_off=2.0)  # loss A scaling to [0, 1] (Part 0b item 1)
PAD_ROWS = 1                                         # zero rows around each (view, slice) block of the atlas
BLOCK_H = GH + 2 * PAD_ROWS


class Cfg:
    def __init__(self, **kw):
        self.r0, self.v_max, self.s4 = 3.0, 18.0, 64          # reach disc (Navvrat's picks)
        self.heights = (0.5, 1.5, 3.0, 5.5, 8.0, 11.0, 14.0)  # reach pillar heights, m (KNOB; v3.1, was up to 5.5)
        self.heads = 8                                         # look heads (KNOB)
        self.facts_layers = 1                                  # causal layers per facts stream (KNOB)
        self.ffn = 1024
        self.look_chunk = 0                                    # 0 = one call per step; >0 = tokens per call (memory)
        self.checkpoint_looks = True
        for k, v in kw.items():
            assert hasattr(self, k), k
            setattr(self, k, v)

    def s_of_step(self):
        r4 = self.r0 + self.v_max * 4.0
        return [max(8, int(round(self.s4 * (self.r0 + self.v_max * STEP_S * (t + 1)) / r4))) for t in range(NT)]


# ---------------------------------------------------------------------------------------------------------------- rings
def ring_layout(S):
    """Part 0b item 2's fixed rings on the unit disc: K = round(sqrt(S / pi)) rings at radius fractions (k - 0.5) / K, points per
    ring in proportion to 2k - 1, evenly spaced, every other ring turned by half a step -> rho0 (S,), theta0 (S,)."""
    K = max(1, int(round(math.sqrt(S / math.pi))))
    w = np.array([2 * k - 1 for k in range(1, K + 1)], float)
    exact = S * w / w.sum()
    n = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - n))[: S - n.sum()]:
        n[i] += 1
    rho, th = [], []
    for k in range(K):
        m = max(1, n[k])
        off = (math.pi / m) * (k % 2)
        rho += [(k + 0.5) / K] * m
        th += list(off + 2 * math.pi * np.arange(m) / m)
    return np.asarray(rho[:S], np.float32), np.asarray(th[:S], np.float32)


# ------------------------------------------------------------------------------------------------------------- geometry
def project(P, cp):
    """enc6v.project_t: P (B, M, 3) ego points, cp (B, 6, 29) -> grid (B, 6, M, 2) in [-1, 1] over each view's processed
    image (align_corners=False convention), ok (B, 6, M) (depth > 0.1, not past the fold, inside the crop, view present)."""
    import enc6v as E6
    return E6.project_t(P.float(), cp.float())


def footprint_points(poses, half_length=2.588 + 0.25, half_width=1.1485 + 0.1, rear_to_centre=1.461, z=(-2.0, 6.0), n_z=4):
    """Run 3B's footprint points (model2.footprint_points with run 3A's config): the box corners at the pose x 4 heights.
    poses (..., 3) -> (..., 16, 3)."""
    x, y, h = poses[..., 0], poses[..., 1], poses[..., 2]
    c, s = torch.cos(h)[..., None], torch.sin(h)[..., None]
    cx, cy = x[..., None] + rear_to_centre * c, y[..., None] + rear_to_centre * s
    kx = poses.new_tensor([half_length, half_length, -half_length, -half_length])
    ky = poses.new_tensor([half_width, -half_width, -half_width, half_width])
    corners = torch.stack([c * kx - s * ky + cx, s * kx + c * ky + cy], -1)            # (..., 4, 2)
    zs = torch.linspace(z[0], z[1], n_z, device=poses.device, dtype=poses.dtype)
    P = corners[..., None, :, :].expand(*corners.shape[:-2], n_z, 4, 2)
    Z = zs[:, None, None].expand(n_z, 4, 1).expand(*corners.shape[:-2], n_z, 4, 1)
    return torch.cat([P, Z], -1).reshape(*corners.shape[:-2], n_z * 4, 3)


def select_views(ok):
    """ok (B, 6, M) per (view, point) -> the (up to) 2 views read for each point: top (B, 2, M) view ids, okv (B, 2, M)."""
    score = ok.float() + torch.arange(NV, device=ok.device, dtype=torch.float32)[None, :, None] * 1e-3
    top = torch.topk(score, 2, dim=1).indices
    return top, torch.gather(ok, 1, top)


class PointLook(nn.Module):
    """Deformable-style look: per token, H heads x P 3-D points (given), each projected into every view; per point the (up to)
    2 views that see it x the 2 time slices are read bilinearly from the value atlas (the head's own channel slice). Weights
    from the token: point + view + slice logits, softmax over the valid (point, view, slice) triples; none valid -> 0.
    Output projection zero-initialised when zero_out (reach look)."""

    def __init__(self, heads, n_points, zero_out=False):
        super().__init__()
        self.h, self.p = heads, n_points
        self.dh = D // heads
        self.w_point = nn.Linear(D, heads * n_points)
        self.w_view = nn.Linear(D, heads * NV)
        self.w_slice = nn.Linear(D, heads * NS)
        self.out = nn.Linear(D, D)
        for m in (self.w_point, self.w_view, self.w_slice):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        if zero_out:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, q, pts, atlas, cp, slice_ok, n_points=None):
        """q (B, N, D); pts (B, N, H, P, 3); atlas (B, D, NV * NS * BLOCK_H, GW); cp (B, 6, 29); slice_ok (B, 6, 2) bool.
        n_points: use the first n of the P point logits (reach look: S(t) varies by step). -> (B, N, D)."""
        B, N, H, P, _ = pts.shape
        npl = P if n_points is None else n_points
        grid, ok = project(pts.reshape(B, N * H * P, 3), cp)                                  # (B, 6, M, 2), (B, 6, M)
        ok = ok & slice_ok.any(-1)[:, :, None]
        top, okv = select_views(ok)                                                          # up to 2 views per point (B, 2, M)
        g = torch.gather(grid, 1, top[..., None].expand(-1, -1, -1, 2))                      # (B, 2, M, 2)
        # atlas coordinates for (view, slice): block = view * NS + slice; rows of the block: PAD_ROWS .. PAD_ROWS + GH
        AH = NV * NS * BLOCK_H
        vpix = (g[..., 1] + 1) * GH / 2 - 0.5                                                # pixel row in the 16-row map
        ys, oks = [], []
        for s in range(NS):
            blk = top * NS + s
            y_at = blk.float() * BLOCK_H + PAD_ROWS + vpix
            ys.append((y_at + 0.5) * 2 / AH - 1)
            sok = torch.gather(slice_ok[:, :, s], 1, top.reshape(B, -1)).reshape(B, 2, -1)
            oks.append(okv & sok)
        gy = torch.stack(ys, -1)                                                             # (B, 2v, M, 2s)
        gx = g[..., 0:1].expand(-1, -1, -1, NS)
        valid = torch.stack(oks, -1)                                                         # (B, 2v, M, 2s)
        # per head: its channel slice of the atlas, its points
        gxy = torch.stack([gx, gy], -1)                                                      # (B, 2v, M, 2s, 2)
        gxy = gxy.reshape(B, 2, N, H, P, NS, 2).permute(0, 3, 2, 4, 1, 5, 6)                  # (B, H, N, P, 2v, 2s, 2)
        vals = F.grid_sample(atlas.reshape(B * H, self.dh, AH, GW), gxy.reshape(B * H, N * P * 2 * NS, 1, 2).to(atlas.dtype),
                             mode="bilinear", padding_mode="zeros", align_corners=False)     # (B*H, dh, N*P*4, 1)
        vals = vals.reshape(B, H, self.dh, N, P, 2, NS)
        valid = valid.reshape(B, 2, N, H, P, NS).permute(0, 3, 1, 2, 4, 5)                   # (B, H, 2v, N, P, 2s)
        valid = valid.permute(0, 1, 3, 4, 2, 5)                                               # (B, H, N, P, 2v, 2s)
        if npl < P:
            valid = valid & (torch.arange(P, device=valid.device) < npl)[None, None, None, :, None, None]
        lp = self.w_point(q).reshape(B, N, H, self.p)[..., :P].permute(0, 2, 1, 3)           # (B, H, N, P)
        lv = self.w_view(q).reshape(B, N, H, NV).permute(0, 2, 1, 3)                         # (B, H, N, 6)
        ls = self.w_slice(q).reshape(B, N, H, NS).permute(0, 2, 1, 3)                        # (B, H, N, 2)
        topv = top.reshape(B, 2, N, H, P).permute(0, 3, 2, 4, 1)                             # (B, H, N, P, 2v)
        lvv = torch.gather(lv[:, :, :, None, :].expand(-1, -1, -1, P, -1), -1, topv)        # (B, H, N, P, 2v)
        logit = lp[..., None, None] + lvv[..., None] + ls[:, :, :, None, None, :]           # (B, H, N, P, 2v, 2s)
        logit = logit.float().masked_fill(~valid, float("-inf"))
        flat = logit.reshape(B, H, N, -1)
        anyv = valid.reshape(B, H, N, -1).any(-1)
        w = torch.softmax(torch.where(anyv[..., None], flat, torch.zeros_like(flat)), -1) * anyv[..., None]
        w = torch.nan_to_num(w).reshape(B, H, N, P, 2, NS)
        v = vals.permute(0, 1, 3, 4, 5, 6, 2)                                                # (B, H, N, P, 2v, 2s, dh)
        o = (w[..., None].to(v.dtype) * v).sum((3, 4, 5))                                    # (B, H, N, dh)
        return self.out(o.permute(0, 2, 1, 3).reshape(B, N, D))


class ReachLook(nn.Module):
    """Per waypoint of step t: M heads x S(t) points on fixed rings over the disc r(t) = r0 + v_max t around the waypoint
    (heading-relative angles), learned bounded offsets (rho = clip(rho0 + tanh(.), 0, 1), theta = theta0 + pi tanh(.)), each
    point a pillar at the cfg heights; read through PointLook. One PointLook per step (S(t) differs)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.S = cfg.s_of_step()
        self.nz = len(cfg.heights)
        self.register_buffer("z", torch.tensor(cfg.heights, dtype=torch.float32), persistent=False)
        for t, S in enumerate(self.S):
            rho, th = ring_layout(S)
            self.register_buffer(f"rho0_{t}", torch.from_numpy(rho), persistent=False)
            self.register_buffer(f"th0_{t}", torch.from_numpy(th), persistent=False)
        Smax = max(self.S)
        self.off = nn.Linear(D, cfg.heads * Smax * 2)
        nn.init.zeros_(self.off.weight)
        nn.init.zeros_(self.off.bias)
        self.looks = nn.ModuleList([PointLook(cfg.heads, S * self.nz, zero_out=True) for S in self.S])

    def points(self, q, poses, t):
        """q (B, N, D) tokens of step t, poses (B, N, 3) -> (B, N, H, S * nz, 3)."""
        B, N, _ = q.shape
        H, S, Smax = self.cfg.heads, self.S[t], max(self.S)
        o = self.off(q).reshape(B, N, H, Smax, 2)[..., :S, :]
        rho0, th0 = getattr(self, f"rho0_{t}"), getattr(self, f"th0_{t}")
        xy = MA.reach_points(poses[..., None, :2].expand(B, N, H, 2), STEP_S * (t + 1), self.cfg.r0, self.cfg.v_max,
                             rho0, th0 + poses[..., 2][..., None, None], o[..., 0], o[..., 1])     # (B, N, H, S, 2)
        P = torch.cat([xy[..., None, :].expand(-1, -1, -1, -1, self.nz, -1),
                       self.z.to(xy.dtype)[None, None, None, None, :, None].expand(B, N, H, S, self.nz, 1)], -1)
        return P.reshape(B, N, H, S * self.nz, 3)

    def forward(self, q, poses, atlas, cp, slice_ok):
        """q (B, P_, 8, D), poses (B, P_, 8, 3) -> (B, P_, 8, D): each step with its own disc and points."""
        B, Pn = q.shape[:2]
        outs = []
        for t in range(NT):
            qt, pt = q[:, :, t], poses[:, :, t]

            def one(qt_, pt_, atlas_, t_=t):
                return self.looks[t_](qt_, self.points(qt_, pt_, t_), atlas_, cp, slice_ok)
            if self.cfg.checkpoint_looks and torch.is_grad_enabled():
                outs.append(checkpoint(one, qt, pt, atlas, use_reentrant=False))
            else:
                outs.append(one(qt, pt, atlas))
        return torch.stack(outs, 2)


class FootprintLook(nn.Module):
    """Run 3B's footprint look (box corners x 4 heights at the waypoint) on all 6 views and both slices via PointLook."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.look = PointLook(cfg.heads, 16)

    def forward(self, q, poses, atlas, cp, slice_ok):
        B, Pn = q.shape[:2]
        pts = footprint_points(poses.float())                                                # (B, Pn, 8, 16, 3)
        pts = pts[:, :, :, None].expand(B, Pn, NT, self.cfg.heads, 16, 3).reshape(B, Pn * NT, self.cfg.heads, 16, 3)

        def one(q_, pts_, atlas_):
            return self.look(q_, pts_, atlas_, cp, slice_ok)
        qf = q.reshape(B, Pn * NT, D)
        if self.cfg.checkpoint_looks and torch.is_grad_enabled():
            o = checkpoint(one, qf, pts, atlas, use_reentrant=False)
        else:
            o = one(qf, pts, atlas)
        return o.reshape(B, Pn, NT, D)


# ---------------------------------------------------------------------------------------------------------------- blocks
def causal_mask(n, device):
    return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), 1)                # True = blocked


class CausalStream(nn.Module):
    def __init__(self, layers, ffn):
        super().__init__()
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(D, 8, ffn, 0.0, batch_first=True, norm_first=True)
                                     for _ in range(layers)])

    def forward(self, x):
        """x (B, P_, 8, D) -> same; attention along the 8 steps of each path, step t sees steps <= t."""
        B, Pn = x.shape[:2]
        y = x.reshape(B * Pn, NT, D)
        m = causal_mask(NT, x.device)
        for layer in self.layers:
            y = layer(y, src_mask=m)
        return y.reshape(B, Pn, NT, D)


class FactsBranch(nn.Module):
    """Two streams, causal along the path, nothing across paths. Gate-1 stream (hit, closeness, cut-in braking, off road): look
    outputs + step embedding only, NO pose code. Other stream (wrong way, lane offset, left the route, red light, stop sign):
    the full token. v3.3: no metres head; off road and wrong way are hazards."""

    def __init__(self, cfg):
        super().__init__()
        self.g_in = nn.Linear(2 * D, D)
        self.g_step = nn.Embedding(NT, D)
        self.g = CausalStream(cfg.facts_layers, cfg.ffn)
        self.o = CausalStream(cfg.facts_layers, cfg.ffn)
        self.g_head = nn.Linear(D, 4)   # hit hazard, ttc, cutin, offroad
        self.o_head = nn.Linear(D, 5)   # wrong_way hazard, lane_off, left hazard, red hazard, stop hazard (v3.3: metres head removed)

    def forward(self, full, u_fp, u_re):
        """full (B, P_, 8, D) full token; u_fp, u_re (B, P_, 8, D) look outputs -> dict of (B, P_, 8) raw outputs."""
        g = self.g(self.g_in(torch.cat([u_fp, u_re], -1)) + self.g_step.weight[None, None])
        o = self.o(full)
        gh, oh = self.g_head(g).float(), self.o_head(o).float()
        return dict(hit=gh[..., 0], ttc_raw=gh[..., 1], cutin_raw=gh[..., 2], offroad=gh[..., 3],
                    wrong_way=oh[..., 0], lane_raw=oh[..., 1], left_route=oh[..., 2], red=oh[..., 3], stop=oh[..., 4])


def facts_values(raw):
    """raw head outputs -> the facts in their forms (v3.3): the 6 gates as hazards h_t and P(by t); numbers (capped):
    closeness (s, cap 4), cut-in braking (m/s^2, cap 8), lane offset |m| (>= 0)."""
    out = {}
    for k in HAZ:
        h = torch.sigmoid(raw[k])
        out[k + "_h"] = h
        out[k] = MA.cumulative_from_hazard(h)
    out["ttc"] = 4.0 * torch.sigmoid(raw["ttc_raw"])
    out["cutin_brake"] = 8.0 * torch.sigmoid(raw["cutin_raw"])
    out["lane_off"] = F.softplus(raw["lane_raw"])
    return out


def facts_code(fv):
    """detached facts -> (B, P_, 8, 9) features for the pose update (v3.3: the metres feature removed)."""
    return torch.stack([fv[k] for k in HAZ] + [fv["ttc"] / 4.0, fv["cutin_brake"] / 8.0, torch.clamp(fv["lane_off"] / 2.0, max=1.0)],
                       -1).detach()


N_FCODE = len(HAZ) + 3                               # facts_code width: 6 gates + closeness, cut-in, lane offset


class PoseUpdate(nn.Module):
    """token + projected detached facts -> self-attention along the 8 (both ways) -> attention across the 32 paths at the same
    step -> feed-forward -> tokens of the next round. Planner paths only."""

    def __init__(self, cfg):
        super().__init__()
        self.fin = nn.Linear(N_FCODE, D)
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.along = nn.MultiheadAttention(D, 8, batch_first=True)
        self.across = nn.MultiheadAttention(D, 8, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(D, cfg.ffn), nn.ReLU(inplace=True), nn.Linear(cfg.ffn, D))

    def forward(self, x, fcode):
        B = x.shape[0]
        x = x + self.fin(fcode.to(x.dtype))
        a = self.ln1(x).reshape(B * NP, NT, D)
        x = x + self.along(a, a, a, need_weights=False)[0].reshape(B, NP, NT, D)
        c = self.ln2(x).permute(0, 2, 1, 3).reshape(B * NT, NP, D)
        x = x + self.across(c, c, c, need_weights=False)[0].reshape(B, NT, NP, D).permute(0, 2, 1, 3)
        return x + self.ffn(self.ln3(x))


# v3.3: MonotoneQ and Score removed (the score is computed at pick time, maths.pick_scores; nothing in it is trained).


# -------------------------------------------------------------------------------------------------------------- encoder
class Encoder6(nn.Module):
    """WA-JEPA ViT-L + LoRA (run3b/v2/model/model2.build_encoder: base frozen, LoRA r32 / alpha 32 on Q and V, B = 0), each
    camera alone: clips (B * 6, 3, 4, 256, 512) normalised -> tokens (B, 6, 1024, 1024) (2 tubelets x 16 x 32, order t, row, col)."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, clips, group=None):
        B = clips.shape[0] // NV
        G = (group or B) * NV
        from torch.nn.attention import SDPBackend, sdpa_kernel
        outs = []
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for s in range(0, B * NV, G):
                outs.append(self.vit(clips[s:s + G], training=False))
        return torch.cat(outs).view(B, NV, NS * GH * GW, 1024)


class Neck(nn.Module):
    """Linear 1024 -> D + layer norm, + true ray code per token (MLP of the unit ray, enc6v rays), + time-slice embedding, +
    a slice-status embedding (0 both frames real, 1 one frame duplicated from its neighbour). Masked (view, slice) maps are
    zeroed and flagged invalid for the looks."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1024, D)
        self.ln = nn.LayerNorm(D)
        self.ray = nn.Sequential(nn.Linear(3, D), nn.ReLU(inplace=True), nn.Linear(D, D))
        self.t_emb = nn.Embedding(NS, D)
        self.status_emb = nn.Embedding(2, D)
        self.value = nn.Linear(D, D)

    def forward(self, tokens, rays, slice_ok, slice_partial):
        """tokens (B, 6, 1024, 1024), rays (B, 6, 512, 3), slice_ok / slice_partial (B, 6, 2) -> feat (B, 6, 2, 512, D),
        atlas (B, D, 6 * 2 * BLOCK_H, GW) of the value projection."""
        B = tokens.shape[0]
        x = self.ln(self.proj(tokens.reshape(B, NV, NS, GH * GW, 1024)))
        x = x + self.ray(rays.float()).to(x.dtype)[:, :, None]
        x = x + self.t_emb.weight[None, None, :, None].to(x.dtype) + self.status_emb(slice_partial.long())[:, :, :, None].to(x.dtype)
        x = x * slice_ok[..., None, None].to(x.dtype)
        v = self.value(x) * slice_ok[..., None, None].to(x.dtype)                           # (B, 6, 2, 512, D)
        v = v.reshape(B, NV * NS, GH, GW, D).permute(0, 4, 1, 2, 3)                          # (B, D, 12, 16, 32)
        v = F.pad(v, (0, 0, PAD_ROWS, PAD_ROWS))                                             # (B, D, 12, 18, 32)
        return x, v.reshape(B, D, NV * NS * BLOCK_H, GW)


# ------------------------------------------------------------------------------------------------------------ the model
class Run3C(nn.Module):
    def __init__(self, vit, cfg=None):
        super().__init__()
        from navsim.agents.drive_jepa_run3a.bevformer.transformer_decoder import MLP
        from navsim.agents.drive_jepa_run3a.drive_jepa_config import DriveJEPAConfig
        from navsim.agents.drive_jepa_run3a.score_module.scorer import Scorer
        self.cfg = cfg or Cfg()
        self.encoder = Encoder6(vit) if vit is not None else None
        self.neck = Neck()
        self.query = nn.Embedding(NP * NT, D)                  # Run 3B's init_feature (M2:168)
        self.ego = nn.Linear(11, D)                            # Run 3B's hist_encoding (M2:167)
        self.decode = MLP(D, self.cfg.ffn, 3)                  # Run 3B's traj_decoder (absolute poses)
        self.pose_code = nn.Sequential(nn.Linear(4, D), nn.ReLU(inplace=True), nn.Linear(D, D))
        self.step = nn.Embedding(NT, D)
        self.foot = FootprintLook(self.cfg)
        self.reach = ReachLook(self.cfg)
        self.facts = FactsBranch(self.cfg)
        self.update = PoseUpdate(self.cfg)
        c = DriveJEPAConfig()
        c.use_wajepa_tokens = True
        c.agent_decoder_ckpt = ""
        self.scorer_aux = Scorer(c)                            # Run 3B's auxiliary heads (key agents, ego areas, map aux)
        self.agent_decoder = AgentDecoder6()

    # ---------------------------------------------------------------------------------------------------- pieces
    def posecode(self, poses):
        p = poses.detach().float()
        x = torch.stack([p[..., 0] / 64.0, p[..., 1] / 64.0, torch.cos(p[..., 2]), torch.sin(p[..., 2])], -1)
        return self.pose_code(x) + self.step.weight[None, None]

    def looks(self, q, poses, atlas, cp, slice_ok):
        return self.foot(q, poses, atlas, cp, slice_ok), self.reach(q, poses, atlas, cp, slice_ok)

    def tokens_to_maps(self, tokens, rays, slice_ok, slice_partial):
        return self.neck(tokens, rays, slice_ok, slice_partial)

    # ----------------------------------------------------------------------------------------------------- forward
    def round_step(self, z, poses, atlas, cp, slice_ok, r=0, hook=None, pc=None):
        """one round on given tokens z (B, 32, 8, D) and poses (B, 32, 8, 3): pose code (from the detached poses), looks at the
        detached poses, facts. -> full token, raw facts, fact values, look outputs. pc overrides the pose code (tests)."""
        pd = poses.detach().float()
        pc = self.posecode(pd) if pc is None else pc
        q = z + pc
        u_fp, u_re = self.looks(q, pd, atlas, cp, slice_ok)
        if hook is not None:
            u_fp, u_re = hook(r, u_fp, u_re)
        full = q + u_fp + u_re
        raw = self.facts(full, u_fp, u_re)
        return full, raw, facts_values(raw), u_fp, u_re

    def plan(self, atlas, cp, slice_ok, ego_status, rounds=4, hook=None):
        """-> dict: poses [P_1..P_4] (B, 32, 8, 3); facts_raw [F_1..F_4]; facts [values]; tokens_final (B, 256, D) (round 4's
        update, for the auxiliary heads); ego (B, D); tokens [z_1..z_4] (round inputs)."""
        B = ego_status.shape[0]
        ego = self.ego(ego_status[:, -1].float())
        z = (self.query.weight[None] + ego[:, None]).reshape(B, NP, NT, D)
        P_list, raw_list, val_list, z_list = [], [], [], []
        for r in range(rounds):
            poses = self.decode(z).float()                                                   # absolute (x, y, heading)
            full, raw, fv, _, _ = self.round_step(z, poses, atlas, cp, slice_ok, r, hook)
            P_list.append(poses)
            raw_list.append(raw)
            val_list.append(fv)
            z_list.append(z)
            z = self.update(full, facts_code(fv))
        return dict(poses=P_list, facts_raw=raw_list, facts=val_list, tokens_final=z.reshape(B, NP * NT, D), ego=ego, tokens=z_list)

    def read_fixed(self, paths, atlas, cp, slice_ok, ego):
        """pool / expert tokens with fixed poses (B, K, 8, 3): token = pose code + ego projection; same looks and facts branch."""
        q = self.posecode(paths) + ego[:, None, None]
        u_fp, u_re = self.looks(q, paths.float(), atlas, cp, slice_ok)
        raw = self.facts(q + u_fp + u_re, u_fp, u_re)
        return raw, facts_values(raw)

    def aux_heads(self, poses4, tokens_final):
        _, pred_agents_states, pred_area_logit, _, _, _, pred_map_aux = self.scorer_aux(poses4, tokens_final)
        return dict(pred_agents_states=pred_agents_states, pred_area_logit=pred_area_logit, pred_map_aux=pred_map_aux)   # v3.3: no scene head


class AgentDecoder6(nn.Module):
    """Run 3B's agent decoder (drive_jepa_run3a.agent_decoder.AgentDecoder: 300 slots, 3 layers, class / box / velocity heads)
    on the 6 views x 2 slices: its layers and heads as they are; its ray code fed with the true rays (each token's ray, the
    same for both slices, as Phase 1's wrapper); masked (view, slice) tokens excluded from the cross-attention."""

    def __init__(self):
        super().__init__()
        from navsim.agents.drive_jepa_run3a.agent_decoder import AgentDecoder
        self.d = AgentDecoder(layers=3, queries=300)

    def forward(self, tokens, cam_centre, rays, slice_ok):
        """tokens (B, 6, 1024, 1024); cam_centre (B, 6, 3); rays (B, 6, 512, 3); slice_ok (B, 6, 2)."""
        d = self.d
        B = tokens.shape[0]
        x = tokens.reshape(B, NV * NS * GH * GW, 1024)
        if not torch.is_autocast_enabled():
            x = x.to(d.proj.weight.dtype)
        mem = d.ln_tok(d.proj(x))
        with torch.autocast(device_type="cuda", enabled=False):
            P = cam_centre.float()[:, :, None, None, :] + d.depths[None, None, None, :, None] * rays.float()[:, :, :, None, :]
            pts = (P * d.scale).flatten(-2)                                                  # (B, 6, 512, 48)
        rp = d.ray_mlp(pts)[:, :, None].expand(B, NV, NS, GH * GW, D).reshape(B, -1, D).to(mem.dtype)
        k = mem + rp
        keep = slice_ok[:, :, :, None].expand(B, NV, NS, GH * GW).reshape(B, -1)
        a = d.query[None].expand(B, -1, -1)
        ref = d.ref[None].expand(B, -1, -1)
        outs = []
        for layer in d.layers:
            pos = d.pos_mlp(ref * d.scale)
            h = layer.ln_sa(a)
            a = a + layer.drop(layer.sa(h + pos, h + pos, h))
            a = a + layer.drop(_mha_masked(layer.ca, layer.ln_ca(a) + pos, k, mem, keep))
            a = a + layer.drop(layer.ffn(layer.ln_ff(a)))
            ref_new = ref + layer.ref_mlp(a).float()
            outs.append({"logits": layer.cls_head(a).float(), "box": torch.cat([ref_new, layer.box_head(a).float()], -1),
                         "vel": layer.vel_head(a).float(), "feat": a})
            ref = ref_new.detach()
        return outs


def _mha_masked(m, q, k, v, keep):
    B, Nq, Dm = q.shape
    sh = lambda x: x.view(B, -1, m.h, Dm // m.h).transpose(1, 2)  # noqa: E731
    mask = keep[:, None, None, :]
    out = F.scaled_dot_product_attention(sh(m.q(q)), sh(m.k(k)), sh(m.v(v)), attn_mask=mask,
                                         dropout_p=m.dropout if m.training else 0.0)
    return m.o(out.transpose(1, 2).reshape(B, Nq, Dm))


def build(dev, cfg=None, with_encoder=True, compile_blocks=False):
    vit = None
    if with_encoder:
        import model2 as M2
        vit, _ = M2.build_encoder(dev, compile_blocks=compile_blocks)
    return Run3C(vit, cfg).to(dev)

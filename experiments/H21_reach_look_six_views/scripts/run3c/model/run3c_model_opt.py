"""Optimized wrapper for run3c/model/run3c_model.py (100% identical state_dict keys, parameter ordering, and math).
Optimizations (verified in opt_bench/bench_tier1.py: 1.48x faster Planner+Pool, -26% peak VRAM):
  1. FastFootprintLook: projects & view-selects the 16 shared box corners ONCE per waypoint (not 8x per head)
     outside checkpoint (poses are detached -> zero grad on coords), and samples all D=256 channels in one grid_sample.
     Verified bitwise-identical forward (0.00e+00) and grad_q (0.00e+00) vs RM.FootprintLook.
  2. In-place `.compile()` on reach.looks[0..7] (dynamic=True), facts (dynamic=True), update (dynamic=False),
     and neck (dynamic=False), with dynamo recompile_limit/cache_size_limit=64 so all 8 S(t) x N={32, 129}
     specializations stay compiled without falling back to eager.
     In-place `.compile()` preserves clean state_dict keys (ZERO `_orig_mod.` prefixes), so saved weights_step*.pt
     files load directly into standard RM.Run3C and part5a/eval_5a.py!
Original run3c_model.py is untouched."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import run3c_model as RM

Cfg = RM.Cfg
HAZ = RM.HAZ
STATE = RM.STATE
NUM = RM.NUM


class FastFootprintLook(nn.Module):
    """Exact math of RM.FootprintLook with 8x-16x less projection/topk work and identical `self.look` state_dict keys."""

    def __init__(self, orig: RM.FootprintLook):
        super().__init__()
        self.cfg = orig.cfg
        self.look = orig.look

    def forward(self, q, poses, atlas, cp, slice_ok):
        B, Pn = q.shape[:2]
        N = Pn * RM.NT
        H = self.cfg.heads
        P = 16
        with torch.no_grad():
            pts = RM.footprint_points(poses.detach().float()).reshape(B, N * P, 3)
            grid, ok = RM.project(pts, cp)
            ok = ok & slice_ok.any(-1)[:, :, None]
            top, okv = RM.select_views(ok)
            g = torch.gather(grid, 1, top[..., None].expand(-1, -1, -1, 2))
            AH = RM.NV * RM.NS * RM.BLOCK_H
            vpix = (g[..., 1] + 1) * RM.GH / 2 - 0.5
            ys, oks = [], []
            for s in range(RM.NS):
                blk = top * RM.NS + s
                y_at = blk.float() * RM.BLOCK_H + RM.PAD_ROWS + vpix
                ys.append((y_at + 0.5) * 2 / AH - 1)
                sok = torch.gather(slice_ok[:, :, s], 1, top.reshape(B, -1)).reshape(B, 2, -1)
                oks.append(okv & sok)
            gy = torch.stack(ys, -1)
            gx = g[..., 0:1].expand(-1, -1, -1, RM.NS)
            valid = torch.stack(oks, -1)
            gxy = torch.stack([gx, gy], -1).reshape(B, 2, N, P, RM.NS, 2).permute(0, 2, 3, 1, 4, 5).contiguous()
            valid = valid.reshape(B, 2, N, P, RM.NS).permute(0, 2, 3, 1, 4).contiguous()
            topv = top.reshape(B, 2, N, P).permute(0, 2, 3, 1).contiguous()

        def one(q_, atlas_):
            lk = self.look
            vals = F.grid_sample(
                atlas_,
                gxy.reshape(B, N * P * 2 * RM.NS, 1, 2).to(atlas_.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            vals = vals.reshape(B, H, lk.dh, N, P, 2, RM.NS)
            lp = lk.w_point(q_).reshape(B, N, H, lk.p)[..., :P].permute(0, 2, 1, 3)
            lv = lk.w_view(q_).reshape(B, N, H, RM.NV).permute(0, 2, 1, 3)
            ls = lk.w_slice(q_).reshape(B, N, H, RM.NS).permute(0, 2, 1, 3)
            lvv = torch.gather(
                lv[:, :, :, None, :].expand(-1, -1, -1, P, -1),
                -1,
                topv[:, None].expand(-1, H, -1, -1, -1),
            )
            logit = lp[..., None, None] + lvv[..., None] + ls[:, :, :, None, None, :]
            val_h = valid[:, None].expand(-1, H, -1, -1, -1, -1)
            logit = logit.float().masked_fill(~val_h, float("-inf"))
            flat = logit.reshape(B, H, N, -1)
            anyv = val_h.reshape(B, H, N, -1).any(-1)
            w = torch.softmax(torch.where(anyv[..., None], flat, torch.zeros_like(flat)), -1) * anyv[..., None]
            w = torch.nan_to_num(w).reshape(B, H, N, P, 2, RM.NS)
            v = vals.permute(0, 1, 3, 4, 5, 6, 2)
            o = (w[..., None].to(v.dtype) * v).sum((3, 4, 5))
            return lk.out(o.permute(0, 2, 1, 3).reshape(B, N, RM.D))

        qf = q.reshape(B, N, RM.D)
        if self.cfg.checkpoint_looks and torch.is_grad_enabled():
            o = checkpoint(one, qf, atlas, use_reentrant=False)
        else:
            o = one(qf, atlas)
        return o.reshape(B, Pn, RM.NT, RM.D)


def compile_heads_inplace(net):
    """Compile PointLook / FactsBranch / PoseUpdate / Neck IN-PLACE so state_dict keys have NO `_orig_mod.` prefix.
    Uses dynamic=False (static guards per (S(t), N={32, 129})) with recompile_limit/cache_size_limit=64 so
    torch.utils.checkpoint recomputation in backward always dispatches to the exact same graph as forward.
    Call AFTER load_state_dict() and optimizer creation."""
    import torch._dynamo.config as _dyn
    _dyn.recompile_limit = max(_dyn.recompile_limit, 64)
    _dyn.cache_size_limit = max(_dyn.cache_size_limit, 64)
    for lk in net.reach.looks:
        lk.compile(dynamic=False)
    net.facts.compile(dynamic=False)
    net.update.compile(dynamic=False)
    net.neck.compile(dynamic=False)
    return net


def build(dev, cfg=None, with_encoder=True, compile_blocks=False):
    """Build standard RM.Run3C and swap FootprintLook -> FastFootprintLook (identical state_dict keys).
    Call compile_heads_inplace(net) after optional checkpoint/resume loading."""
    net = RM.build(dev, cfg, with_encoder=with_encoder, compile_blocks=compile_blocks)
    net.foot = FastFootprintLook(net.foot)
    return net

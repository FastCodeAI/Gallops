"""H22 (DA-WAM, arXiv 2608.19085): a short future latent per proposal, which the scorer reads.

FuturePredictor: K learned future queries, conditioned on the path (its waypoints and its 8 refined tokens; "per_path")
or on the scene alone ("shared"), attend over the scene (the projected WA-JEPA tokens, pooled 4x4: 4 cameras x 32 =
128 tokens) in a small transformer decoder. Output (B, P, K, C).

FutureDecoder (training only): 128 learned queries, one per pooled target token, attend over one path's K future
tokens and map to WA-JEPA's 1024 dims. Its target is the frozen encoder's tokens of the next sample, so the frozen
encoder plays the paper's EMA target (the paper's "frozen target" variant).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

POOL = 4  # 16 x 32 token grid -> 4 x 8 per camera
CAMS, GRID_H, GRID_W, ENC_DIM = 4, 16, 32, 1024
POOLED = CAMS * (GRID_H // POOL) * (GRID_W // POOL)  # 128


def pool_tokens(x: torch.Tensor) -> torch.Tensor:
    """(..., 4, 512, D) tokens -> (..., 128, D): each camera's 16 x 32 grid averaged over 4 x 4 cells."""
    *lead, cams, n, d = x.shape
    assert cams == CAMS and n == GRID_H * GRID_W, x.shape
    g = x.reshape(-1, GRID_H // POOL, POOL, GRID_W // POOL, POOL, d).float().mean((2, 4))
    return g.reshape(*lead, POOLED, d).to(x.dtype)


def path_code(proposals: torch.Tensor) -> torch.Tensor:
    """(B, P, T, 3) x, y, heading -> (B, P, T * 4): x/64, y/64, cos, sin (the scale the global look used)."""
    x, y, h = proposals.unbind(-1)
    return torch.stack([x / 64, y / 64, torch.cos(h), torch.sin(h)], -1).flatten(-2)


def decoder(d_model: int, layers: int) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(d_model, nhead=8, dim_feedforward=4 * d_model, dropout=0.0,
                                       batch_first=True, norm_first=True)
    return nn.TransformerDecoder(layer, layers)


class FuturePredictor(nn.Module):
    def __init__(self, d_model: int, poses: int, mode: str, queries: int = 8, layers: int = 2):
        super().__init__()
        assert mode in ("shared", "per_path"), mode
        self.mode, self.k = mode, queries
        self.queries = nn.Parameter(torch.randn(queries, d_model) * 0.02)
        self.scene_pos = nn.Parameter(torch.randn(POOLED, d_model) * 0.02)
        self.scene_norm = nn.LayerNorm(d_model)
        if mode == "per_path":
            self.action = nn.Sequential(nn.Linear(poses * 4, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
            self.path_norm = nn.LayerNorm(d_model)
        self.ego = nn.LayerNorm(d_model)
        self.decoder = decoder(d_model, layers)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, scene: torch.Tensor, path_tokens: torch.Tensor, proposals: torch.Tensor,
                ego: torch.Tensor) -> torch.Tensor:
        """scene (B, 128, C) pooled projected tokens; path_tokens (B, P, T, C); proposals (B, P, T, 3); ego (B, C).
        Returns (B, P, K, C)."""
        b, p = proposals.shape[:2]
        memory = self.scene_norm(scene) + self.scene_pos
        cond = self.ego(ego)[:, None]  # (B, 1, C)
        if self.mode == "shared":
            q = self.queries[None] + cond  # (B, K, C)
            fut = self.decoder(q, memory)
            return self.out_norm(fut)[:, None].expand(b, p, self.k, -1)
        # per path: the path's own refined tokens (max over waypoints, as the scorer reads them) and its waypoints
        path = self.path_norm(path_tokens.amax(-2)) + self.action(path_code(proposals.detach().float()).to(scene.dtype))
        q = self.queries[None, None] + (path + cond)[:, :, None]  # (B, P, K, C)
        mem = memory[:, None].expand(b, p, *memory.shape[1:]).reshape(b * p, *memory.shape[1:])
        fut = self.decoder(q.reshape(b * p, self.k, -1), mem)
        return self.out_norm(fut).reshape(b, p, self.k, -1)


class FutureDecoder(nn.Module):
    """Training only: one path's K future tokens -> the 128 pooled WA-JEPA target tokens (1024 dims)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(POOLED, d_model) * 0.02)
        self.decoder = decoder(d_model, 1)
        self.head = nn.Linear(d_model, ENC_DIM)

    def forward(self, future: torch.Tensor) -> torch.Tensor:
        """future (N, K, C) -> (N, 128, 1024)."""
        q = self.queries[None].expand(future.shape[0], -1, -1)
        return self.head(self.decoder(q, future))


def expert_index(proposals: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
    """(B, P, T, 3), (B, T, >=2) -> (B,) the proposal with the least mean xy distance to the expert's path."""
    d = (proposals[..., :2].float() - expert[:, None, :, :2].float()).norm(dim=-1).mean(-1)
    return d.argmin(1)


def future_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """L1 between the decoded future (B, 128, 1024) and the target tokens, each target token layer-normed (no affine,
    so the loss does not chase the encoder's per-token scale); samples whose next frame is missing (valid 0) are
    dropped. Zero, with a gradient path, when none is valid."""
    tgt = F.layer_norm(target.float(), target.shape[-1:])
    per = (pred.float() - tgt).abs().mean((1, 2))
    w = valid.float()
    return (per * w).sum() / w.sum().clamp(min=1.0)

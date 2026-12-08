"""Shared test fixtures: real camera parameters (enc6v geometry) and random inputs of the model's shapes."""
import pickle
import sys

import numpy as np
import torch

for p in ("{runs}/run3c/model", "{runs}/enc6v_check", "{runs}/views360"):
    if p not in sys.path:
        sys.path.insert(0, p)


def nav_cams(i=0):
    import enc6v as E6
    import geom as G
    calib = pickle.load(open("{data.paddock_data}/enc6v_check/nav/nav_calib.pkl", "rb"))["frames"]
    tok = sorted(calib)[i]
    c = calib[tok]
    cams = [G.navsim_cam(c["cams"][k], c["lidar2ego"]) for k in E6.NAV_CAMS]
    cp = np.stack([E6.cam_params(cam, "nav") for cam in cams]).astype(np.float32)
    rays = np.stack([E6.token_rays(cam, "nav") for cam in cams]).astype(np.float32)
    return tok, cams, cp, rays


def inputs(B=2, seed=0, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    _, _, cp, rays = nav_cams()
    tokens = torch.randn(B, 6, 1024, 1024, generator=g) * 0.5
    ego = torch.randn(B, 4, 11, generator=g) * 0.1
    slice_ok = torch.ones(B, 6, 2, dtype=torch.bool)
    slice_partial = torch.zeros(B, 6, 2, dtype=torch.bool)
    return dict(tokens=tokens.to(dev), ego_status=ego.to(dev), cp=torch.as_tensor(cp)[None].expand(B, -1, -1).contiguous().to(dev),
                rays=torch.as_tensor(rays)[None].expand(B, -1, -1, -1).contiguous().to(dev), slice_ok=slice_ok.to(dev),
                slice_partial=slice_partial.to(dev))

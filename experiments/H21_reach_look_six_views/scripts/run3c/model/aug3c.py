"""Run 3C inputs on the GPU: augmentation with the geometry kept exact (distortion included), the true rays from the camera
parameters, the missing-frame drop, and the encoder clips.

cp layout (enc6v.cam_params, 29): ego2cam R (0-8), t (9-11) | fx skew cx fy cy (12-16) | k1 k2 p1 p2 k3 (17-21) | fold (22) |
row0 (23) sx (24) sy (25) Wout (26) Hout (27) | present (28). Processed-image normalised coords (project_t):
un = (u + 0.5) sx / Wout, vn = (v + 0.5 - row0) sy / Hout.
Augmentation (Run 3B's values; per sample): position jitter (calibration only, image not warped), angle jitter (camera rotated;
image warped exactly: processed pixel -> undistorted ray of the new camera -> old camera -> its distorted pixel), zoom in
[1, 1 + zoom_max] on zoom_p of the samples (same factor for all six views; image zoomed about its centre; K updated exactly),
one whole view dropped in drop_p of the samples, and (Run 3C) the 1-3 oldest frames masked in frame_drop_p of the samples."""
import math

import torch
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def undistort(xd, yd, d, iters=50):
    """OpenCV fixed point (views360/geom.undistort). d (..., 5) broadcastable to xd's batch dims + 1."""
    k1, k2, p1, p2, k3 = (d[..., i] for i in range(5))
    x, y = xd, yd
    for _ in range(iters):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    return x, y


def distort(x, y, d):
    k1, k2, p1, p2, k3 = (d[..., i] for i in range(5))
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    return x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y


def pix_to_norm(u, v, cp):
    """original-image pixel (u, v) -> distorted normalised (xd, yd) (inverse of K with skew)."""
    fx, s, cx, fy, cy = (cp[..., 12 + i][..., None] for i in range(5))
    yd = (v - cy) / fy
    xd = (u - cx - s * yd) / fx
    return xd, yd


def norm_to_pix(xd, yd, cp):
    fx, s, cx, fy, cy = (cp[..., 12 + i][..., None] for i in range(5))
    return fx * xd + s * yd + cx, fy * yd + cy


def processed_to_pix(gx, gy, cp):
    """processed-image pixel-edge coords (gx in [0, Wout], gy in [0, Hout]) -> original pixel centres convention (u, v)."""
    sx, sy, r0 = cp[..., 24][..., None], cp[..., 25][..., None], cp[..., 23][..., None]
    return gx / sx - 0.5, gy / sy + r0 - 0.5


def rays_from_cp(cp, grid=(16, 32), patch=16):
    """true rays through the token centres (enc6v.token_rays): cp (B, V, 29) -> (B, V, Hg * Wg, 3) unit, ego frame."""
    B, V = cp.shape[:2]
    Hg, Wg = grid
    dev = cp.device
    gy, gx = torch.meshgrid((torch.arange(Hg, device=dev) + 0.5) * patch, (torch.arange(Wg, device=dev) + 0.5) * patch, indexing="ij")
    gx = gx.reshape(1, 1, -1).double().expand(B, V, -1)
    gy = gy.reshape(1, 1, -1).double().expand(B, V, -1)
    c = cp.double()
    u, v = processed_to_pix(gx, gy, c)
    xd, yd = pix_to_norm(u, v, c)
    x, y = undistort(xd, yd, c[..., 17:22][:, :, None, :])
    dcam = torch.stack([x, y, torch.ones_like(x)], -1)
    dcam = dcam / dcam.norm(dim=-1, keepdim=True)
    R = c[..., :9].reshape(B, V, 3, 3)                       # ego -> cam
    dego = torch.einsum("bvji,bvnj->bvni", R, dcam)           # R^T d
    return dego.float()


def cam_centre(cp):
    R = cp[..., :9].reshape(*cp.shape[:-1], 3, 3)
    t = cp[..., 9:12]
    return -torch.einsum("...ji,...j->...i", R, t)


def rot_small(B, V, sigma_rad, gen, dev):
    """random small rotations (axis-angle, each component N(0, sigma)) -> (B, V, 3, 3)."""
    w = torch.randn(B, V, 3, device=dev, generator=gen, dtype=torch.float64) * sigma_rad
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = w / th
    K = torch.zeros(B, V, 3, 3, device=dev, dtype=torch.float64)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    th = th[..., None]
    return torch.eye(3, device=dev, dtype=torch.float64) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def warp_rotation(images, cp_old, cp_new, Rj, out_hw=(256, 512), coarse=(64, 128)):
    """images (B, V, T, 3, H, W) uint8 of the old cameras -> images seen by the rotated cameras (ego2cam R' = Rj R).
    For each processed pixel of the new camera: undistort -> ray in the new camera -> Rj^T -> old camera -> distort -> old
    processed pixel. Map computed on a coarse grid, upsampled bilinearly (rotations are ~1 deg)."""
    B, V, T, C, H, W = images.shape
    ch, cw = coarse
    dev = images.device
    gy, gx = torch.meshgrid((torch.arange(ch, device=dev) + 0.5) * (H / ch), (torch.arange(cw, device=dev) + 0.5) * (W / cw), indexing="ij")
    gx = gx.reshape(1, 1, -1).double().expand(B, V, -1)
    gy = gy.reshape(1, 1, -1).double().expand(B, V, -1)
    cn, co = cp_new.double(), cp_old.double()
    u, v = processed_to_pix(gx, gy, cn)
    xd, yd = pix_to_norm(u, v, cn)
    x, y = undistort(xd, yd, cn[..., 17:22][:, :, None, :])
    d = torch.stack([x, y, torch.ones_like(x)], -1)
    d_old = torch.einsum("bvji,bvnj->bvni", Rj, d)                                       # Rj^T d
    zo = d_old[..., 2].clamp(min=1e-6)
    x2, y2 = d_old[..., 0] / zo, d_old[..., 1] / zo
    x2d, y2d = distort(x2, y2, co[..., 17:22][:, :, None, :])
    u2, v2 = norm_to_pix(x2d, y2d, co)
    un = (u2 + 0.5) * co[..., 24][..., None] / co[..., 26][..., None]
    vn = (v2 + 0.5 - co[..., 23][..., None]) * co[..., 25][..., None] / co[..., 27][..., None]
    g = torch.stack([un * 2 - 1, vn * 2 - 1], -1).reshape(B * V, ch, cw, 2).permute(0, 3, 1, 2)
    g = F.interpolate(g.float(), size=(H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)  # (BV, H, W, 2)
    img = images.reshape(B * V, T * C, H, W).float()
    out = F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(B, V, T, C, H, W).round().clamp(0, 255).to(torch.uint8)


def zoom_images(images, z):
    """zoom about the processed image centre by z (B,) >= 1."""
    B, V, T, C, H, W = images.shape
    theta = torch.zeros(B, 2, 3, device=images.device)
    theta[:, 0, 0] = 1.0 / z
    theta[:, 1, 1] = 1.0 / z
    g = F.affine_grid(theta, (B, T * C, H, W), align_corners=False)
    img = images.permute(0, 1, 2, 3, 4, 5).reshape(B, V * T * C, H, W).float()
    out = F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(B, V, T, C, H, W).round().clamp(0, 255).to(torch.uint8)


def zoom_cp(cp, z):
    """exact K update for a zoom by z about the processed image centre (see module docstring)."""
    c = cp.clone()
    z = z[:, None].to(cp.dtype)
    a = c[..., 24] / c[..., 26]
    b = c[..., 25] / c[..., 27]
    r0 = c[..., 23]
    c0x = 0.5 * z - 0.5 + 0.5 * (1 - z) / a
    c[..., 12] = z * c[..., 12]
    c[..., 13] = z * c[..., 13]
    c[..., 14] = z * c[..., 14] + c0x
    c[..., 15] = z * c[..., 15]
    c[..., 16] = z * c[..., 16] + (z - 1) * (0.5 - r0) + 0.5 * (1 - z) / b
    return c


def fill_frames(images, frame_ok):
    """missing frames <- the nearest present frame of the same view, the later one preferred (never black)."""
    B, V, T = frame_ok.shape
    idx = torch.arange(T, device=images.device)[None, None].expand(B, V, T).clone()
    for t in range(T):
        best = torch.full((B, V), -1, device=images.device, dtype=torch.long)
        bestd = torch.full((B, V), 99, device=images.device, dtype=torch.long)
        for s in list(range(t, T)) + list(range(t - 1, -1, -1)):
            d = abs(s - t)
            take = frame_ok[:, :, s] & (d < bestd)
            best = torch.where(take, torch.full_like(best, s), best)
            bestd = torch.where(take, torch.full_like(bestd, d), bestd)
        idx[:, :, t] = torch.where(best >= 0, best, idx[:, :, t])
    gi = idx[:, :, :, None, None, None].expand(-1, -1, -1, *images.shape[3:])
    return torch.gather(images, 2, gi)


def slices(frame_ok, view_ok):
    """(B, V, 4), (B, V) -> slice_ok, slice_partial (B, V, 2): a slice is usable if one of its two frames is real."""
    f = frame_ok.reshape(*frame_ok.shape[:2], 2, 2)
    ok = view_ok[..., None] & f.any(-1)
    return ok, ok & ~f.all(-1)


def augment(images, cp, frame_ok, view_ok, gen, cfg):
    """images (B, 6, 4, 3, 256, 512) uint8 GPU; cp (B, 6, 29) float; frame_ok (B, 6, 4); view_ok (B, 6).
    cfg: angle_deg, shift_m, zoom_max, zoom_p, drop_p, frame_drop_p -> images, cp, frame_ok, view_ok, info."""
    B, V = cp.shape[:2]
    dev = images.device
    info = {}
    cp = cp.double()
    # position jitter (calibration only)
    if cfg.get("shift_m", 0) > 0:
        R = cp[..., :9].reshape(B, V, 3, 3)
        dlt = torch.randn(B, V, 3, device=dev, generator=gen, dtype=torch.float64) * cfg["shift_m"]
        cp[..., 9:12] = cp[..., 9:12] - torch.einsum("bvij,bvj->bvi", R, dlt)
    # angle jitter
    if cfg.get("angle_deg", 0) > 0:
        Rj = rot_small(B, V, math.radians(cfg["angle_deg"]), gen, dev)
        cp_new = cp.clone()
        cp_new[..., :9] = (Rj @ cp[..., :9].reshape(B, V, 3, 3)).reshape(B, V, 9)
        cp_new[..., 9:12] = torch.einsum("bvij,bvj->bvi", Rj, cp[..., 9:12])
        images = warp_rotation(images, cp, cp_new, Rj)
        cp = cp_new
    # zoom
    if cfg.get("zoom_max", 0) > 0 and cfg.get("zoom_p", 0) > 0:
        on = torch.rand(B, device=dev, generator=gen) < cfg["zoom_p"]
        z = torch.where(on, 1.0 + torch.rand(B, device=dev, generator=gen) * cfg["zoom_max"], torch.ones(B, device=dev))
        if bool(on.any()):
            images = torch.where(on[:, None, None, None, None, None], zoom_images(images, z), images)
            cp = torch.where(on[:, None, None], zoom_cp(cp, z.double()), cp)
        info["zoomed"] = int(on.sum())
    # camera dropout: one whole view
    view_ok = view_ok.clone()
    if cfg.get("drop_p", 0) > 0:
        on = torch.rand(B, device=dev, generator=gen) < cfg["drop_p"]
        which = torch.randint(0, V, (B,), device=dev, generator=gen)
        drop = on[:, None] & (torch.arange(V, device=dev)[None] == which[:, None])
        view_ok = view_ok & ~drop
        info["views_dropped"] = int(on.sum())
    # missing-frame training: the 1-3 oldest frames of every view
    frame_ok = frame_ok.clone()
    if cfg.get("frame_drop_p", 0) > 0:
        on = torch.rand(B, device=dev, generator=gen) < cfg["frame_drop_p"]
        k = torch.randint(1, 4, (B,), device=dev, generator=gen)
        drop = on[:, None, None] & (torch.arange(4, device=dev)[None, None] < k[:, None, None])
        frame_ok = frame_ok & ~drop
        info["frames_dropped_samples"] = int(on.sum())
    frame_ok = frame_ok & view_ok[..., None]
    images = fill_frames(images, frame_ok)
    cp = cp.float()
    cp[..., 28] = view_ok.float()
    return images, cp, frame_ok, view_ok, info


def to_clips(images):
    """(B, 6, 4, 3, 256, 512) uint8 -> (B * 6, 3, 4, 256, 512) normalised float (frames oldest first: tubelet 1 = frames 0, 1)."""
    B, V, T, C, H, W = images.shape
    x = images.float() / 255.0
    m = torch.tensor(MEAN, device=x.device).view(1, 1, 1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 1, 1, 3, 1, 1)
    x = (x - m) / s
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B * V, C, T, H, W)

"""Run 3C (spec v3.3, run3c/CLAUDE.md) at inference, for the regression gate of 02 Dec 2026: load a trainer checkpoint, turn raw
camera images + calibration + ego state into the model's inputs exactly as training made them, run the planner, pick one of the 32
round-4 paths with the v3.3 default formula. Shared by the Paddock adapter (worktrees/gate-oct27 .../models/run3c/policy.py) and
the golden check (run3c/infer/golden_nav.py), so both run the same code.

Inputs, per call (one scene):
  views   up to 6, slot order B0 F0 L0 R0 L1 R1 (enc6v / run3c_model). Per view: 4 frames (t - 1.5, t - 1.0, t - 0.5, t), each an
          RGB uint8 image or None (missing); the view's calibration K (3x3, pixel centres at integers), cam2ego (4x4, OpenCV
          optical axes: x right, y down, z forward; ego x forward, y left, z up), optional distortion D (k1 k2 p1 p2 k3).
  ego     the current frame's (vx, vy, ax, ay) in the ego frame and the NAVSIM command one-hot [left, straight, right, unknown]
          -> Run 3B's 11 numbers (pose 0 0 0 | v | a | command); only the current row is read (run3c_model.plan: ego_status[:, -1]).
  history (comfort only) past ego states for NAVSIM's history comfort, see Comfort.

Images (training's preprocessing, data/data.py + enc6v): rows r0..r1 kept, cv2.resize to 512 x 256 INTER_LINEAR, RGB.
  NAVSIM 1920 x 1080: rows 28..1052 (Phase 1's crop: round(H * 28 / 1080) top and bottom), the crop and resize of every NAVSIM
  training image (Phase 1's copies, L1/R1 too, were then re-encoded as JPEG q95: `jpeg_q`, the adapter's RUN3C_JPEG_Q, re-applies it;
  with it and each log's own distortion the 512 x 256 views and cp equal training's bit for bit, golden_nav.py exactD).
  Other 16:9 images (nuScenes 1600 x 900, NeuRAD 1599 x 900, Bench2Drive 800 x 450): the same rule, round(H * 28 / 1080) rows.
  Not 16:9 (KITScenes 3504 x 2272): the centred band of round(W * 1024 / 1920) rows (NAVSIM's 1.875 aspect), or all rows if the
  image is wider than that. The geometry travels in cp, so any crop is exact; this one keeps the full horizontal field of view.
cp (enc6v.cam_params, 29 numbers): ego2cam R t | fx skew cx fy cy | D (0 = pinhole) | fold | row0 sx sy Wout Hout | present.
  NAVSIM's cameras have strong barrel distortion (k1 = -0.356); a feed that carries only K (Paddock's Observation) gets it back
  with RUN3C_DISTORTION=navsim: each slot's mean D over the 1,192 navtrain logs (run3c/index/nav_calib.npz; per-log std <= 0.005).
Missing frames / views (data.py's rule): a missing frame takes the nearest present frame of its view (later on a tie,
  aug3c.fill_frames); a view with no frame is masked (view_ok False, cp[28] = 0).
Model (eval_5a.py's path): aug3c.augment with every jitter 0, rays from cp, slices, encoder (bf16), neck, plan (4 rounds); the
  pick reads round 4's poses P_4 and facts F_4.
Pick (maths.pick_scores / pick, v3.3 defaults: m = (0, 0, 0, 0, 0.8, 0), w = (5, 5, 2, 2), ruler A d_min 5 m, no veto):
  gates = P(by 4 s) of the 6 hazards; TTC ok = closeness >= 1.0 s at every step; lane ok = lane offset <= 0.5 m at every step;
  metres = arc length; comfort = RUN3C_SCORE_DOMAIN navsim: NAVSIM's history comfort of each path (Comfort), lead: 1 (as on LEAD).
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np

RUN3C = Path(os.environ.get("RUN3C_CODE", "{runs}/run3c"))
NAVSIM_DEVKIT = os.environ.get("NAVSIM_DEVKIT_ROOT", "{data.drivejepa_tree}/navsim_v2")
for _p in (str(RUN3C / "model"), "{runs}/run3b/v2", "{runs}/run3b/v2/model",
           "{runs}/run3b/v2/data", "{runs}/run3b/r3b", "{runs}/run3b/gpulab",
           "{runs}/run3b/gpulab/rollout", "{runs}/run3b/gpulab/agentfacts",
           "{runs}/run3a-adapted", NAVSIM_DEVKIT, "{runs}/enc6v_check",
           "{runs}/views360"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SLOTS = ("B0", "F0", "L0", "R0", "L1", "R1")
NV, NT = 6, 4
OUT_W, OUT_H = 512, 256
NAV_CALIB = "{data.paddock_data}/run3c/index/nav_calib.npz"
DOMAINS = ("navsim", "lead")
DISTORTIONS = ("none", "navsim")
# NAVSIM's one-hot [left, straight, right, unknown] (drivejepa policy COMMAND_ONE_HOT, by paddock Command value)
COMMAND_ONE_HOT = {0: (0, 0, 1, 0), 1: (1, 0, 0, 0), 2: (0, 1, 0, 0), 3: (0, 0, 0, 1)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ geometry
def crop_rows(width, height):
    """(r0, r1) of the rows kept before the resize to 512 x 256 (module docstring, Images)."""
    if abs(width * 9 - height * 16) <= 1e-3 * width * 9:                      # 16:9 within 0.1 %
        r0 = int(round(height * 28 / 1080))
        return r0, height - r0
    hc = int(round(width * 1024 / 1920))
    if hc >= height:
        return 0, height
    r0 = (height - hc) // 2
    return r0, r0 + hc


def fold_radius(D):
    import geom as G
    return G.fold_radius(np.asarray(D, np.float64))


def cam_params(K, cam2ego, width, height, rows, D=None, present=True):
    """enc6v.cam_params for any image size: (29,) ego2cam R (9) t (3) | fx skew cx fy cy | k1 k2 p1 p2 k3 | fold | row0 sx sy
    Wout Hout | present."""
    E = np.linalg.inv(np.asarray(cam2ego, np.float64))
    K = np.asarray(K, np.float64)
    d = np.zeros(5) if D is None else np.r_[np.asarray(D, np.float64), np.zeros(5)][:5]
    fold = 1e9 if D is None else min(float(fold_radius(d)), 1e9)
    r0, r1 = rows
    return np.r_[E[:3, :3].ravel(), E[:3, 3], K[0, 0], K[0, 1], K[0, 2], K[1, 1], K[1, 2], d, fold, r0, OUT_W / width,
                 OUT_H / (r1 - r0), OUT_W, OUT_H, float(present)]


def process(image, rows, jpeg_q=0):
    """RGB uint8 (H, W, 3) -> (3, 256, 512) uint8: rows r0..r1, cv2.resize INTER_LINEAR (Phase 1 / enc6v / lead squash)."""
    import cv2
    im = np.ascontiguousarray(np.asarray(image)[rows[0]:rows[1], :, :3])
    out = cv2.resize(im, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    if jpeg_q:
        ok, buf = cv2.imencode(".jpg", out[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    return np.ascontiguousarray(out.transpose(2, 0, 1))


_NAV_D = None


def navsim_distortion():
    """per slot (B0 F0 L0 R0 L1 R1) the mean distortion over the navtrain logs (index/nav_calib.npz cp[17:22])."""
    global _NAV_D
    if _NAV_D is None:
        cp = np.load(NAV_CALIB)["cp"]
        _NAV_D = cp[:, :, 17:22].astype(np.float64).mean(0)
    return _NAV_D


def build_inputs(views, ego, command, distortion="none", jpeg_q=0):
    """views: list of 6 (slot order) of None or dict(frames=[4 x (RGB uint8 | None)], K, cam2ego, D=None) -> dict of numpy arrays
    images (6, 4, 3, 256, 512) uint8, frame_ok (6, 4), view_ok (6,), cp (6, 29), ego_status (4, 11), and per-view sizes.
    ego = (vx, vy, ax, ay); command = paddock Command value (0 right, 1 left, 2 straight, 3 follow -> unknown) or a 4-tuple."""
    images = np.zeros((NV, NT, 3, OUT_H, OUT_W), np.uint8)
    frame_ok = np.zeros((NV, NT), bool)
    cp = np.zeros((NV, 29), np.float64)
    sizes = [None] * NV
    nav_d = navsim_distortion() if distortion == "navsim" else None
    for s, v in enumerate(views):
        if v is None:
            continue
        frames = v["frames"]
        shp = next((np.asarray(f).shape for f in frames if f is not None), None)
        if shp is None:
            continue
        H, W = shp[:2]
        rows = crop_rows(W, H)
        for t, f in enumerate(frames):
            if f is None:
                continue
            assert np.asarray(f).shape[:2] == (H, W), (SLOTS[s], np.asarray(f).shape, (H, W))
            images[s, t] = process(f, rows, jpeg_q)
            frame_ok[s, t] = True
        D = v.get("D")
        if D is None and nav_d is not None:
            D = nav_d[s]
        cp[s] = cam_params(v["K"], v["cam2ego"], W, H, rows, D)
        sizes[s] = (W, H, rows)
    view_ok = frame_ok.any(1)
    cp[:, 28] = view_ok.astype(np.float64)
    cmd = COMMAND_ONE_HOT[int(command)] if np.ndim(command) == 0 else tuple(command)
    row = np.r_[0.0, 0.0, 0.0, ego[0], ego[1], ego[2], ego[3], cmd].astype(np.float32)
    ego_status = np.repeat(row[None], 4, 0)                                    # only row -1 is read
    return dict(images=images, frame_ok=frame_ok, view_ok=view_ok, cp=cp.astype(np.float32), ego_status=ego_status, sizes=sizes)


# ------------------------------------------------------------------------------------------------------------- comfort
class Comfort:
    """NAVSIM's history comfort of each path, as the live labeller computes it for NAVSIM training samples (gpulab agentfacts
    _comfort on gpulab rollout states): the 32 paths rolled out by NAVSIM's LQR tracker + Pacifica bicycle (rollout.simulate
    'nav', 41 states at 0.1 s from the current state), the logged history prepended (14 states at t - 1.5 .. t - 0.2 s, 0.1 s
    apart, as metric_cache.past_human_trajectory sampled by the labeller), the six comfort values / their limits per 0.1 s
    index, max over each step's window, float16-rounded, >= 1 anywhere in 4 s = not comfortable.
    Start state: (0, 0, 0, vx, vy, ax, ay, 0, 0, 0, 0) in the current ego frame (NAVSIM's logged states carry no steering or
    yaw rate either). History: the recorded frames' relative poses and (vx, vy, ax, ay), interpolated (PCHIP) onto the 0.1 s
    grid, only where the recorded frames reach (a closed-loop run's first frames have a shorter history, H < 14)."""

    def __init__(self, device):
        import torch
        import agentfacts as AF
        import rollout as RO
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        self.torch, self.AF, self.RO, self.dev = torch, AF, RO, device
        vp = get_pacifica_parameters()
        self.wb, self.r2c = float(vp.wheel_base), float(vp.rear_axle_to_center)

    @staticmethod
    def history(frames):
        """frames: list of dict(t (s, <= 0, current = 0), x, y, h (current frame), vx, vy, ax, ay), any order -> (H, 11)."""
        from scipy.interpolate import PchipInterpolator
        fr = sorted([f for f in frames if f["t"] <= 1e-6], key=lambda f: f["t"])
        grid = -1.5 + 0.1 * np.arange(14)                                      # t - 1.5 .. t - 0.2
        if len(fr) < 2:
            return np.zeros((0, 11))
        ts = np.array([f["t"] for f in fr])
        keep = np.r_[np.diff(ts) > 1e-3, True]                                 # one frame per time stamp (the latest)
        fr = [f for f, k in zip(fr, keep) if k]
        ts = ts[keep]
        if len(fr) < 2:
            return np.zeros((0, 11))
        g = grid[grid >= ts[0] - 1e-6]
        if not len(g):
            return np.zeros((0, 11))
        cols = {}
        for k in ("x", "y", "vx", "vy", "ax", "ay"):
            cols[k] = PchipInterpolator(ts, np.array([f[k] for f in fr]))(g)
        cols["h"] = PchipInterpolator(ts, np.unwrap(np.array([f["h"] for f in fr])))(g)
        out = np.zeros((len(g), 11))
        out[:, 0], out[:, 1], out[:, 2] = cols["x"], cols["y"], cols["h"]
        out[:, 3], out[:, 4], out[:, 5], out[:, 6] = cols["vx"], cols["vy"], cols["ax"], cols["ay"]
        return out

    def __call__(self, poses, ego, hist):
        """poses (P, 8, 3) torch (ego frame at t, rear axle); ego (vx, vy, ax, ay); hist (H, 11) -> comfortable (P,) bool torch,
        and the per-path max ratio (P,) float."""
        torch = self.torch
        scene = dict(kind="nav", s0=np.array([0, 0, 0, ego[0], ego[1], ego[2], ego[3], 0, 0, 0, 0], np.float64),
                     origin=np.zeros(3), cs=np.array([1.0, 0.0]), wb_model=np.float64(self.wb))
        states = self.RO.simulate("nav", [scene], poses[None].double())       # (1, P, 41, 11)
        H = int(len(hist))
        h = np.asarray(hist, np.float64).reshape(1, H, 11) if H else np.zeros((1, 1, 11))
        T = dict(hist=torch.as_tensor(h, dtype=torch.float64, device=states.device),
                 hgroups=[(H, torch.zeros(1, dtype=torch.int64, device=states.device))], comfort_r2c=self.r2c)
        ratios = self.AF._comfort(T, states, states.device)                    # (1, P, 41, 6)
        cs = self.AF._consts(states.device)
        rs = self.AF._per_step(ratios.transpose(-1, -2), "max", cs["win"])    # (1, P, 6, 8)
        step_bad = self.AF.f16_round(rs).to(torch.float32).amax(-2) >= 1.0     # (1, P, 8)
        return ~step_bad[0].any(-1), rs[0].amax((-1, -2)).float()


# --------------------------------------------------------------------------------------------------------------- model
class Run3CInfer:
    def __init__(self, checkpoint, device="cuda", domain="navsim", mem_gb=None):
        if domain not in DOMAINS:
            raise ValueError(f"RUN3C_SCORE_DOMAIN={domain!r}; expected one of {DOMAINS}")
        self.checkpoint, self.device, self.domain, self.mem_gb = checkpoint, device, domain, mem_gb
        self.net = None
        self.info = {}

    def load(self):
        import torch
        import aug3c as AUG
        import maths as MA
        import run3c_model as RM
        self.torch, self.AUG, self.MA, self.RM = torch, AUG, MA, RM
        dev = torch.device(self.device)
        if self.mem_gb and dev.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(dev).total_memory))
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        c0 = ck["cfg"]
        cfg = RM.Cfg(r0=c0["r0"], v_max=c0["v_max"], s4=c0["s4"], heads=c0["heads"], heights=tuple(c0["heights"]), checkpoint_looks=False)
        net = RM.build(dev, cfg, with_encoder=True).eval()
        miss, unexp = net.load_state_dict(ck["weights"], strict=False)
        bad_miss = [k for k in miss if not k.startswith("encoder.")]
        if unexp or bad_miss:
            raise RuntimeError(f"checkpoint does not match the model: unexpected {unexp[:5]}, missing {bad_miss[:5]}")
        self.net, self.dev = net, dev
        self.gen = torch.Generator(device=dev).manual_seed(0)
        self.comfort = Comfort(dev) if self.domain == "navsim" else None
        self.info = dict(checkpoint=str(self.checkpoint), sha256=sha256(self.checkpoint), updates=int(ck.get("updates", -1)),
                         run=ck.get("args", {}).get("name"), cfg=dict(c0), loaded_tensors=len(ck["weights"]),
                         score_domain=self.domain, pick="maths.pick_scores defaults (m 0 0 0 0 0.8 0, w 5 5 2 2, ruler A d_min 5 m, "
                         "no veto) on round 4", comfort=("NAVSIM history comfort (gpulab rollout + agentfacts._comfort)"
                                                         if self.domain == "navsim" else "1 (LEAD / CARLA)"))
        return self

    def run(self, inp, ego=(0.0, 0.0, 0.0, 0.0), hist=None, comfort_override=None):
        """inp = build_inputs(...) (numpy) or tensors with a leading batch dim of 1 -> dict (numpy): poses (32, 8, 3) round 4,
        facts (round 4, each (32, 8)), p_fail (32, 6), metres, ttc_ok, lane_ok, comfort, scores (32,), pick, trajectory (8, 3).
        comfort_override: (32,) bool used in place of the computed comfort (golden check only)."""
        torch, AUG, MA = self.torch, self.AUG, self.MA
        dev = self.dev
        t = lambda k: torch.as_tensor(np.asarray(inp[k]))[None].to(dev) if not torch.is_tensor(inp[k]) else inp[k].to(dev)  # noqa: E731
        zero_aug = dict(angle_deg=0, shift_m=0, zoom_max=0, zoom_p=0, drop_p=0, frame_drop_p=0)
        with torch.no_grad():
            images, cp, frame_ok, view_ok, _ = AUG.augment(t("images"), t("cp").float(), t("frame_ok").bool(), t("view_ok").bool(),
                                                           self.gen, zero_aug)
            rays = AUG.rays_from_cp(cp)
            slice_ok, slice_partial = AUG.slices(frame_ok, view_ok)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = self.net.encoder(AUG.to_clips(images), group=8)
                del images
                _, atlas = self.net.neck(tokens, rays, slice_ok, slice_partial)
                pl = self.net.plan(atlas, cp, slice_ok, t("ego_status").float())
            fv4 = pl["facts"][3]
            poses4 = pl["poses"][3].float()                                    # (1, 32, 8, 3)
            p_fail = torch.stack([fv4[k][..., -1].float() for k in MA.GATES], -1)
            metres = MA.path_metres(poses4)
            ttc_ok = (fv4["ttc"].float() >= MA.TTC_OK_S).all(-1)
            lane_ok = (fv4["lane_off"].float() <= MA.LANE_OK_M).all(-1)
            ratio_max = None
            if comfort_override is not None:
                comfort = torch.as_tensor(np.asarray(comfort_override), device=dev)[None].float()
            elif self.comfort is not None:
                ok, ratio_max = self.comfort(poses4[0], ego, np.zeros((0, 11)) if hist is None else hist)
                comfort = ok[None].float()
            else:
                comfort = torch.ones_like(metres)
            sc = MA.pick_scores(p_fail, metres, ttc_ok, lane_ok, comfort)
            k = int(MA.pick(sc)[0])
        out = dict(poses=poses4[0].cpu().numpy(), p_fail=p_fail[0].cpu().numpy(), metres=metres[0].cpu().numpy(),
                   ttc_ok=ttc_ok[0].cpu().numpy(), lane_ok=lane_ok[0].cpu().numpy(), comfort=comfort[0].cpu().numpy() > 0.5,
                   scores=sc[0].float().cpu().numpy(), pick=k, trajectory=poses4[0, k].cpu().numpy(),
                   facts={kk: v[0].float().cpu().numpy() for kk, v in fv4.items()},
                   ratio_max=None if ratio_max is None else ratio_max.cpu().numpy())
        return out

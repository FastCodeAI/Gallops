"""Run 3C (paddock-ops/run3c/CLAUDE.md, spec v3.3) as a paddock Policy. Ops adapter (02 Dec 2026, regression gate), not for a
PR as it stands: code tree, venv and checkpoint are this site's absolute paths.

The model and its inputs are run3c/infer/run3c_infer.py (`build_inputs`, `Run3CInfer`, `Comfort`), the same code the golden
check (run3c/infer/golden_nav.py) runs against the Part 5a held-out eval. This file only turns paddock Observations into those
inputs.

*Cameras -> slots.* Run 3C reads six views in slot order B0 F0 L0 R0 L1 R1 (NAVSIM CAM_B0 F0 L0 R0 L1 R1; LEAD cameras at 180,
0, -57.5, +57.5, -122.5, +122.5 degrees). paddock's six nuScenes names map by direction: CAM_BACK -> B0, CAM_FRONT -> F0,
CAM_FRONT_LEFT -> L0, CAM_FRONT_RIGHT -> R0, CAM_BACK_LEFT -> L1, CAM_BACK_RIGHT -> R1. Each camera goes in at its own
calibration (camera2image, camera2ego: optical axes on the ego frame), so the looks project exactly whatever rig a benchmark
has. A model that declares fewer cameras (RUN3C_CAMERAS; the run3c_nav model declares the four NAVSIM's gate data has) gets the
others masked, as in training (data.py: a view with no frame is masked; NAVSIM's L1 / R1 were present in 20 % of training
samples).

*Frames.* Four frames at t - 1.5, t - 1.0, t - 0.5, t, picked by timestamp from the recorded history (as the drivejepa adapter
picks its four). A target with no recorded frame within 0.25 s is a missing frame: it takes the nearest present frame and is
flagged, as data.py / aug3c.fill_frames do in training (the slice-status embedding sees it). A closed-loop run's first replans
therefore see their missing past as missing, not as a frozen scene.

*Ego.* Run 3B's 11 numbers from the current frame: pose (0, 0, 0), velocity (vx, vy) and acceleration (ax, ay) in the ego frame
from the CAN bus layout (paddock protocol: accel 7:10, velocity 13:16), the command as NAVSIM's one-hot [left, straight, right,
unknown]. FOLLOW_REFERENCE goes in as unknown, or as straight with RUN3C_FOLLOW=straight (LEAD's training inputs encode
lane-follow as straight; the Bench2Drive launch sets it, as Run 3B's command-fix gate did).

*Pick.* maths.pick_scores with the v3.3 defaults on round 4 (run3c_infer). Comfort: RUN3C_SCORE_DOMAIN=navsim (default) computes
NAVSIM's history comfort of each path (NAVSIM's tracker rollout, the recorded ego history prepended); lead (Bench2Drive) sets it to
1, as for LEAD samples in training.

*Ego origin.* Run 3C's ego frame is the rear axle (NAVSIM; LEAD's cameras were placed 1.3886 m ahead of the CARLA actor origin,
views360.geom.MKZ_REAR_AXLE_X). nuScenes, neuroNCAP, NAVSIM and AlpaSim hand over rear-axle frames; paddock's Bench2Drive agent
hands over the CARLA actor origin (the car's centre). RUN3C_EGO_X_OFFSET (m, default 0; Bench2Drive launch 1.3886) moves every
camera into the rear-axle frame (x + offset) and returns the plan as the actor origin's path (x - offset + offset cos h,
y + offset sin h), so the tracker gets the centre's waypoints.

*Distortion.* paddock's Observation carries a pinhole K only. Every benchmark here but NAVSIM hands over pinhole images; NAVSIM's
cameras have k1 = -0.356, so the run3c_nav model sets RUN3C_DISTORTION=navsim (each slot's mean NAVSIM distortion).

Every answer carries ``extras["run3c_pick"]``: the chosen index (of 32), its score, the views and real frames the model saw, and
the share of the 32 judged comfortable.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

from paddock.policy.protocol import Command, Observation, Policy, Trajectory

#: paddock camera -> Run 3C view slot (B0 F0 L0 R0 L1 R1).
SLOT_OF = {
    "CAM_BACK": 0,
    "CAM_FRONT": 1,
    "CAM_FRONT_LEFT": 2,
    "CAM_FRONT_RIGHT": 3,
    "CAM_BACK_LEFT": 4,
    "CAM_BACK_RIGHT": 5,
}
ALL_CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
HISTORY_FRAMES = 4
HISTORY_DT = 0.5
FRAME_TOL_S = 0.25
FOLLOW = ("unknown", "straight")
CANBUS_ACCEL, CANBUS_YAW_RATE, CANBUS_VELOCITY = 7, 12, 13


def yaw_of(pose: np.ndarray) -> float:
    return float(np.arctan2(pose[1, 0], pose[0, 0]))


def relative_pose(pose: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(x, y, heading) of *pose* in *reference*'s frame."""
    delta = np.linalg.inv(reference) @ pose
    return np.array([delta[0, 3], delta[1, 3], yaw_of(delta)], dtype=np.float64)


def _engine_module():
    code = os.environ.get("RUN3C_CODE", "{runs}/run3c")
    path = os.path.join(code, "infer")
    if path not in sys.path:
        sys.path.insert(0, path)
    import run3c_infer  # noqa: E402

    return run3c_infer


class Run3CPolicy(Policy):
    cameras = ALL_CAMERAS
    waypoint_dt = HISTORY_DT

    def __init__(self, checkpoint: str | None = None, device: str = "cuda", *, cameras=None, domain=None, distortion=None,
                 jpeg_q=None, follow=None, ego_x_offset=None) -> None:
        env = os.environ.get
        self.checkpoint = checkpoint or env("RUN3C_CHECKPOINT")
        self.device = device
        cams = cameras or [c for c in env("RUN3C_CAMERAS", ",".join(ALL_CAMERAS)).split(",") if c]
        unknown = [c for c in cams if c not in SLOT_OF]
        if unknown:
            raise ValueError(f"RUN3C_CAMERAS: no Run 3C slot for {unknown}")
        self.cameras = tuple(cams)
        self.domain = domain or env("RUN3C_SCORE_DOMAIN", "navsim")
        self.distortion = distortion or env("RUN3C_DISTORTION", "none")
        self.jpeg_q = int(jpeg_q if jpeg_q is not None else env("RUN3C_JPEG_Q", "0"))
        self.follow = follow or env("RUN3C_FOLLOW", "unknown")
        self.mem_gb = float(env("RUN3C_GPU_MEM_GB", "0") or 0) or None
        self.ego_x_offset = float(ego_x_offset if ego_x_offset is not None else env("RUN3C_EGO_X_OFFSET", "0") or 0)
        if self.follow not in FOLLOW:
            raise ValueError(f"RUN3C_FOLLOW={self.follow!r}; expected one of {FOLLOW}")
        E = _engine_module()
        if self.domain not in E.DOMAINS:
            raise ValueError(f"RUN3C_SCORE_DOMAIN={self.domain!r}; expected one of {E.DOMAINS}")
        if self.distortion not in E.DISTORTIONS:
            raise ValueError(f"RUN3C_DISTORTION={self.distortion!r}; expected one of {E.DISTORTIONS}")
        self.E = E
        self.engine = None
        self.history: list[dict[str, Any]] = []
        self.counts = {"replans": 0, "views_seen": [0] * 6, "frames_real": 0, "frames_asked": 0, "comfortable_paths": 0,
                       "paths": 0, "seconds": 0.0}
        self.camera_sizes: dict[str, set] = {}

    # ------------------------------------------------------------------ lifecycle
    def load(self) -> None:
        if not self.checkpoint:
            raise RuntimeError("no checkpoint: set RUN3C_CHECKPOINT (model.yaml supplies it)")
        if self.engine is None:
            self.engine = self.E.Run3CInfer(self.checkpoint, self.device, self.domain, self.mem_gb).load()
        self.reset()

    def reset(self) -> None:
        self.history = []

    # ------------------------------------------------------------------ history
    def _record(self, obs: Observation) -> None:
        self.history.append({"obs": obs, "timestamp": int(obs.timestamp_us), "ego2world": np.asarray(obs.ego2world, np.float64),
                             "canbus": np.asarray(obs.canbus, np.float64), "command": int(obs.command)})
        if len(self.history) > 128:
            self.history = self.history[-128:]

    def _select(self) -> list[tuple[dict[str, Any], bool]]:
        now = self.history[-1]["timestamp"]
        out = []
        for step in range(HISTORY_FRAMES - 1, -1, -1):
            target = now - int(round(step * HISTORY_DT * 1e6))
            nearest = min(self.history, key=lambda f: abs(f["timestamp"] - target))
            out.append((nearest, abs(nearest["timestamp"] - target) <= FRAME_TOL_S * 1e6))
        return out

    def _image(self, frame: dict[str, Any], camera: str):
        cache = frame.setdefault("images", {})
        if camera not in cache:
            obs = frame.get("obs")
            try:
                cache[camera] = None if obs is None else np.asarray(obs.image(camera))
            except KeyError:  # the observation carries no image for this camera
                cache[camera] = None
        return cache[camera]

    def _inputs(self):
        chosen = self._select()
        current = self.history[-1]
        obs = current["obs"]
        views: list = [None] * 6
        for camera in self.cameras:
            if camera not in obs.camera2image or camera not in obs.camera2ego:
                continue
            frames = [self._image(f, camera) if ok else None for f, ok in chosen]
            if all(f is None for f in frames):
                continue
            for f in frames:
                if f is not None:
                    self.camera_sizes.setdefault(camera, set()).add(f"{f.shape[1]}x{f.shape[0]}")
            cam2ego = np.array(obs.camera2ego[camera], dtype=np.float64)
            cam2ego[0, 3] += self.ego_x_offset                                   # into the rear-axle frame
            views[SLOT_OF[camera]] = {"frames": frames, "K": obs.camera2image[camera], "cam2ego": cam2ego}
        # images are kept only while a frame can still be chosen (the last ~2 s)
        for f in self.history[:-24]:
            f.pop("images", None)
            f["obs"] = None
        cb = current["canbus"]
        ego = (float(cb[CANBUS_VELOCITY]), float(cb[CANBUS_VELOCITY + 1]), float(cb[CANBUS_ACCEL]), float(cb[CANBUS_ACCEL + 1]))
        command = current["command"]
        if command == int(Command.FOLLOW_REFERENCE) and self.follow == "straight":
            command = int(Command.STRAIGHT)
        inp = self.E.build_inputs(views, ego, command, self.distortion, self.jpeg_q)
        hist = None
        if self.domain == "navsim":
            ref = current["ego2world"]
            frames = []
            for f in self.history:
                t = (f["timestamp"] - current["timestamp"]) / 1e6
                if t < -1.6:
                    continue
                x, y, h = relative_pose(f["ego2world"], ref)
                c = f["canbus"]
                frames.append(dict(t=t, x=x, y=y, h=h, vx=c[CANBUS_VELOCITY], vy=c[CANBUS_VELOCITY + 1], ax=c[CANBUS_ACCEL],
                                   ay=c[CANBUS_ACCEL + 1]))
            hist = self.E.Comfort.history(frames)
        return inp, ego, hist, [ok for _, ok in chosen]

    # ------------------------------------------------------------------ inference
    def observe(self, obs: Observation) -> None:
        """Record only: the model is a pure function of the recorded history (as drivejepa's observe)."""
        self._record(obs)

    def forward(self, obs: Observation) -> dict[str, Any]:
        """Record *obs* and return the engine's raw output (all 32 paths, facts, scores) plus the inputs' summary."""
        if self.engine is None:
            raise RuntimeError("load() must be called before infer()")
        t0 = time.time()
        self._record(obs)
        inp, ego, hist, frames_ok = self._inputs()
        out = self.engine.run(inp, ego, hist)
        out["inputs"] = inp
        out["hist_len"] = 0 if hist is None else int(len(hist))
        c = self.counts
        c["replans"] += 1
        for s in range(6):
            c["views_seen"][s] += int(inp["view_ok"][s])
        c["frames_real"] += int(inp["frame_ok"][inp["view_ok"]].sum())
        c["frames_asked"] += int(inp["view_ok"].sum()) * HISTORY_FRAMES
        c["comfortable_paths"] += int(out["comfort"].sum())
        c["paths"] += int(out["comfort"].size)
        c["seconds"] += time.time() - t0
        return out

    def infer(self, obs: Observation) -> Trajectory:
        out = self.forward(obs)
        k = int(out["pick"])
        inp = out["inputs"]
        traj = np.asarray(out["trajectory"], dtype=np.float64).copy()
        if self.ego_x_offset:                                                    # rear axle's path -> the harness origin's
            d, h = self.ego_x_offset, traj[:, 2]
            traj[:, 0] = traj[:, 0] - d + d * np.cos(h)
            traj[:, 1] = traj[:, 1] + d * np.sin(h)
        pick = {"chosen_index": k, "chosen_score": float(out["scores"][k]),
                "views": "".join(s if ok else "-" for s, ok in zip(("B", "F", "L", "R", "l", "r"), inp["view_ok"])),
                "real_frames": int(inp["frame_ok"].sum()), "comfortable_share": float(np.mean(out["comfort"])),
                "history_states": int(out["hist_len"])}
        return Trajectory(traj, dt=HISTORY_DT, extras={"run3c_pick": pick})

    def diagnostics(self) -> dict[str, Any]:
        c = self.counts
        n = max(1, c["replans"])
        return {
            "agent_package": "run3c (run3c/infer/run3c_infer.py)",
            **(self.engine.info if self.engine is not None else {}),
            "cameras": list(self.cameras),
            "slots": {cam: ("B0", "F0", "L0", "R0", "L1", "R1")[SLOT_OF[cam]] for cam in self.cameras},
            "distortion": self.distortion, "jpeg_q": self.jpeg_q, "follow_command": self.follow, "ego_x_offset_m": self.ego_x_offset,
            "camera_sizes": {k: sorted(v) for k, v in self.camera_sizes.items()},
            "replans": c["replans"],
            "views_seen_share": [round(v / n, 4) for v in c["views_seen"]],
            "real_frame_share": round(c["frames_real"] / max(1, c["frames_asked"]), 4),
            "comfortable_path_share": round(c["comfortable_paths"] / max(1, c["paths"]), 4),
            "seconds_per_replan": round(c["seconds"] / n, 3),
            "camera_frame": "ego",
        }


POLICY = Run3CPolicy

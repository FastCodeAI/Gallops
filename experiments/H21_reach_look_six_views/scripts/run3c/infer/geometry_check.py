"""Geometry check of the Run 3C adapter per benchmark (02 Dec 2026): each benchmark's camera calibration, as paddock hands it to
the node, through run3c_infer.cam_params (the cp the model reads), then test points projected through cp exactly as the rays
are built (enc6v.token_rays' pixel convention, distortion when cp has it). Reference rigs: NAVSIM training (index/nav_calib.npz,
mean over logs) and LEAD training (index/lead_rig.npz).

Per slot: optical-axis yaw / pitch in the ego frame (deg; yaw + = left), camera position (m), horizontal field of view (deg).
Test points (ego frame, z = 1.0 m above the origin): ahead (10, 0), left45 (9, 7), right45 (9, -7), left (1, 10), right (1, -10),
behind (-12, 0),
back-left (-6, 8), back-right (-6, -8) -> the slots that see each, with the 512 x 256 pixel position.
"""
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "{runs}/views360")
import run3c_infer as E  # noqa: E402

SLOTS = E.SLOTS
SLOT_OF = {"CAM_BACK": 0, "CAM_FRONT": 1, "CAM_FRONT_LEFT": 2, "CAM_FRONT_RIGHT": 3, "CAM_BACK_LEFT": 4, "CAM_BACK_RIGHT": 5}
POINTS = {"ahead": (10, 0), "left45": (9, 7), "right45": (9, -7), "left": (1, 10), "right": (1, -10), "behind": (-12, 0),
          "back_left": (-6, 8), "back_right": (-6, -8)}
Z = 1.0
B2D_REAR_AXLE = 1.3886


def quat_mat(q):  # w x y z
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project_cp(cp, P):
    """ego points (N, 3) -> (u, v) in the 512 x 256 slot image (pixel centres at integers + 0.5 -> 0..512), in-image flag."""
    import geom as G
    R, t = cp[:9].reshape(3, 3), cp[9:12]
    fx, sk, cx, fy, cy = cp[12:17]
    D, fold = cp[17:22], cp[22]
    r0, sx, sy = cp[23], cp[24], cp[25]
    Xc = P @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
    ok = z > 0.05
    if np.any(D != 0):
        r = np.sqrt(x * x + y * y)
        ok &= r < fold
        x, y = G.distort(x, y, D)
    with np.errstate(invalid="ignore", over="ignore"):
        u = fx * x + sk * y + cx
        v = fy * y + cy
    us, vs = (u + 0.5) * sx, (v - r0 + 0.5) * sy
    ok &= (us >= 0) & (us < 512) & (vs >= 0) & (vs < 256)
    return us, vs, ok


def describe(cp):
    R, t = cp[:9].reshape(3, 3), cp[9:12]
    c2e = np.linalg.inv(np.r_[np.c_[R, t], [[0, 0, 0, 1]]])
    zax = c2e[:3, 2]
    yaw = math.degrees(math.atan2(zax[1], zax[0]))
    pitch = math.degrees(math.atan2(-zax[2], math.hypot(zax[0], zax[1])))   # + = down
    W = cp[26] / cp[24]
    hfov = math.degrees(2 * math.atan(W / 2 / cp[12])) if cp[21] == 0 and cp[17] == 0 else None
    return dict(yaw=round(yaw, 1), pitch_down=round(pitch, 1), pos=np.round(c2e[:3, 3], 2).tolist(),
                hfov=None if hfov is None else round(hfov, 1), crop_rows=[int(cp[23]), int(round(cp[23] + cp[27] / cp[25]))],
                src_w=int(round(W)))


def check(name, cams, note=""):
    """cams: {paddock camera: (K, cam2ego, W, H, D or None)} -> report dict."""
    cp = np.zeros((6, 29))
    for cam, (K, c2e, W, H, D) in cams.items():
        s = SLOT_OF[cam]
        cp[s] = E.cam_params(K, c2e, W, H, E.crop_rows(W, H), D)
    P = np.array([[x, y, Z] for x, y in POINTS.values()], np.float64)
    out = dict(benchmark=name, note=note, slots={}, points={})
    for s in range(6):
        if cp[s, 28] == 0:
            out["slots"][SLOTS[s]] = "masked"
            continue
        out["slots"][SLOTS[s]] = describe(cp[s])
    for k, pname in enumerate(POINTS):
        seen = []
        for s in range(6):
            if cp[s, 28] == 0:
                continue
            us, vs, ok = project_cp(cp[s], P[k:k + 1])
            if ok[0]:
                seen.append(f"{SLOTS[s]} ({us[0]:.0f}, {vs[0]:.0f})")
        out["points"][pname] = seen or ["none"]
    return out


def nav_rig():
    cp = np.load("{data.paddock_data}/run3c/index/nav_calib.npz")["cp"].astype(np.float64)
    return cp.mean(0)


def from_cp(name, cp, note):
    P = np.array([[x, y, Z] for x, y in POINTS.values()], np.float64)
    out = dict(benchmark=name, note=note, slots={SLOTS[s]: describe(cp[s]) for s in range(6)}, points={})
    for k, pname in enumerate(POINTS):
        seen = []
        for s in range(6):
            us, vs, ok = project_cp(cp[s], P[k:k + 1])
            if ok[0]:
                seen.append(f"{SLOTS[s]} ({us[0]:.0f}, {vs[0]:.0f})")
        out["points"][pname] = seen or ["none"]
    return out


def b2d(offset):
    import geom as G
    CAM_TF = {"CAM_FRONT": (1.5, 0.0, 1.5, 0.0, 0.0, 0.0), "CAM_FRONT_LEFT": (1.0, -0.5, 1.5, 0.0, 0.0, -55.0),
              "CAM_FRONT_RIGHT": (1.0, 0.5, 1.5, 0.0, 0.0, 55.0), "CAM_BACK": (-1.5, 0.0, 1.5, 0.0, 0.0, 180.0),
              "CAM_BACK_LEFT": (0.0, -0.6, 1.5, 0.0, 0.0, -110.0), "CAM_BACK_RIGHT": (0.0, 0.6, 1.5, 0.0, 0.0, 110.0)}
    FOV = {"CAM_FRONT": 70.0, "CAM_FRONT_LEFT": 70.0, "CAM_FRONT_RIGHT": 70.0, "CAM_BACK": 110.0, "CAM_BACK_LEFT": 70.0,
           "CAM_BACK_RIGHT": 70.0}
    F = np.diag([1.0, -1.0, 1.0, 1.0])
    R_OPT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    cams = {}
    for cid, (x, y, z, roll, pitch, yaw) in CAM_TF.items():       # paddock bench2drive/agent.py, verbatim maths
        m = F @ G.carla_matrix((x, y, z), (roll, pitch, yaw)) @ F
        m[:3, :3] = m[:3, :3] @ R_OPT
        m[0, 3] += offset                                            # the adapter's RUN3C_EGO_X_OFFSET
        f = 800 / (2.0 * math.tan(math.radians(FOV[cid]) / 2.0))
        cams[cid] = (np.array([[f, 0, 400.0], [0, f, 225.0], [0, 0, 1]]), m, 800, 450, None)
    return cams


def nuscenes_cams(root, W, H):
    tab = lambda n: json.load(open(f"{root}/v1.0-trainval/{n}.json"))  # noqa: E731
    sensors = {s["token"]: s["channel"] for s in tab("sensor")}
    cams = {}
    for c in tab("calibrated_sensor"):
        ch = sensors[c["sensor_token"]]
        if ch in SLOT_OF and ch not in cams:
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = quat_mat(c["rotation"]), c["translation"]
            K = np.asarray(c["camera_intrinsic"], np.float64)
            if W != 1600:
                K = K.copy()
                K[0] *= W / 1600.0
            cams[ch] = (K, m, W, H, None)
    return cams


def kitscenes_cams(scene):
    RING = {"camera_ring_front": "CAM_FRONT", "camera_ring_front_left": "CAM_FRONT_LEFT", "camera_ring_front_right": "CAM_FRONT_RIGHT",
            "camera_ring_rear": "CAM_BACK", "camera_ring_rear_left": "CAM_BACK_LEFT", "camera_ring_rear_right": "CAM_BACK_RIGHT"}
    calib = json.load(open(f"{scene}/calibration/calib.json"))
    cams = {}
    for sensor, cam in RING.items():
        k = calib[sensor]["intrinsics"]
        f = float(k["focal_length"])
        K = np.array([[f, 0, float(k["principal_point_u"])], [0, f, float(k["principal_point_v"])], [0, 0, 1.0]])
        m = np.asarray(calib[sensor]["T_to_reference"], np.float64).copy()
        m[2, 3] += 2.2                                               # kitscenes harness POD_HEIGHT_M
        import glob
        from PIL import Image
        img = sorted(glob.glob(f"{scene}/{sensor}/*"))[0]
        W, H = Image.open(img).size
        cams[cam] = (K, m, W, H, None)
    return cams


def alpasim_cams(usdz, yaml_path):
    import yaml
    cfg = yaml.safe_load(open(yaml_path))
    extra = {c["logical_id"]: c for c in cfg["runtime"]["extra_cameras"]}
    z = zipfile.ZipFile(usdz)
    d = json.loads(z.read("rig_trajectories.json"))
    calib = {k.split("@")[0]: v for k, v in d["camera_calibrations"].items()}
    names = {"camera_front_wide_120fov": "CAM_FRONT", "camera_cross_left_120fov": "CAM_FRONT_LEFT",
             "camera_cross_right_120fov": "CAM_FRONT_RIGHT", "camera_rear_left_70fov": "CAM_BACK_LEFT",
             "camera_front_tele_30fov": "CAM_BACK", "camera_rear_right_70fov": "CAM_BACK_RIGHT"}
    cams = {}
    for lid, cam in names.items():
        e = extra[lid]
        p = e["intrinsics"]["opencv_pinhole"]
        K = np.array([[p["focal_length"][0], 0, p["principal_point"][0]], [0, p["focal_length"][1], p["principal_point"][1]], [0, 0, 1]])
        H, W = e["resolution_hw"]
        if "rig_to_camera" in e:
            r = e["rig_to_camera"]
            x, y, zq, w = r["rotation_xyzw"]
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = quat_mat((w, x, y, zq)), r["translation_m"]
        else:
            m = np.asarray(calib[lid]["T_sensor_rig"], np.float64)
        cams[cam] = (K, m, W, H, None)
    return cams


def main():
    out_path = Path(sys.argv[1])
    reps = []
    reps.append(from_cp("NAVSIM training rig (mean of 1,192 logs)", nav_rig(), "reference: what the model was trained on"))
    lr = np.load("{data.paddock_data}/run3c/index/lead_rig.npz")["cp"].astype(np.float64)
    reps.append(from_cp("LEAD training rig (CARLA)", lr, "reference: what the model was trained on"))
    nav = nav_rig()
    reps.append(check("NAVSIM gate (run3c_nav: 4 cameras, mean distortion)",
                      {c: (np.array([[nav[s, 12], nav[s, 13], nav[s, 14]], [0, nav[s, 15], nav[s, 16]], [0, 0, 1]]),
                           np.linalg.inv(np.r_[np.c_[nav[s, :9].reshape(3, 3), nav[s, 9:12]], [[0, 0, 0, 1]]]), 1920, 1080,
                           nav[s, 17:22]) for c, s in SLOT_OF.items() if s < 4},
                      "paddock CAMERA_SLOTS f0 l0 r0 b0; CAM_BACK_LEFT/RIGHT would be NAVSIM l2/r2 and are not in the gate data"))
    reps.append(check("nuScenes (1600 x 900)", nuscenes_cams("{data.p3_paddock}/nuscenes-ncap", 1600, 900),
                      "calibrated_sensor of the nuScenes subset; ego = rear axle"))
    reps.append(check("neuroNCAP (NeuRAD renders of nuScenes, 1599 x 900)", nuscenes_cams("{data.p3_paddock}/nuscenes-ncap", 1599, 900),
                      "the same nuScenes rig; K x-scaled to 1599 px"))
    ks = sorted(Path("{data.p4_naren}/kitscenes/data/val").iterdir())[0]
    reps.append(check(f"KITScenes ({ks.name[:8]})", kitscenes_cams(ks), "T_to_reference + pod height 2.2 m (paddock harness)"))
    reps.append(check("Bench2Drive, RUN3C_EGO_X_OFFSET=0 (paddock's actor origin)", b2d(0.0),
                      "CARLA left-handed -> F @ M @ F, R_OPT (paddock bench2drive/agent.py)"))
    reps.append(check(f"Bench2Drive, RUN3C_EGO_X_OFFSET={B2D_REAR_AXLE} (rear axle, as LEAD training)", b2d(B2D_REAR_AXLE),
                      "the launch setting"))
    alp = "{runs}/worktrees/gate-oct27-alp/src/paddock/adapters/benchmarks/alpasim/configs/driver/paddock_bridge_autoe2e.yaml"
    reps.append(check("AlpaSim (clip 04749bb9, autoe2e six-camera pinhole render)",
                      alpasim_cams("{data.siddesh_alpasim}/nre-artifacts/all-usdzs/7f0db37f-05d2-4704-b97d-99e74f965037.usdz", alp),
                      "front/cross: the scene's recorded T_sensor_rig; rear three: the profile's rig_to_camera; rig = rear axle"))
    json.dump(reps, open(out_path, "w"), indent=1)
    for r in reps:
        print(f"\n== {r['benchmark']}  [{r['note']}]")
        for s, d in r["slots"].items():
            print(f"  {s}: {d}")
        for p, v in r["points"].items():
            print(f"  {p:10s} -> {', '.join(v)}")


if __name__ == "__main__":
    main()

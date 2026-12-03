"""Golden check of the Run 3C inference path (run3c_infer.py + the paddock adapter's policy) against Part 5a's held-out eval.

The first --n NAVSIM rows of Part 5a's per_sample.npz (eval order) whose raw originals are all on the NAS go through five
paths, one model:
  ref      the eval's own inputs (Run3CData('heldout')._base: Phase 1's 512 x 256 copies, per-log cp) -> Run3CInfer.run
  adapt6   raw NAVSIM originals (NAS sensor_blobs, 1920 x 1080, decoded by paddock's load_frame) + the OpenScene calibration and
           ego state, as paddock's NAVSIM agent builds Observations (K, sensor2lidar, convert.canbus / pose_matrix / command), 4
           frames 0.5 s apart -> Run3CPolicy.forward, 6 cameras (CAM_BACK_LEFT/RIGHT fed NAVSIM's L1/R1), RUN3C_DISTORTION=navsim,
           no JPEG re-encode
  adapt6q  the same with RUN3C_JPEG_Q=95 (the run3c model's default)
  adapt4q  the run3c_nav model: four cameras (the gate's NAVSIM data has no L1/R1), L1/R1 masked, q95
  exactD   run3c_infer.build_inputs on the same originals with each log's true distortion and JPEG q95 (Phase 1's re-encode)
Labels: run 3B's GPU labeller (service.GPULabeller, the eval's labeller) on every path -> the labeller's comfort; each path's
pick under it, and the adapters' own comfort (run3c_infer.Comfort from the 4 recorded frames).
Writes golden.json + golden.npz to --out (a new directory; never overwritten).
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
RUN3C = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RUN3C / "data"))
sys.path.insert(0, "{runs}/worktrees/gate-oct27/src")
PER = "{data.paddock_data}/run3c/part5a/{run}/step{step:05d}/per_sample.npz"
CKPT = "{data.paddock_data}/run3c/runs/{run}/weights_step{step}.pt"
LOGS = "{data.paddock_data}/phase0a-labels/openscene_navtrain_logs"
BLOBS = "{data.nas}/naren/navsim/sensor_blobs/trainval"
NAV_CAMS = ("CAM_B0", "CAM_F0", "CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1")       # slot order
PADDOCK_OF = ("CAM_BACK", "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def quat_yaw(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def frames_of(log_frames, token):
    idx = {f["token"]: k for k, f in enumerate(log_frames)}
    k = idx[token]
    assert k >= 3, token
    return [log_frames[k - 3 + t] for t in range(4)]                          # 2 Hz logs: t - 1.5 .. t


def observations(fr4, cameras):
    """paddock Observations of the 4 frames, built as adapters/benchmarks/navsim/agent.py builds them."""
    from paddock.adapters.benchmarks.navsim.convert import COMMAND_FROM_ONE_HOT, canbus, pose_matrix
    from paddock.policy.protocol import Command, Observation
    cur = fr4[-1]
    g0 = np.array([*cur["ego2global_translation"][:2], quat_yaw(cur["ego2global_rotation"])])
    c0, s0 = np.cos(g0[2]), np.sin(g0[2])
    obs = []
    for t, f in enumerate(fr4):
        g = np.array([*f["ego2global_translation"][:2], quat_yaw(f["ego2global_rotation"])])
        d = g[:2] - g0[:2]
        pose = np.array([c0 * d[0] + s0 * d[1], -s0 * d[0] + c0 * d[1], (g[2] - g0[2] + np.pi) % (2 * np.pi) - np.pi])
        dyn = np.asarray(f["ego_dynamic_state"], np.float64)
        st = SimpleNamespace(ego_pose=pose, ego_velocity=dyn[:2], ego_acceleration=dyn[2:4])
        K, E, paths = {}, {}, {}
        for cam in cameras:
            c = f["cams"][NAV_CAMS[PADDOCK_OF.index(cam)]]
            K[cam] = np.asarray(c["cam_intrinsic"], np.float64)[:3, :3]
            e = np.eye(4)
            e[:3, :3], e[:3, 3] = c["sensor2lidar_rotation"], c["sensor2lidar_translation"]
            E[cam] = e
            paths[cam] = f"{BLOBS}/{c['data_path']}"
        hot = int(np.argmax(np.asarray(f["driving_command"]).ravel()))
        obs.append(Observation(images={}, image_paths=paths, ego2world=pose_matrix(pose), canbus=np.asarray(canbus(st, 0.0)),
                               timestamp_us=int(round((t - 3) * 0.5e6)), command=Command(int(COMMAND_FROM_ONE_HOT[hot])),
                               camera2image=K, camera2ego=E, lidar2ego=np.eye(4)))
    return obs


def exact_inputs(E, fr4, ego, command, jpeg_q):
    from paddock.policy.protocol import load_frame
    views = []
    for s, cam in enumerate(NAV_CAMS):
        c = fr4[-1]["cams"][cam]
        e = np.eye(4)
        e[:3, :3], e[:3, 3] = c["sensor2lidar_rotation"], c["sensor2lidar_translation"]
        views.append(dict(frames=[load_frame(f"{BLOBS}/{f['cams'][cam]['data_path']}") for f in fr4],
                          K=np.asarray(c["cam_intrinsic"])[:3, :3], cam2ego=e, D=np.asarray(c["distortion"], np.float64)))
    return E.build_inputs(views, ego, command, "none", jpeg_q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run3c_v33_main_mb32_opt_from20148")
    ap.add_argument("--step", type=int, default=23506)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem-gb", type=float, default=12.0)
    ap.add_argument("--lab-nav", type=int, default=2)
    ap.add_argument("--lab-mem-gb", type=float, default=4.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    t_start = time.time()
    sys.path.insert(0, "{runs}/run3b/gpulab")
    import service
    lab = service.GPULabeller(args.lab_nav, 0, mem_gb=args.lab_mem_gb)        # spawned before CUDA (as eval_5a)
    import run3c_infer as E
    import torch
    import importlib.util
    spec = importlib.util.spec_from_file_location("data3c", str(RUN3C / "data" / "data.py"))
    DATA = importlib.util.module_from_spec(spec)
    sys.modules["data3c"] = DATA
    spec.loader.exec_module(DATA)
    from paddock.adapters.models.run3c.policy import Run3CPolicy
    eng = E.Run3CInfer(CKPT.format(run=args.run, step=args.step), "cuda", "navsim", args.gpu_mem_gb).load()
    pols = {"adapt6": Run3CPolicy(checkpoint=eng.checkpoint, distortion="navsim", domain="navsim", jpeg_q=0),
            "adapt6q": Run3CPolicy(checkpoint=eng.checkpoint, distortion="navsim", domain="navsim", jpeg_q=95),
            "adapt4q": Run3CPolicy(checkpoint=eng.checkpoint, cameras=PADDOCK_OF[:4], distortion="navsim", domain="navsim", jpeg_q=95)}
    for pol in pols.values():
        pol.engine = eng
    MA = eng.MA
    per = dict(np.load(PER.format(run=args.run, step=args.step)))
    rows = np.where(per["ds"] == DATA.NAV)[0]
    ds = DATA.Run3CData("heldout")
    print(f"ready {time.time() - t_start:.0f} s; {len(rows)} NAVSIM rows in the eval, taking the first {args.n} with originals", flush=True)
    PATHS = ("ref", "adapt6", "adapt6q", "adapt4q", "exactD")
    R = {k: [] for k in ("token", "per_pick", "per_pick_metres", "per_min_dist", "ref_min_dist", "ego_ref", "ego_adapt", "img_mad",
                         "img_mad_6q", "img_mad_q95", "cp_diff", "cp_diff_meanD", "views_ref", "views6", "views4", "t_call_adapt6",
                         "t_call_adapt6q", "t_call_adapt4q", "hist_len")}
    for p in PATHS:
        R[f"poses_{p}"], R[f"pfail_{p}"], R[f"comfort_lab_{p}"], R[f"comfort_own_{p}"] = [], [], [], []
        R[f"ttc_ok_{p}"], R[f"lane_ok_{p}"], R[f"metres_{p}"] = [], [], []
    logs = {}
    skipped = []
    n = -1
    for row in rows:
        if n + 1 >= args.n:
            break
        i = int(per["scene_i"][row])
        j, m, o, s, group = ds._base(DATA.NAV, i)
        tok, log = m["token"], m["log"]
        if log not in logs:
            logs.clear()
            logs[log] = pickle.load(open(f"{LOGS}/{log}.pkl", "rb"))
        fr4 = frames_of(logs[log], tok)
        fok = s["frame_ok"].numpy()
        missing = [f"{BLOBS}/{f['cams'][cam]['data_path']}" for v, cam in enumerate(NAV_CAMS) for t, f in enumerate(fr4)
                   if fok[v, t] and not os.path.exists(f"{BLOBS}/{f['cams'][cam]['data_path']}")]
        if missing:                                                            # the NAS copy lacks some originals of this sample
            skipped.append(dict(token=tok, log=log, missing=len(missing), first=missing[0]))
            continue
        n += 1
        r1 = ds.p1.row(int(ds.p1_k[i]))
        assert [os.path.basename(f["cams"]["CAM_F0"]["data_path"]) for f in fr4] == [os.path.basename(p) for p in r1["images"][1]], tok
        # ---- ref
        inp_ref = {k: s[k].numpy() for k in ("images", "cp", "frame_ok", "view_ok", "ego_status")}
        o_ref = eng.run(inp_ref, comfort_override=np.ones(32, bool))
        # ---- adapters (policy path)
        outs = {}
        for name, pol in pols.items():
            pol.reset()
            obs = observations(fr4, pol.cameras)
            for ob in obs[:-1]:
                pol.observe(ob)
            t0 = time.time()
            outs[name] = pol.forward(obs[-1])
            torch.cuda.synchronize()
            R[f"t_call_{name}"].append(time.time() - t0)
        ego = tuple(float(x) for x in np.asarray(fr4[-1]["ego_dynamic_state"])[:4])
        cmd = tuple(int(x) for x in np.asarray(fr4[-1]["driving_command"]).ravel())
        inp_x = exact_inputs(E, fr4, ego, cmd, 95)
        outs["exactD"] = eng.run(inp_x, ego, None, comfort_override=np.ones(32, bool))
        outs["exactD"]["inputs"] = inp_x
        outs["ref"] = o_ref
        # ---- input checks (adapt6 vs ref)
        ia = outs["adapt6"]["inputs"]
        both = ia["frame_ok"] & inp_ref["frame_ok"]
        mad = [float(np.abs(ia["images"][v, t].astype(np.int16) - inp_ref["images"][v, t].astype(np.int16)).mean())
               for v in range(6) for t in range(4) if both[v, t]]
        madq = [float(np.abs(inp_x["images"][v, t].astype(np.int16) - inp_ref["images"][v, t].astype(np.int16)).mean())
                for v in range(6) for t in range(4) if both[v, t] and inp_x["frame_ok"][v, t]]
        R["img_mad"].append(np.mean(mad))
        i6 = outs["adapt6q"]["inputs"]
        R["img_mad_6q"].append(np.mean([float(np.abs(i6["images"][v, t].astype(np.int16) - inp_ref["images"][v, t].astype(np.int16)).mean())
                                        for v in range(6) for t in range(4) if both[v, t]]))
        R["cp_diff_meanD"].append(float(np.abs(ia["cp"] - inp_ref["cp"])[inp_ref["view_ok"]].max()))
        R["hist_len"].append(outs["adapt6"]["hist_len"])
        R["img_mad_q95"].append(np.mean(madq))
        cd = np.abs(inp_x["cp"] - inp_ref["cp"])[inp_ref["view_ok"]]
        R["cp_diff"].append(float(cd.max()))
        R["ego_ref"].append(inp_ref["ego_status"][-1])
        R["ego_adapt"].append(ia["ego_status"][-1])
        R["views_ref"].append(inp_ref["view_ok"])
        R["views6"].append(ia["view_ok"])
        R["views4"].append(outs["adapt4q"]["inputs"]["view_ok"])
        R["token"].append(tok)
        R["per_pick"].append(int(per["pick"][row]))
        R["per_pick_metres"].append(float(per["pick_metres"][row]))
        R["per_min_dist"].append(float(per["min_dist"][row]))
        ex = s["expert"].numpy()
        R["ref_min_dist"].append(float(np.linalg.norm(o_ref["poses"][:, :, :2] - ex[None, :, :2], axis=-1).mean(-1).min()))
        for p in PATHS:
            o_ = outs[p]
            R[f"poses_{p}"].append(o_["poses"])
            R[f"pfail_{p}"].append(o_["p_fail"])
            R[f"ttc_ok_{p}"].append(o_["ttc_ok"])
            R[f"lane_ok_{p}"].append(o_["lane_ok"])
            R[f"metres_{p}"].append(o_["metres"])
            R[f"comfort_own_{p}"].append(o_["comfort"] if p in pols else np.ones(32, bool))
        # ---- labels: 4 x 32 paths
        meta = DATA_label_meta(DATA, ds, i)
        lab.prep(n, [meta])
        lab.label_slots(n, [0], [meta], [np.concatenate([outs[p]["poses"] for p in PATHS], 0)])
        got, errs = lab.collect_keys([(n, 0)], timeout=900)
        if errs:
            raise RuntimeError(f"label error {tok}: {list(errs.values())[0]}")
        cs = np.asarray(got[0]["comfort_step"])                                  # (128, 8)
        for q, p in enumerate(PATHS):
            R[f"comfort_lab_{p}"].append(~(cs[32 * q:32 * (q + 1)] > 0.5).any(-1))
        if n % 10 == 0:
            print(f"{n + 1}/{args.n} (skipped {len(skipped)}) {time.time() - t_start:.0f} s  call6 {R['t_call_adapt6'][-1]:.2f} s", flush=True)
    lab.close()
    A = {k: np.asarray(v) for k, v in R.items()}

    def picks(p, comfort):
        sc = MA.pick_scores(torch.as_tensor(A[f"pfail_{p}"]), torch.as_tensor(A[f"metres_{p}"]), torch.as_tensor(A[f"ttc_ok_{p}"]),
                            torch.as_tensor(A[f"lane_ok_{p}"]), torch.as_tensor(comfort).float())
        return MA.pick(sc).numpy()

    pk = {p: picks(p, A[f"comfort_lab_{p}"]) for p in PATHS}
    pk_own = {p: picks(p, A[f"comfort_own_{p}"]) for p in pols}
    rep = dict(run=args.run, step=args.step, n=int(len(A["token"])), skipped_no_originals=skipped, checkpoint=eng.info,
               tokens=list(A["token"]))
    # ref reproduces the eval?
    pm_ref = np.take_along_axis(A["metres_ref"], pk["ref"][:, None], 1)[:, 0]
    rep["ref_vs_eval"] = dict(pick_agree=float((pk["ref"] == A["per_pick"]).mean()),
                              pick_metres_absdiff_max=float(np.abs(pm_ref - A["per_pick_metres"]).max()),
                              min_dist_absdiff_max=float(np.abs(A["ref_min_dist"] - A["per_min_dist"]).max()))
    for p in PATHS[1:]:
        d = np.linalg.norm(A[f"poses_{p}"][..., :2] - A["poses_ref"][..., :2], axis=-1)           # (n, 32, 8)
        dp = np.linalg.norm(np.take_along_axis(A[f"poses_{p}"], pk[p][:, None, None, None], 1)[:, 0, :, :2]
                            - np.take_along_axis(A["poses_ref"], pk["ref"][:, None, None, None], 1)[:, 0, :, :2], axis=-1)
        e = dict(all32_mean_l2_median=float(np.median(d.mean(-1))), all32_mean_l2_p90=float(np.percentile(d.mean(-1), 90)),
                 all32_max_l2=float(d.max()), pfail_absdiff_median=float(np.median(np.abs(A[f"pfail_{p}"] - A["pfail_ref"]))),
                 pfail_absdiff_max=float(np.abs(A[f"pfail_{p}"] - A["pfail_ref"]).max()),
                 pick_agree_labeller_comfort=float((pk[p] == pk["ref"]).mean()),
                 picked_traj_mean_l2_median=float(np.median(dp.mean(-1))), picked_traj_max_l2=float(dp.max()),
                 comfort_lab_share=float(A[f"comfort_lab_{p}"].mean()))
        if p in pk_own:
            e.update(pick_agree_own_comfort=float((pk_own[p] == pk["ref"]).mean()),
                     own_vs_lab_comfort_agree=float((A[f"comfort_own_{p}"] == A[f"comfort_lab_{p}"]).mean()),
                     comfort_own_share=float(A[f"comfort_own_{p}"].mean()),
                     t_call_median_s=float(np.median(A[f"t_call_{p}"])), t_call_max_s=float(np.max(A[f"t_call_{p}"])))
        rep[p] = e
    rep["comfort_lab_share_ref"] = float(A["comfort_lab_ref"].mean())
    rep["inputs"] = dict(image_mad_adapter_vs_train_mean=float(A["img_mad"].mean()),
                         image_mad_adapter_q95_vs_train_mean=float(A["img_mad_6q"].mean()),
                         image_mad_exactD_q95_vs_train_mean=float(A["img_mad_q95"].mean()),
                         cp_meanD_vs_train_maxabs=float(A["cp_diff_meanD"].max()), comfort_history_states=np.unique(A["hist_len"]).tolist(),
                         cp_exactD_vs_train_maxabs=float(A["cp_diff"].max()),
                         ego_last_row_maxabs=float(np.abs(A["ego_adapt"] - A["ego_ref"]).max()),
                         views_ref_share=A["views_ref"].mean(0).round(3).tolist(), views6_share=A["views6"].mean(0).round(3).tolist(),
                         views4_share=A["views4"].mean(0).round(3).tolist())
    rep["seconds"] = round(time.time() - t_start, 1)
    json.dump(rep, open(out / "golden.json", "w"), indent=1)
    np.savez_compressed(out / "golden.npz", **{k: v for k, v in A.items() if k != "token"}, token=np.asarray(A["token"]),
                        **{f"pick_{p}": v for p, v in pk.items()}, **{f"pick_own_{p}": v for p, v in pk_own.items()})
    print(json.dumps(rep, indent=1))


def DATA_label_meta(DATA, ds, i):
    j = int(ds.sc[DATA.NAV]["pack_i"][i])
    m = ds.packs[DATA.NAV].meta[j]
    return dict(ds=DATA.NAV, token=m["token"], mc=f"{DATA.MC_ROOT}/{m['log']}/unknown/{m['token']}/metric_cache.pkl")


if __name__ == "__main__":
    main()

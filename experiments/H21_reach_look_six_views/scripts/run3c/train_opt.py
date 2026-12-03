"""Run 3C v3.3 optimized training + clean resume from any saved pass checkpoint (zero math change vs train.py).
Original train.py is untouched; this script produces bit-compatible weights_step*.pt and resume_step*.pt files
that work directly with part5a/eval_5a.py and part5a/watch.sh.

Optimizations vs train.py:
  1. model/run3c_model_opt.py: FastFootprintLook (8x-16x less projection) + in-place torch.compile on
     reach.looks[0..7], facts, update, neck (1.48x faster Planner+Pool, -26% peak VRAM; clean state_dict keys).
  2. model/aug3c_opt.py: 10-iter FP32 undistort (skip LEAD d==0), cached meshgrids, zero CUDA->CPU syncs (1.88x faster).
  3. Dropped dead 32 partner paths (`P_all[partner, 3]`, leftover from retired v3 loss C) from labeller `send`
     (128 paths instead of 160 -> -25% GPU labeller compute & VRAM).
  4. Removed dead `R = mv(batch["R"])`, enabled DataLoader async `pin_memory`, and fused Adam (`fused=True`).
  5. Clean `--resume-dir` + `--resume-step` support: loads weights_stepSSSSS.pt + resume_stepSSSSS.pt, continues
     PairBatchSampler from `start=resume_step`, preserves cosine LR schedule & exact checkpoint cadence, and writes
     to a new run directory (never overwrites an existing run)."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (
    str(HERE / "model"),
    str(HERE / "data"),
    "{runs}/run3b/v2",
    "{runs}/run3b/v2/model",
    "{runs}/run3b/v2/data",
    "{runs}/run3b/r3b",
    "{runs}/run3b/gpulab",
    "{runs}/run3a-adapted",
    "{data.drivejepa_tree}/navsim_v2",
    "{runs}/enc6v_check",
    "{runs}/views360",
):
    if p not in sys.path:
        sys.path.insert(0, p)

RUNS = Path("{data.paddock_data}/run3c/runs")
OFFSETS = "{data.paddock_data}/run3c/part0b/disc_offsets/offsets.json"
OFFSETS_HAZ = "{data.paddock_data}/run3c/part3_v33/offsets/offsets_haz.json"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--s4", type=int, default=32)
    ap.add_argument("--r0", type=float, default=3.0)
    ap.add_argument("--vmax", type=float, default=18.0)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-mult", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--group", type=int, default=8, help="encoder samples per group (memory)")
    ap.add_argument("--aug-angle", type=float, default=1.0)
    ap.add_argument("--aug-pos", type=float, default=0.05)
    ap.add_argument("--zoom-max", type=float, default=0.10)
    ap.add_argument("--zoom-p", type=float, default=0.5)
    ap.add_argument("--aug-drop", type=float, default=0.1)
    ap.add_argument("--frame-drop", type=float, default=0.05)
    ap.add_argument("--lambda-a", type=float, default=1.0)
    ap.add_argument("--temp-b", type=float, default=0.1)
    ap.add_argument("--alpha-c", type=float, default=0.5, help="v3.1 loss C margin factor (KNOB, must stay <= 1)")
    ap.add_argument("--lambda-c", type=float, default=0.1, help="v3.1 loss C weight = 0.1 x the imitation weight (KNOB)")
    ap.add_argument("--heights", default="0.5,1.5,3,5.5,8,11,14", help="reach pillar heights, m (v3.1)")
    ap.add_argument("--sync-timing", type=int, default=1, help="1 = cuda.synchronize at each phase for the timing breakdown")
    ap.add_argument("--checkpoint-looks", type=int, default=1, help="1 = recompute the looks in backward (memory); 0 = keep them")
    ap.add_argument("--pin-batch", type=int, default=1, help="1 = async DataLoader pin_memory=True")
    ap.add_argument("--save-steps", default="", help="comma list of update counts at which to save the trainable weights")
    ap.add_argument("--save-every", type=int, default=0, help="also save weights (+ optimiser state for a resume) every N updates")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lab-nav", type=int, default=4)
    ap.add_argument("--lab-carla", type=int, default=10)
    ap.add_argument("--compile-blocks", type=int, default=1)
    ap.add_argument("--compile-looks", type=int, default=1, help="1 = in-place torch.compile on reach.looks, facts, update, neck")
    ap.add_argument("--fused-adam", type=int, default=1, help="1 = fused CUDA Adam optimizer")
    ap.add_argument("--gpu-mem-gb", type=float, default=0, help="cap this process's GPU memory (0 = no cap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro", type=int, default=0, help="samples per micro-batch (whole pairs; 0 = whole batch)")
    # Resume options
    ap.add_argument("--resume-dir", default="", help="run directory containing weights_stepSSSSS.pt and resume_stepSSSSS.pt")
    ap.add_argument("--resume-step", type=int, default=0, help="update count SSSSS to resume from (must match both .pt files)")
    return ap.parse_args()


def to_py(x):
    if torch.is_tensor(x):
        return x.item() if x.numel() == 1 else x.tolist()
    if isinstance(x, dict):
        return {k: to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    return x


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(total - warmup, 1))))


def offsets_table(dev):
    off = json.load(open(OFFSETS))
    off_h = json.load(open(OFFSETS_HAZ))
    t = {}
    for ds_name, ds in (("navsim", 0), ("lead", 2)):
        for f in ("hit", "offroad", "left_route", "red", "stop", "wrong_way"):
            v = (off_h[f"{ds_name}|{f}|haz"] if f in ("offroad", "wrong_way") else off[f"{ds_name}|{f}"])["offset"]
            t[(ds, f)] = float(v) if v is not None else 0.0
    return t


def live_targets(got, idx_rows, n_samples):
    keys = ("hit", "offroad", "left_route", "red", "stop", "wrong_way", "comfort", "metres_sofar", "ttc", "cutin_brake", "lane_off")
    n = idx_rows.stop - idx_rows.start
    t = {k: np.zeros((n_samples, n, 8), np.float32) for k in keys}
    t["red_known"] = np.zeros((n_samples, n, 8), bool)
    ok = np.zeros(n_samples, bool)
    raw = [None] * n_samples
    for i in range(n_samples):
        g = got.get(i)
        if g is None:
            continue
        ok[i] = True
        s = {
            k: np.asarray(g[k])[idx_rows]
            for k in ("hit", "offroad", "left_route", "stop", "wrong_way", "red", "metres", "lane_off", "ttc", "cutin_brake", "comfort_step")
        }
        raw[i] = s
        for k in ("hit", "offroad", "left_route", "stop", "wrong_way"):
            t[k][i] = s[k]
        t["red"][i] = s["red"] == 1
        t["red_known"][i] = s["red"] >= 0
        t["comfort"][i] = s["comfort_step"]
        t["metres_sofar"][i] = np.cumsum(s["metres"].astype(np.float64), -1)
        t["ttc"][i] = np.minimum(s["ttc"].astype(np.float32), 4.0)
        t["cutin_brake"][i] = np.minimum(np.nan_to_num(s["cutin_brake"].astype(np.float32)), 8.0)
        t["lane_off"][i] = s["lane_off"]
    return t, ok, raw


def default_pick(pl, tg_all, okr_all, is_nav, expert, MA):
    with torch.no_grad():
        fv4 = pl["facts"][3]
        p_fail = torch.stack([fv4[k][..., -1].float() for k in MA.GATES], -1)
        metres = MA.path_metres(pl["poses"][3].float())
        ttc_ok = (fv4["ttc"].float() >= MA.TTC_OK_S).all(-1)
        lane_ok = (fv4["lane_off"].float() <= MA.LANE_OK_M).all(-1)
        comf_fail = (tg_all["comfort"][:, 96:128] > 0.5).any(-1)
        ok = torch.as_tensor(okr_all, device=metres.device)
        comfort = torch.where(is_nav[:, None] & ok[:, None], (~comf_fail).float(), torch.ones_like(metres))
        sc = MA.pick_scores(p_fail, metres, ttc_ok, lane_ok, comfort)
        k = MA.pick(sc)
        pm = metres.gather(-1, k[:, None])[:, 0]
        pg = MA.gate_product(p_fail).gather(-1, k[:, None])[:, 0]
        em = MA.path_metres(expert.float())
        stop = pm < 3.0
        moving = em >= 5.0
        return dict(
            stop_share=stop.float().mean(),
            stop_while_expert_moves=(stop & moving).float().sum() / moving.float().sum().clamp(min=1),
            n_expert_moving=moving.sum(),
            pick_metres=pm.mean(),
            pick_gate=pg.mean(),
        )


def load_data_module():
    import importlib.util
    if "data3c" in sys.modules:
        return sys.modules["data3c"]
    spec = importlib.util.spec_from_file_location("data3c", str(HERE / "data" / "data.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["data3c"] = mod
    spec.loader.exec_module(mod)
    return mod


def label_metas(ds, descs):
    DATA = load_data_module()
    out = []
    for code, i, jj, _rule, _pid in descs:
        for sc_i in (int(i), int(jj)):
            j = int(ds.sc[code]["pack_i"][sc_i])
            m = ds.packs[code].meta[j]
            if code == DATA.NAV:
                out.append(dict(ds=DATA.NAV, token=m["token"], mc=f"{DATA.MC_ROOT}/{m['log']}/unknown/{m['token']}/metric_cache.pkl"))
            else:
                out.append(dict(ds=DATA.LEAD, token=m["token"], zrel=ds.zrel[m["route"]], frame=int(m["token"].split("#")[1]), shifted=m["shifted"]))
    return out


def slice_batch(b, lo, hi):
    out = {}
    for k, v in b.items():
        if isinstance(v, dict):
            out[k] = {kk: vv[lo:hi] for kk, vv in v.items()}
        elif torch.is_tensor(v) or isinstance(v, list):
            out[k] = v[lo:hi]
        else:
            out[k] = v
    out["partner"] = torch.arange(hi - lo) ^ 1
    return out


def run_chunk(ctx, batch, step, slot0):
    net, lab, args, dev, AUG, L, T3 = (ctx[k] for k in ("net", "lab", "args", "dev", "AUG", "L", "T3"))
    T = {}

    def sync():
        if args.sync_timing:
            torch.cuda.synchronize()

    def mv(x):
        return x.to(dev, non_blocking=True)

    metas, lmetas = batch["meta"], batch["label_meta"]
    Bn = len(metas)
    slots = list(range(slot0, slot0 + Bn))
    is_nav = L.to_dev(np.asarray([m["ds"] == 0 for m in metas]), dev)
    pairs = [(i, i ^ 1) for i in range(0, Bn, 2)]

    t = time.time()
    images = mv(batch["images"])
    images, cp, frame_ok, view_ok, aug_info = AUG.augment(
        images,
        mv(batch["cp"]),
        mv(batch["frame_ok"]),
        mv(batch["view_ok"]),
        ctx["gen_aug"],
        dict(
            angle_deg=args.aug_angle,
            shift_m=args.aug_pos,
            zoom_max=args.zoom_max,
            zoom_p=args.zoom_p,
            drop_p=args.aug_drop,
            frame_drop_p=args.frame_drop,
        ),
    )
    rays = AUG.rays_from_cp(cp)
    slice_ok, slice_partial = AUG.slices(frame_ok, view_ok)
    tokens = net.encoder(AUG.to_clips(images), group=args.group)
    del images
    sync()
    T["encoder"] = time.time() - t

    t = time.time()
    ego_status = mv(batch["ego_status"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, atlas = net.neck(tokens, rays, slice_ok, slice_partial)
        outs = net.agent_decoder(tokens, AUG.cam_centre(cp), rays, slice_ok)
    tgt_det = {k: mv(v) for k, v in batch["det"].items()}
    l_det, det_parts = ctx["det_loss"](
        [{k: (v.float() if torch.is_tensor(v) and k != "feat" else v) for k, v in o.items()} for o in outs],
        tgt_det,
    )
    det_parts.pop("_match", None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pl = net.plan(atlas, cp, slice_ok, ego_status)
    # Only send rounds 1-4 (128 paths). The 32 partner paths from retired v3 loss C were never read (-25% labeller load).
    P_all = torch.stack(pl["poses"], 1).detach().float()  # (B, 4, 32, 8, 3)
    send = P_all.reshape(Bn, 128, 8, 3)
    lab.label_slots(step, slots, lmetas, send.cpu().numpy())
    sync()
    T["plan"] = time.time() - t

    t = time.time()
    pool_paths = mv(batch["pool_paths"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw_pool, fv_pool = net.read_fixed(pool_paths, atlas, cp, slice_ok, pl["ego"])
        aux = net.aux_heads(pl["poses"][-1], pl["tokens_final"])
    Ls = {"det": l_det}
    expert = mv(batch["expert"])
    teachers = mv(batch["teachers"])
    Ls["imitation"], imit_parts, imit_matches = L.imitation(pl["poses"], expert, teachers, batch["n_teach"], batch["expert_clean"])
    pool_tgt = {k: mv(v) for k, v in batch["pool_facts"].items()}
    pool_valid = mv(batch["pool_valid"])
    pool_kind = mv(batch["pool_kind"])
    offs = ctx["offs"]
    offset = {
        f: torch.where(
            is_nav[:, None],
            torch.full_like(pool_valid, offs[(0, f)], dtype=torch.float32),
            torch.full_like(pool_valid, offs[(2, f)], dtype=torch.float32),
        )
        * (pool_kind > 0).float()
        for f in L.HAZ + L.STATE
    }
    w_rule = L.to_dev(np.asarray([m["w_rule"] for m in metas], np.float32), dev)
    Ls.update(L.facts(raw_pool, fv_pool, pool_tgt, pool_valid, w_rule, offset, prefix="pool"))
    la, la_info = L.loss_a(fv_pool, pool_tgt, pool_valid, mv(batch["shared_slots"]), batch["n_shared"], pairs)
    Ls["loss_a"] = la
    sync()
    T["pool_heads"] = time.time() - t

    t = time.time()
    got_k, errs_k = lab.collect_keys([(step, s) for s in slots])
    got = {s - slot0: v for s, v in got_k.items()}
    errs = {s - slot0: v for s, v in errs_k.items()}
    T["label_wait"] = time.time() - t

    t = time.time()
    fsum = {}
    tr_all, okr_all, _ = live_targets(got, slice(0, 128), Bn)
    tg_all = {k: L.to_dev(v, dev) for k, v in tr_all.items()}
    ok_d = L.to_dev(okr_all, dev)[:, None].expand(-1, 32)
    for r in range(4):
        tg = {k: v[:, 32 * r : 32 * (r + 1)] for k, v in tg_all.items()}
        fr = L.facts(pl["facts_raw"][r], pl["facts"][r], tg, ok_d, w_rule, None)
        for k, v in fr.items():
            fsum[k] = fsum.get(k, 0) + v / 4.0
    Ls.update(fsum)
    pick_info = default_pick(pl, tg_all, okr_all, is_nav, expert, L.MA)
    Ls["loss_c"], lc_info = L.loss_c_teacher(
        pl["poses"][3], teachers, imit_matches[3], mv(batch["bad_paths"]), batch["n_bad"], pairs, args.alpha_c
    )
    got4 = {}
    for i, g in got.items():
        if "aux" in g:
            got4[i] = {
                "aux": {k: (np.asarray(v)[96:128] if np.ndim(v) and np.shape(v)[0] in (128, 160) else v) for k, v in g["aux"].items()}
            }
    info = {}
    Ls.update(
        T3.aux_losses(
            dict(
                proposals=pl["poses"][-1],
                pred_agents_states=aux["pred_agents_states"],
                pred_area_logit=aux["pred_area_logit"],
                pred_map_aux=aux["pred_map_aux"],
            ),
            got4,
            metas,
            dev,
            {},
            info,
        )
    )
    T["loss_backward"] = time.time() - t
    info["pick"] = pick_info
    info.update(
        imitation_rounds=imit_parts,
        det_parts={k: (v.detach() if torch.is_tensor(v) else v) for k, v in det_parts.items()},
        loss_a_info=la_info,
        loss_c_info=lc_info,
        aug=aug_info,
    )
    return Ls, info, T, len(errs), int(Bn - len(got))


def load_resume(net, opt, trainable_names, resume_dir, resume_step):
    """Load weights_stepSSSSS.pt and resume_stepSSSSS.pt into net and opt (before compile_heads_inplace)."""
    rdir = Path(resume_dir)
    wf = rdir / f"weights_step{resume_step:05d}.pt"
    rf = rdir / f"resume_step{resume_step:05d}.pt"
    assert wf.is_file(), f"missing weights checkpoint: {wf}"
    assert rf.is_file(), f"missing resume checkpoint: {rf}"
    wobj = torch.load(wf, map_location="cpu", weights_only=False)
    robj = torch.load(rf, map_location="cpu", weights_only=False)
    assert int(wobj["updates"]) == resume_step, f"weights updates {wobj['updates']} != {resume_step}"
    assert int(robj["updates"]) == resume_step, f"resume updates {robj['updates']} != {resume_step}"
    missing, unexpected = net.load_state_dict(wobj["weights"], strict=False)
    missing_trainable = [k for k in missing if k in trainable_names]
    assert not missing_trainable, f"missing trainable keys on resume: {missing_trainable[:10]}"
    assert not unexpected, f"unexpected keys on resume: {unexpected[:10]}"
    opt.load_state_dict(robj["opt"])
    return robj["base_lr"], str(wf), str(rf)


def main():
    args = parse()
    out = RUNS / args.name
    assert not out.exists(), f"never overwrite a run: {out}"
    if bool(args.resume_dir) != bool(args.resume_step):
        raise ValueError("Pass both --resume-dir and --resume-step together (or neither).")
    start_step = int(args.resume_step) if args.resume_dir else 0
    assert start_step < args.steps, f"resume step {start_step} >= total steps {args.steps}"

    out.mkdir(parents=True)
    json.dump(vars(args), open(out / "args.json", "x"), indent=1)

    import service
    t0 = time.time()
    lab = service.GPULabeller(args.lab_nav, args.lab_carla)  # spawned before CUDA
    print(f"labellers ready {time.time() - t0:.0f} s", flush=True)

    dev = torch.device("cuda")
    if args.gpu_mem_gb:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)

    import aug3c_opt as AUG
    import losses3c as L
    import run3c_model_opt as RMO
    import train3 as T3

    DATA = load_data_module()
    from navsim.agents.drive_jepa_perception_based.agent_decoder import AgentLoss

    torch.manual_seed(args.seed)
    cfg = RMO.Cfg(
        r0=args.r0,
        v_max=args.vmax,
        s4=args.s4,
        heads=args.heads,
        heights=tuple(float(x) for x in args.heights.split(",")),
        checkpoint_looks=bool(args.checkpoint_looks),
    )
    net = RMO.build(dev, cfg, with_encoder=True, compile_blocks=bool(args.compile_blocks)).train()
    det_loss = AgentLoss()
    ds = DATA.Run3CData("train")
    sampler = DATA.PairBatchSampler(ds, args.steps, seed=args.seed, start=start_step)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=args.workers,
        collate_fn=DATA.collate,
        prefetch_factor=2,
        persistent_workers=True,
        pin_memory=bool(args.pin_batch),
    )

    lora = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    heads = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    opt = torch.optim.Adam(
        [dict(params=heads, lr=args.lr, name="heads"), dict(params=lora, lr=args.lr * args.lora_mult, name="lora")],
        fused=bool(args.fused_adam),
    )
    base_lr = [g["lr"] for g in opt.param_groups]
    trainable_names = {n for n, p in net.named_parameters() if p.requires_grad}

    resumed_from = None
    if args.resume_dir:
        saved_base_lr, wf, rf = load_resume(net, opt, trainable_names, args.resume_dir, start_step)
        assert len(saved_base_lr) == len(base_lr) and all(
            math.isclose(a, b, rel_tol=1e-6) for a, b in zip(saved_base_lr, base_lr)
        ), f"base_lr mismatch: checkpoint {saved_base_lr} vs args {base_lr}"
        resumed_from = dict(weights=wf, resume=rf, start_step=start_step)
        print(f"RESUMED from step {start_step}: {wf} + {rf}", flush=True)

    # Compile AFTER load_state_dict + opt creation; in-place .compile() keeps clean state_dict keys!
    if args.compile_looks:
        RMO.compile_heads_inplace(net)

    offs = offsets_table(dev)
    W = dict(
        imitation=1.0,
        det=1.0,
        aux_key_ce=1.0,
        aux_key_l1=0.1,
        aux_area=2.0,
        aux_map=1.0,
        loss_a=args.lambda_a,
        loss_c=args.lambda_c,
    )
    for k in L.HAZ + L.STATE + L.NUM:
        W[f"fact_{k}"] = 1.0
        W[f"pool_{k}"] = 1.0

    json.dump(
        dict(
            weights=W,
            cfg=vars(cfg),
            s_of_step=cfg.s_of_step(),
            n_train=len(ds),
            offsets={f"{k[0]}|{k[1]}": v for k, v in offs.items()},
            trainable=dict(heads=sum(p.numel() for p in heads), lora=sum(p.numel() for p in lora)),
            lr=dict(heads=args.lr, lora=args.lr * args.lora_mult),
            pick=dict(m=L.MA.DEFAULT_M, w=L.MA.DEFAULT_W, ruler="best", d_min=5.0, ttc_ok_s=L.MA.TTC_OK_S, lane_ok_m=L.MA.LANE_OK_M),
            aug=dict(
                angle_deg=args.aug_angle,
                pos_m=args.aug_pos,
                zoom_max=args.zoom_max,
                zoom_p=args.zoom_p,
                drop=args.aug_drop,
                frame_drop=args.frame_drop,
            ),
            optimizations=dict(
                compile_looks=bool(args.compile_looks),
                fast_footprint=True,
                fast_aug3c=True,
                labeller_paths=128,
                fused_adam=bool(args.fused_adam),
                async_pin=bool(args.pin_batch),
            ),
            resumed_from=resumed_from,
        ),
        open(out / "setup.json", "x"),
        indent=1,
    )

    gen_aug = torch.Generator(device=dev).manual_seed(args.seed + 1 + start_step)
    logf = open(out / "train_log.jsonl", "a")
    it = iter(dl)
    lab.prep(start_step, label_metas(ds, sampler.batch(start_step)))
    ctx = dict(net=net, lab=lab, args=args, dev=dev, AUG=AUG, L=L, T3=T3, det_loss=det_loss, offs=offs, gen_aug=gen_aug)
    save_at = {int(x) for x in args.save_steps.split(",") if x.strip()}

    def save_weights(k):
        sd = {n: v.detach().cpu() for n, v in net.state_dict().items() if n in trainable_names or not n.startswith("encoder.")}
        torch.save(dict(weights=sd, updates=k, args=vars(args), cfg=vars(cfg)), open(out / f"weights_step{k:05d}.pt", "xb"))

    def save_resume(k):
        torch.save(dict(opt=opt.state_dict(), updates=k, base_lr=base_lr), open(out / f"resume_step{k:05d}.pt", "xb"))

    if start_step == 0 and 0 in save_at:
        save_weights(0)

    for step in range(start_step, args.steps):
        T = {}
        ts = time.time()
        t = time.time()
        batch = next(it)
        T["loader_wait"] = time.time() - t
        Bn = len(batch["meta"])
        if step + 1 < args.steps:
            lab.prep(step + 1, label_metas(ds, sampler.batch(step + 1)))
        for g, f in zip(opt.param_groups, base_lr):
            g["lr"] = f * lr_factor(step, args.steps, args.warmup)
        cs = args.micro if args.micro else Bn
        assert cs % 2 == 0 and Bn % cs == 0
        Lacc, infos, errs_n, miss_n = {}, [], 0, 0
        for c0 in range(0, Bn, cs):
            chunk = slice_batch(batch, c0, c0 + cs)
            Ls, info, Tc, n_err, n_miss = run_chunk(ctx, chunk, step, c0)
            total_c = sum(W[k] * v for k, v in Ls.items()) * (cs / Bn)
            tb = time.time()
            total_c.backward()
            if args.sync_timing:
                torch.cuda.synchronize()
            T["backward"] = T.get("backward", 0.0) + time.time() - tb
            for k, v in Ls.items():
                Lacc[k] = Lacc.get(k, 0.0) + v.detach() * (cs / Bn)
            for k, v in Tc.items():
                T[k] = T.get(k, 0.0) + v
            infos.append(info)
            errs_n += n_err
            miss_n += n_miss
            del Ls, total_c
        t = time.time()
        gnorm = float(torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1e9))
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        T["opt"] = time.time() - t
        T["step"] = time.time() - ts
        Lacc = {k: float(v) for k, v in Lacc.items()}
        infos = to_py(infos)
        tot = sum(W[k] * v for k, v in Lacc.items())
        rec = dict(
            step=step,
            losses=Lacc,
            share={k: (W[k] * v / tot if tot else None) for k, v in Lacc.items()},
            total=tot,
            timing=T,
            label_share=T["label_wait"] / T["step"],
            grad_norm=gnorm,
            chunks=infos,
            label_errors=errs_n,
            label_missing=miss_n,
            gpu_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
            rules=batch["rule"],
            nan=not np.isfinite(tot),
            lr=[g["lr"] for g in opt.param_groups],
            micro=cs,
        )
        logf.write(json.dumps(rec, default=float) + "\n")
        logf.flush()
        print(
            f"step {step} total {tot:.3f} step_s {T['step']:.1f} (load {T['loader_wait']:.1f} enc {T['encoder']:.1f} "
            f"plan {T['plan']:.1f} pool {T['pool_heads']:.1f} wait {T['label_wait']:.1f} loss {T['loss_backward']:.1f} "
            f"bwd {T['backward']:.1f}) mem {rec['gpu_mem_gb']:.1f} GB lab_err {errs_n} nan {rec['nan']}",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()
        if step + 1 in save_at or (args.save_every and (step + 1) % args.save_every == 0) or (args.save_every and step + 1 == args.steps):
            save_weights(step + 1)
            if args.save_every:
                save_resume(step + 1)
        if not np.isfinite(tot):
            (out / "STOPPED").write_text(f"non-finite total loss at step {step}\n")
            break
    else:
        (out / "SMOKE_DONE").write_text(str(args.steps))
    lab.close()


if __name__ == "__main__":
    main()

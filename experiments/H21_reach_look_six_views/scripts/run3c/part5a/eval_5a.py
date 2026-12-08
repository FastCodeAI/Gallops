"""Run 3C v3.3 Part 5a held-out evaluation (run3c/CLAUDE.md "5a. During the run", items 1-7, plus Navvrat's 26 Nov additions in
tests/results/HISTORY.md: aux_key_l1 on the expert path's key agents, the pick's stop share where the expert stops, step time and
the projected finish). Numbers only, each with its n; no thresholds beyond the spec's (the KNOBS below are reported with their value).

    python eval_5a.py RUN STEP [--n-nav 1008 --n-lead 1008 --micro 16 --gpu-mem-gb 16 --lab-nav 3 --lab-carla 6]
-> {data.paddock_data}/run3c/part5a/RUN/stepSSSSS/ (new dir; results.json + per_sample.npz, opened 'x'; never overwritten)

Samples (KNOB n): N_NAV held-out NAVSIM scenes (the 51 held-out logs) and N_LEAD held-out LEAD scenes (the 416 held-out routes), evenly
spaced over run3c/index/scenes_heldout_{ds}.npz (np.linspace(0, n - 1, N).round(), Run 3B's eval_v2 rule over the same lists = Run 3B's
Run3BData order), the same draw at every step. Eval mode, no augmentation (aug3c.augment with every jitter 0: fills missing frames
only), no calibration offset (test form) unless stated. Pool per scene = Run 3B's look-alike draw only (cap 64, seeded per scene; no
shared anchors: a single scene has no partner), stored labels.
Live labels (run3b/gpulab service, the trainer's labeller) for 129 paths per scene: rows 0-127 = the planner's rounds 1-4 (32 each),
row 128 = the expert path.

Items (per dataset):
 1 losses     train_log.jsonl rows with step in [S - 200, S) (S = 0: the first 10 rows): median step time, mean of each loss and of
              its share of the total.
 2 facts      pairwise: within-scene pairwise accuracy per fact per round on the planner's 32 (Run 3B eval_v2.pairwise: per scene
              with both classes, share of (yes, no) pairs ordered right, ties 0.5, mean over scenes). Hazards (6 gates): label = yes at
              some step (by 4 s; red: paths with the colour known at all 8 steps), prediction = P(by 4 s). Numbers: per-path summary
              (closeness: min over steps, true capped 4 s; cut-in braking: max, capped 8; lane offset: max |offset|), pairs with
              different true summaries, ordered right = prediction in the same order (ties 0.5). Also on the pool (round-4 read,
              stored labels). Reliability per fact and step: round-4 planner paths (live labels), pool rows (stored labels) in the
              test form (no offset) and in the draw form (+ the trainer's per-fact calibration offset on the hazard logits, as
              trained); 10 equal bins of P(by t) vs the 'by step t' label: n, mean prediction, observed rate; per step ECE (n-weighted
              |mean prediction - rate|), mean prediction, base rate. Numbers: per step mean prediction, mean truth, mean abs error.
 3 pick       train.py default_pick on round 4 (same code; checked against it per micro-batch): pick = argmax of maths.pick_scores
              (default m, w, ruler A d_min 5 m, no veto). True score of each of the 32 = the same formula on the TRUE facts (gate
              P = yes at some step, red == 1; TTC ok = true closeness >= 1.0 s at every step; lane ok = |true offset| <= 0.5 m at every
              step, NaN = not ok; same metres and comfort) = the v3.3 teachers' rule. Pick's true score vs best of 32 (gap); share
              true top (>= best - 1e-9). Stops: pick metres (maths.path_metres) < 3 m in 4 s; expert moves = expert path_metres >= 5 m;
              expert stops = expert < 3 m; band = 3-5 m. Stop share overall, where the expert moves, where it stops, in the band.
 4 refinement predicted hit = P(hit by 4 s) >= 0.5 (KNOB), per slot (slot j of round 1 = slot j of round 4): of round-1 predicted
              hits, the share predicted clean by round 4 ('gone'); of the gone, (a) the share truly clean at round 4 and (b) among
              those truly hitting at round 1, the share truly clean at round 4.
 5 proposals  round 4: nearest proposal's distance to the expert (mean over the 8 waypoints of the x-y distance); spread of the 32
              (mean pairwise, same measure) -- Run 3B eval_v2's definitions.
 6 agents     the agent decoder's last layer, Run 3B eval_v2's rule by import (agent-decoder/common.py match: conf >= 0.5, same
              class, 2 m; part_c_eval rings 0-10/10-20/20-32/32-46 m and directions front/beside/behind/left/right). Truth: NAVSIM
              navtrain agents (held-out cache), LEAD lead_inputs_v2 boxes 'as Bench2Drive' and 'camera-visible'.
 7 loss C     train_log (same window as 1): loss C share of the total; share of scenes where it is active; share active and > 0.
              Held-out: nearest-proposal distance, spread, share of the 32 clean under the live labeller (5 gates = the v3.1
              expert-clean rule: hit, off road, red == 1, stop, left route; and 6 gates = + wrong way), next to this run's step 0
              (part5a/RUN/step00000/results.json) and Run 3B at the same step (runs_v2/run3b_v2b_19nov/eval_stepSSSSSS_*.json,
              'decoded agents' pass: min_dist, spread; Run 3B's eval has no clean share).
 8 aux_key_l1 the aux key-agent head (Run 3A Scorer.pred_col_agent on each round-4 proposal's tokens, max over its 8 waypoint
              tokens, as Scorer.forward in training mode; the eval-mode forward skips it). L1 = sum |pred - target| over the valid
              (key_valid) corner coordinates / their count, pooled over the samples (= T3.aux_losses' value for a batch).
              current = each round-4 proposal vs its own key agents (labels rows 96-127); fixed A = the proposal nearest the expert
              vs the EXPERT path's key agents (row 128); fixed B = all 32 proposals vs the expert path's key agents. Valid cells per
              path: current (mean over the 32) vs the expert path. Also the trainer's logged aux_key_l1 (window of item 1).
 9 finish     median step time over the latest 200 logged steps x the steps left -> finish time (IST), and over item 1's window;
              GPU utilisation and memory by user (nvidia-smi + ps), this run's trainer marked."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

RUN3C = Path("{runs}/run3c")
for p in (str(RUN3C / "model"), str(RUN3C / "data"), "{runs}/run3b/v2", "{runs}/run3b/v2/model",
          "{runs}/run3b/v2/data", "{runs}/run3b/r3b", "{runs}/run3b/gpulab",
          "{runs}/run3a-adapted", "{data.drivejepa_tree}/navsim_v2",
          "{runs}/enc6v_check", "{runs}/views360"):
    if p not in sys.path:
        sys.path.insert(0, p)
RUNS = Path("{data.paddock_data}/run3c/runs")
OUT_ROOT = Path("{data.paddock_data}/run3c/part5a")
RUN3B_RUN = Path("{data.paddock_data}/run3b/runs_v2/run3b_v2b_19nov")
EVAL_V2 = Path("{runs}/run3b/v2/eval/eval_v2.py")
TOTAL_STEPS = 23506
HIT_PRED_THR = 0.5          # KNOB item 4: a predicted hit = P(hit by 4 s) >= 0.5
STOP_M, MOVE_M = 3.0, 5.0   # spec: pick < 3 m over 4 s stops; expert >= 5 m moves (5b-fit); expert < 3 m stops (Navvrat, same 3 m)
NB = 10                     # reliability bins
DSN = ("navsim", "lead")
CLEAN5 = ("hit", "offroad", "red", "stop", "left_route")


def load_by_path(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Single(torch.utils.data.Dataset):
    """one held-out scene per item: Run3CData._base + its look-alike pool (no shared anchors) + teachers."""

    def __init__(self, ds, items):
        self.ds, self.items = ds, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        DATA = sys.modules["data3c"]
        code, i = self.items[k]
        j, m, o, s, group = self.ds._base(code, i)
        rng = np.random.default_rng([DATA.SEED_DRAW, 5, int(code), int(i)])
        s.update(self.ds._pool(code, j, o, np.zeros(0, np.int64), np.zeros(0, np.int64), rng))
        s["teachers"], s["n_teach"] = self.ds._teachers(code, i)
        s.pop("det", None)
        s["meta"] = dict(ds=int(code), token=m["token"], group=group, scene_i=int(i), shifted=bool(m.get("shifted", False)),
                         route=(group if code == DATA.LEAD else None), log=(m.get("log") if code == DATA.NAV else None), k=int(k))
        return s


def collate(S):
    st = lambda key: torch.stack([s[key] for s in S])  # noqa: E731
    out = {k: st(k) for k in ("images", "frame_ok", "view_ok", "cp", "rays", "ego_status", "expert", "pool_paths", "pool_valid",
                              "pool_kind")}
    out["pool_facts"] = {k: torch.stack([s["pool_facts"][k] for s in S]) for k in S[0]["pool_facts"]}
    out["label_meta"] = [s["label_meta"] for s in S]
    out["meta"] = [s["meta"] for s in S]
    return out


def label_meta(ds, code, i):
    DATA = sys.modules["data3c"]
    j = int(ds.sc[code]["pack_i"][i])
    m = ds.packs[code].meta[j]
    if code == DATA.NAV:
        return dict(ds=DATA.NAV, token=m["token"], mc=f"{DATA.MC_ROOT}/{m['log']}/unknown/{m['token']}/metric_cache.pkl")
    return dict(ds=DATA.LEAD, token=m["token"], zrel=ds.zrel[m["route"]], frame=int(m["token"].split("#")[1]), shifted=m["shifted"])


def stats(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return dict(mean=float(x.mean()), p50=float(np.median(x)), p90=float(np.percentile(x, 90)), n=int(len(x)))


def pairwise_bin(lab, pred, grp):
    """Run 3B eval_v2.pairwise: lab bool, pred, grp -> (mean over scenes with contrast, scenes, pairs)."""
    accs, npairs = [], 0
    order = np.argsort(grp, kind="stable")
    lab, pred, grp = lab[order], pred[order], grp[order]
    cuts = np.flatnonzero(np.diff(grp)) + 1
    for l, p in zip(np.split(lab, cuts), np.split(pred, cuts)):
        pos, neg = p[l], p[~l]
        if len(pos) == 0 or len(neg) == 0:
            continue
        cmp = (pos[:, None] > neg[None]).astype(float) + 0.5 * (pos[:, None] == neg[None])
        accs.append(cmp.mean())
        npairs += cmp.size
    return dict(acc=(float(np.mean(accs)) if accs else None), scenes=len(accs), pairs=int(npairs))


def pairwise_num(true, pred, grp):
    """numbers: pairs (i, j) in a scene with true_i > true_j; right when pred_i > pred_j (ties 0.5); mean over scenes with pairs."""
    accs, npairs = [], 0
    order = np.argsort(grp, kind="stable")
    true, pred, grp = true[order], pred[order], grp[order]
    cuts = np.flatnonzero(np.diff(grp)) + 1
    for t, p in zip(np.split(true, cuts), np.split(pred, cuts)):
        ok = np.isfinite(t) & np.isfinite(p)
        t, p = t[ok], p[ok]
        m = t[:, None] > t[None]
        if not m.any():
            continue
        cmp = (p[:, None] > p[None]).astype(float) + 0.5 * (p[:, None] == p[None])
        accs.append(cmp[m].mean())
        npairs += int(m.sum())
    return dict(acc=(float(np.mean(accs)) if accs else None), scenes=len(accs), pairs=int(npairs))


class Reliab:
    """hazard reliability accumulators: (set, ds, fact, step, bin) n / sum pred / sum label; numbers (set, ds, fact, step)."""

    def __init__(self, sets, facts, nums):
        self.sets, self.facts, self.nums = sets, facts, nums
        sh = (len(sets), 2, len(facts), 8, NB)
        self.n, self.sp, self.sl = np.zeros(sh), np.zeros(sh), np.zeros(sh)
        shn = (len(sets), 2, len(nums), 8)
        self.nn, self.np_, self.nt, self.ne = np.zeros(shn), np.zeros(shn), np.zeros(shn), np.zeros(shn)

    def add_haz(self, s, d, f, p, y, m):
        """p, y, m: (N, 8) prediction P(by t), label by t, mask."""
        si, fi = self.sets.index(s), self.facts.index(f)
        b = np.clip((p * NB).astype(np.int64), 0, NB - 1)
        for t in range(8):
            mm = m[:, t]
            np.add.at(self.n[si, d, fi, t], b[mm, t], 1.0)
            np.add.at(self.sp[si, d, fi, t], b[mm, t], p[mm, t])
            np.add.at(self.sl[si, d, fi, t], b[mm, t], y[mm, t])

    def add_num(self, s, d, f, p, y, m):
        si, fi = self.sets.index(s), self.nums.index(f)
        mf = m.astype(np.float64)
        ok = np.isfinite(y) & np.isfinite(p)
        mf = mf * ok
        y0, p0 = np.where(ok, y, 0.0), np.where(ok, p, 0.0)
        self.nn[si, d, fi] += mf.sum(0)
        self.np_[si, d, fi] += (p0 * mf).sum(0)
        self.nt[si, d, fi] += (y0 * mf).sum(0)
        self.ne[si, d, fi] += (np.abs(p0 - y0) * mf).sum(0)

    def out(self):
        res = {}
        for si, s in enumerate(self.sets):
            for d in range(2):
                for fi, f in enumerate(self.facts):
                    steps = []
                    for t in range(8):
                        n, sp, sl = self.n[si, d, fi, t], self.sp[si, d, fi, t], self.sl[si, d, fi, t]
                        N = n.sum()
                        if N == 0:
                            steps.append(dict(n=0))
                            continue
                        mp = np.divide(sp, n, out=np.full(NB, np.nan), where=n > 0)
                        rt = np.divide(sl, n, out=np.full(NB, np.nan), where=n > 0)
                        ece = float(np.nansum(n * np.abs(mp - rt)) / N)
                        steps.append(dict(n=int(N), mean_pred=float(sp.sum() / N), base_rate=float(sl.sum() / N), ece=ece,
                                          bins=dict(n=n.astype(int).tolist(), mean_pred=[None if np.isnan(v) else round(float(v), 5) for v in mp],
                                                    rate=[None if np.isnan(v) else round(float(v), 5) for v in rt])))
                    if any(st["n"] for st in steps):
                        res[f"{s} | {DSN[d]} | {f}"] = steps
                for fi, f in enumerate(self.nums):
                    nn = self.nn[si, d, fi]
                    if nn.sum() == 0:
                        continue
                    res[f"{s} | {DSN[d]} | {f}"] = [dict(n=int(nn[t]), mean_pred=float(self.np_[si, d, fi, t] / nn[t]),
                                                         mean_true=float(self.nt[si, d, fi, t] / nn[t]),
                                                         mean_abs_err=float(self.ne[si, d, fi, t] / nn[t])) if nn[t] else dict(n=0)
                                                    for t in range(8)]
        return res


def log_window(run_dir, S):
    rows = [json.loads(l) for l in open(run_dir / "train_log.jsonl")]
    win = [r for r in rows if S - 200 <= r["step"] < S] if S > 0 else [r for r in rows if r["step"] < 10]
    return rows, win


def summarise_log(win, label):
    if not win:
        return dict(window=label, n_steps=0)
    keys = list(win[0]["losses"].keys())
    ch = [c for r in win for c in r["chunks"]]
    return dict(window=label, n_steps=len(win), first_step=win[0]["step"], last_step=win[-1]["step"],
                step_time_median_s=float(np.median([r["timing"]["step"] for r in win])),
                total_mean=float(np.mean([r["total"] for r in win])),
                losses={k: dict(mean=float(np.mean([r["losses"][k] for r in win])),
                                share_mean=float(np.mean([(r["share"][k] or 0.0) for r in win]))) for k in keys},
                loss_c=dict(share_of_total_mean=float(np.mean([(r["share"].get("loss_c") or 0.0) for r in win])),
                            active_share_mean=float(np.mean([c["loss_c_info"]["loss_c_active"] for c in ch])),
                            active_and_positive_share_mean=float(np.mean([c["loss_c_info"]["loss_c_positive"] for c in ch])),
                            n_microbatches=len(ch)),
                pick_trainlog=dict(stop_share_mean=float(np.mean([c["pick"]["stop_share"] for c in ch])),
                                   stop_while_expert_moves_mean=float(np.mean([c["pick"]["stop_while_expert_moves"] for c in ch]))),
                label_errors=int(sum(r["label_errors"] for r in win)), nan_steps=int(sum(bool(r["nan"]) for r in win)))


def gpu_load(run):
    out = {}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30).stdout.strip().split(",")
        out.update(util_pct=float(q[0]), mem_used_gb=float(q[1]) / 1024, mem_total_gb=float(q[2]) / 1024)
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        ps = subprocess.run(["ps", "-eo", "pid=,pgid=,user=,args="], capture_output=True, text=True, timeout=30).stdout.splitlines()
        info = {}
        for l in ps:
            parts = l.split(None, 3)
            if len(parts) >= 3:
                info[int(parts[0])] = (int(parts[1]), parts[2], parts[3] if len(parts) > 3 else "")
        trainer_pg = {pg for pid, (pg, u, a) in info.items() if f"train.py --name {run}" in a}
        by_user, ours = {}, 0.0
        for l in apps:
            pid, mem = (x.strip() for x in l.split(","))
            pid, mem = int(pid), float(mem) / 1024
            pg, user, _ = info.get(pid, (None, "?", ""))
            if pg in trainer_pg:
                ours += mem
            elif pid == os.getpid() or pg == os.getpgid(0):
                user = user + " (this eval)"
            by_user[user] = by_user.get(user, 0.0) + mem
        out.update(mem_by_user_gb={k: round(v, 2) for k, v in sorted(by_user.items(), key=lambda kv: -kv[1])},
                   this_run_trainer_gb=round(ours, 2), n_processes=len(apps))
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("step", type=int)
    ap.add_argument("--n-nav", type=int, default=1008)
    ap.add_argument("--n-lead", type=int, default=1008)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu-mem-gb", type=float, default=16.0)
    ap.add_argument("--lab-nav", type=int, default=3)
    ap.add_argument("--lab-carla", type=int, default=6)
    ap.add_argument("--lab-mem-gb", type=float, default=3.0)
    ap.add_argument("--tag", default="", help="suffix of the output dir (a dry run: _dry)")
    ap.add_argument("--step0-from", default="", help="item 7's step-0 baseline from this run's part5a/step00000 (default: RUN itself; "
                    "used when RUN's weights_step00000.pt is byte-identical to that run's)")
    args = ap.parse_args()
    t_start = time.time()
    run_dir = RUNS / args.run
    S = args.step
    wpath = run_dir / f"weights_step{S:05d}.pt"
    assert wpath.exists(), wpath
    out_dir = OUT_ROOT / args.run / f"step{S:05d}{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)                                  # never overwrite a result
    import service
    lab = service.GPULabeller(args.lab_nav, args.lab_carla, mem_gb=args.lab_mem_gb)   # spawned before CUDA
    print(f"labellers ready {time.time() - t_start:.0f} s", flush=True)
    DATA = load_by_path("data3c", RUN3C / "data" / "data.py")
    TR = load_by_path("train3c", RUN3C / "train.py")
    EV = load_by_path("r3b_eval_v2", EVAL_V2)
    import aug3c as AUG
    import losses3c as L
    import run3c_model as RM
    MA = L.MA
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    ck = torch.load(wpath, map_location="cpu", weights_only=False)
    c0 = ck["cfg"]
    cfg = RM.Cfg(r0=c0["r0"], v_max=c0["v_max"], s4=c0["s4"], heads=c0["heads"], heights=tuple(c0["heights"]), checkpoint_looks=False)
    net = RM.build(dev, cfg, with_encoder=True).eval()
    miss, unexp = net.load_state_dict(ck["weights"], strict=False)
    bad_miss = [k for k in miss if not k.startswith("encoder.")]
    assert not unexp and not bad_miss, (unexp[:5], bad_miss[:5])
    offs = TR.offsets_table(dev)
    ds = DATA.Run3CData("heldout")
    n_sc = {c: len(ds.sc[c]["pack_i"]) for c in (DATA.NAV, DATA.LEAD)}
    sel = {DATA.NAV: np.linspace(0, n_sc[DATA.NAV] - 1, min(args.n_nav, n_sc[DATA.NAV])).round().astype(int),
           DATA.LEAD: np.linspace(0, n_sc[DATA.LEAD] - 1, min(args.n_lead, n_sc[DATA.LEAD])).round().astype(int)}
    # interleave: each micro-batch half NAVSIM, half LEAD (both labeller pools busy)
    half = args.micro // 2
    items = []
    nv, ld = list(sel[DATA.NAV]), list(sel[DATA.LEAD])
    while nv or ld:
        items += [(DATA.NAV, int(i)) for i in nv[:half]] + [(DATA.LEAD, int(i)) for i in ld[:half]]
        nv, ld = nv[half:], ld[half:]
    batches = [list(range(b, min(b + args.micro, len(items)))) for b in range(0, len(items), args.micro)]
    lmetas = [label_meta(ds, c, i) for c, i in items]
    single = Single(ds, items)
    dl = torch.utils.data.DataLoader(single, batch_sampler=batches, num_workers=args.workers, collate_fn=collate, prefetch_factor=2)
    AHEAD = 3
    for b in range(min(AHEAD, len(batches))):
        lab.prep(b, [lmetas[k] for k in batches[b]])
    gen = torch.Generator(device=dev).manual_seed(0)
    zero_aug = dict(angle_deg=0, shift_m=0, zoom_max=0, zoom_p=0, drop_p=0, frame_drop_p=0)
    G = MA.GATES
    HZ = L.HAZ
    NUMS = L.NUM
    REL = Reliab(("planner round 4", "pool test form", "pool draw form (+offset)"), HZ, NUMS)
    PW = {}                       # (ds, set, fact) -> list of (lab/true, pred, grp)
    tally = {"NAVSIM": EV.new_tally(), "LEAD as Bench2Drive": EV.new_tally(), "LEAD camera-visible": EV.new_tally()}
    nav_truth, lead_truth = EV.NavsimTruth(), EV.LeadTruth()
    per = {k: [] for k in ("ds", "scene_i", "k", "ok", "pick", "pick_true", "best_true", "pick_metres", "expert_metres", "min_dist",
                           "spread", "clean5", "clean6", "aux_cur_sum", "aux_cur_cnt", "aux_A_sum", "aux_A_cnt", "aux_B_sum", "aux_B_cnt",
                           "nearest", "true_scores")}
    ref_acc = dict(r1_pred_hit=np.zeros(2), gone=np.zeros(2), gone_true_clean_r4=np.zeros(2), gone_true_hit_r1=np.zeros(2),
                   gone_true_hit_r1_clean_r4=np.zeros(2))
    check_default_pick = []
    label_errors, err_text = 0, []
    t0 = time.time()
    peak = 0.0
    for bi, batch in enumerate(dl):
        if bi + AHEAD < len(batches):
            lab.prep(bi + AHEAD, [lmetas[k] for k in batches[bi + AHEAD]])
        Bn = len(batch["meta"])
        g = lambda x: x.to(dev, non_blocking=True)  # noqa: E731
        is_nav_np = np.asarray([m["ds"] == DATA.NAV for m in batch["meta"]])
        is_nav = torch.as_tensor(is_nav_np, device=dev)
        dsi = np.where(is_nav_np, 0, 1)
        expert = g(batch["expert"]).float()
        with torch.no_grad():
            images, cp, frame_ok, view_ok, _ = AUG.augment(g(batch["images"]), g(batch["cp"]), g(batch["frame_ok"]), g(batch["view_ok"]),
                                                           gen, zero_aug)
            rays = AUG.rays_from_cp(cp)
            slice_ok, slice_partial = AUG.slices(frame_ok, view_ok)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = net.encoder(AUG.to_clips(images), group=8)
                del images
                _, atlas = net.neck(tokens, rays, slice_ok, slice_partial)
                outs = net.agent_decoder(tokens, AUG.cam_centre(cp), rays, slice_ok)
                pl = net.plan(atlas, cp, slice_ok, g(batch["ego_status"]))
            P_all = torch.stack(pl["poses"], 1).float()                                     # (B, 4, 32, 8, 3)
            send = torch.cat([P_all.reshape(Bn, 128, 8, 3), expert[:, None]], 1)              # rounds 1-4 + the expert
            lab.label_slots(bi, list(range(Bn)), [lmetas[k] for k in batches[bi]], send.cpu().numpy())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw_pool, fv_pool = net.read_fixed(g(batch["pool_paths"]), atlas, cp, slice_ok, pl["ego"])
                pf = pl["tokens_final"].reshape(Bn, 32, 8, -1).amax(-2)
                ast = net.scorer_aux.pred_col_agent(pf).float().reshape(Bn, 32, 8, -1, 2, 9)   # Scorer.forward, training branch
            del tokens, atlas
            # draw-form pool facts: + the trainer's per-fact offset on the hazard logits (pool rows)
            raw_off = {}
            for k in HZ:
                o_ = torch.where(is_nav[:, None], torch.full(raw_pool[k].shape[:2], offs[(0, k)], device=dev),
                                 torch.full(raw_pool[k].shape[:2], offs[(2, k)], device=dev))
                raw_off[k] = raw_pool[k].float() + o_[..., None]
            fv_pool_off = {k: MA.cumulative_from_hazard(torch.sigmoid(raw_off[k])) for k in HZ}
            peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 30)
        # ---- labels
        got, errs = lab.collect_keys([(bi, s) for s in range(Bn)], timeout=900)
        label_errors += len(errs)
        for kk, e_ in list(errs.items())[:max(0, 3 - len(err_text))]:
            err_text.append(f"{batch['meta'][kk]['token']}: {str(e_)[-600:]}")
        tr_all, okr_all, raw_lab = TR.live_targets(got, slice(0, 129), Bn)
        tg_all = {k: L.to_dev(v, dev) for k, v in tr_all.items()}
        ok = np.asarray(okr_all, bool)
        # ---- item 3: default pick (train.py's own, aggregated) + the same code per sample
        ref = TR.default_pick(pl, tg_all, okr_all, is_nav, expert, MA)
        with torch.no_grad():
            fv4 = pl["facts"][3]
            p_fail = torch.stack([fv4[k][..., -1].float() for k in G], -1)
            poses4 = pl["poses"][3].float()
            metres = MA.path_metres(poses4)
            ttc_ok = (fv4["ttc"].float() >= MA.TTC_OK_S).all(-1)
            lane_ok = (fv4["lane_off"].float() <= MA.LANE_OK_M).all(-1)
            comf_fail = (tg_all["comfort"][:, 96:128] > 0.5).any(-1)
            okd = torch.as_tensor(okr_all, device=dev)
            comfort = torch.where(is_nav[:, None] & okd[:, None], (~comf_fail).float(), torch.ones_like(metres))
            sc = MA.pick_scores(p_fail, metres, ttc_ok, lane_ok, comfort)
            kpick = MA.pick(sc)
            pm = metres.gather(-1, kpick[:, None])[:, 0]
            em = MA.path_metres(expert)
            check_default_pick.append(abs(float(ref["stop_share"]) - float((pm < 3.0).float().mean())) + abs(float(ref["pick_metres"]) - float(pm.mean())))
            # true score of the 32 (round 4): the same formula on the true facts
            t4 = {k: v[:, 96:128] for k, v in tg_all.items()}
            pf_true = torch.stack([L.by_t(t4[k])[..., -1] for k in G], -1)
            ttc_ok_t = (t4["ttc"] >= MA.TTC_OK_S).all(-1)
            lane_ok_t = (t4["lane_off"].abs() <= MA.LANE_OK_M).all(-1)                       # NaN -> not ok
            true_sc = MA.pick_scores(pf_true, metres, ttc_ok_t, lane_ok_t, comfort)
            best = true_sc.amax(-1)
            ptrue = true_sc.gather(-1, kpick[:, None])[:, 0]
            # item 5 / 7
            d = torch.linalg.norm(poses4[:, :, :, :2] - expert[:, None, :, :2], dim=-1).mean(-1)          # (B, 32)
            min_d, nearest = d.min(-1)
            pd = torch.linalg.norm(poses4[:, :, None, :, :2] - poses4[:, None, :, :, :2], dim=-1).mean(-1)
            iu = torch.triu_indices(32, 32, 1, device=dev)
            spread = pd[:, iu[0], iu[1]].mean(-1)
            fail5 = torch.zeros_like(metres, dtype=torch.bool)
            for k in CLEAN5:
                fail5 |= L.by_t(t4[k])[..., -1] > 0.5
            fail6 = fail5 | (L.by_t(t4["wrong_way"])[..., -1] > 0.5)
            clean5, clean6 = (~fail5).float().mean(-1), (~fail6).float().mean(-1)
        # ---- item 8: aux_key_l1 current / fixed A / fixed B
        aux_c = np.zeros((Bn, 2))
        aux_A = np.zeros((Bn, 2))
        aux_B = np.zeros((Bn, 2))
        with torch.no_grad():
            for i in range(Bn):
                if i not in got or "aux" not in got[i]:
                    aux_c[i] = aux_A[i] = aux_B[i] = np.nan
                    continue
                A_ = got[i]["aux"]
                kc = torch.as_tensor(np.asarray(A_["key_corners"]), device=dev).float()          # (129, 40, 2, 4, 2)
                kv = torch.as_tensor(np.asarray(A_["key_valid"]), device=dev).float()            # (129, 40, 2)
                pst = ast[i, ..., :-1].reshape(32, 40, 2, 4, 2)
                cur_t, cur_v = kc[96:128], kv[96:128]
                aux_c[i] = [float(((pst - cur_t).abs() * cur_v[..., None, None]).sum()), float(cur_v.sum() * 8)]
                ex_t, ex_v = kc[128], kv[128]
                n_ = int(nearest[i])
                aux_A[i] = [float(((pst[n_] - ex_t).abs() * ex_v[..., None, None]).sum()), float(ex_v.sum() * 8)]
                aux_B[i] = [float(((pst - ex_t[None]).abs() * ex_v[None, ..., None, None]).sum()), float(ex_v.sum() * 8 * 32)]
        # ---- item 2: facts (pairwise per round, reliability), item 4 refinement
        npy = lambda x: x.detach().float().cpu().numpy()  # noqa: E731
        tgn = {k: v for k, v in tr_all.items()}
        pool_t = {k: npy(v) for k, v in batch["pool_facts"].items()}
        pool_rows = (batch["pool_valid"].numpy().astype(bool) & (batch["pool_kind"].numpy() > 0))
        fvp = {k: npy(v) for k, v in fv_pool.items()}
        fvpo = {k: npy(v) for k, v in fv_pool_off.items()}
        fr = [{k: npy(v) for k, v in pl["facts"][r].items()} for r in range(4)]
        for i in range(Bn):
            d_ = int(dsi[i])
            gid = int(batch["meta"][i]["k"])
            if ok[i]:
                for r in range(4):
                    rows = slice(32 * r, 32 * (r + 1))
                    for k in HZ:
                        y = L.by_t(torch.as_tensor(tgn[k][i, rows])).numpy()
                        keep = tgn["red_known"][i, rows].all(-1) if k == "red" else np.ones(32, bool)
                        PW.setdefault((d_, f"planner round {r + 1}", k), []).append((y[keep, -1] > 0.5, fr[r][k][i, keep, -1],
                                                                                    np.full(int(keep.sum()), gid)))
                        if r == 3:
                            m = tgn["red_known"][i, rows] if k == "red" else np.ones((32, 8), bool)
                            REL.add_haz("planner round 4", d_, k, fr[r][k][i], y, m)
                    tt = {"ttc": tgn["ttc"][i, rows].min(-1), "cutin_brake": tgn["cutin_brake"][i, rows].max(-1),
                          "lane_off": np.abs(tgn["lane_off"][i, rows]).max(-1)}
                    pp = {"ttc": fr[r]["ttc"][i].min(-1), "cutin_brake": fr[r]["cutin_brake"][i].max(-1), "lane_off": fr[r]["lane_off"][i].max(-1)}
                    for k in NUMS:
                        PW.setdefault((d_, f"planner round {r + 1}", k), []).append((tt[k], pp[k], np.full(32, gid)))
                        if r == 3:
                            yv = np.abs(tgn[k][i, rows]) if k == "lane_off" else tgn[k][i, rows]
                            REL.add_num("planner round 4", d_, k, fr[r][k][i], yv, np.ones((32, 8), bool))
                # refinement
                p1, p4 = fr[0]["hit"][i, :, -1], fr[3]["hit"][i, :, -1]
                h1 = tgn["hit"][i, 0:32].max(-1) > 0.5
                h4 = tgn["hit"][i, 96:128].max(-1) > 0.5
                ph1 = p1 >= HIT_PRED_THR
                gone = ph1 & (p4 < HIT_PRED_THR)
                ref_acc["r1_pred_hit"][d_] += ph1.sum()
                ref_acc["gone"][d_] += gone.sum()
                ref_acc["gone_true_clean_r4"][d_] += (gone & ~h4).sum()
                ref_acc["gone_true_hit_r1"][d_] += (gone & h1).sum()
                ref_acc["gone_true_hit_r1_clean_r4"][d_] += (gone & h1 & ~h4).sum()
            # pool (stored labels): pairwise (round-4 read, test form) + reliability test / draw form
            pr = pool_rows[i]
            if pr.any():
                for k in HZ:
                    y = L.by_t(torch.as_tensor(pool_t[k][i][pr])).numpy()
                    m = pool_t["red_known"][i][pr].astype(bool) if k == "red" else np.ones_like(y, bool)
                    keep = m.all(-1) if k == "red" else np.ones(len(y), bool)
                    PW.setdefault((d_, "pool", k), []).append((y[keep, -1] > 0.5, fvp[k][i][pr][keep, -1], np.full(int(keep.sum()), gid)))
                    REL.add_haz("pool test form", d_, k, fvp[k][i][pr], y, m)
                    REL.add_haz("pool draw form (+offset)", d_, k, fvpo[k][i][pr], y, m)
                for k in NUMS:
                    yv = pool_t[k][i][pr]
                    yv = np.abs(yv) if k == "lane_off" else yv
                    tsum = {"ttc": yv.min(-1), "cutin_brake": yv.max(-1), "lane_off": yv.max(-1)}[k]
                    psum = {"ttc": fvp[k][i][pr].min(-1), "cutin_brake": fvp[k][i][pr].max(-1), "lane_off": fvp[k][i][pr].max(-1)}[k]
                    PW.setdefault((d_, "pool", k), []).append((tsum, psum, np.full(len(yv), gid)))
                    REL.add_num("pool test form", d_, k, fvp[k][i][pr], yv, np.ones_like(yv, bool))
        # ---- item 6: agents (decoder's last layer)
        conf, cls, xy = EV.decode_slots(outs[-1])
        for i in range(Bn):
            m = batch["meta"][i]
            if m["ds"] == DATA.NAV:
                gxy, gcls = nav_truth(m["token"], m.get("log"))
                EV.score_agents(tally["NAVSIM"], conf[i], cls[i], xy[i], gxy, gcls)
            else:
                gxy, gcls, base, vis = lead_truth(m["token"], m["shifted"], m.get("route"))
                ex = ["", "shifted" if m["shifted"] else "normal"]
                EV.score_agents(tally["LEAD as Bench2Drive"], conf[i], cls[i], xy[i], gxy[base], gcls[base], extra=ex)
                EV.score_agents(tally["LEAD camera-visible"], conf[i], cls[i], xy[i], gxy[vis], gcls[vis], extra=ex)
        # ---- per sample
        ts_np = npy(true_sc)
        for i in range(Bn):
            m = batch["meta"][i]
            per["ds"].append(int(dsi[i]))
            per["scene_i"].append(int(m["scene_i"]))
            per["k"].append(int(m["k"]))
            per["ok"].append(bool(ok[i]))
            per["pick"].append(int(kpick[i]))
            per["pick_true"].append(float(ptrue[i]) if ok[i] else np.nan)
            per["best_true"].append(float(best[i]) if ok[i] else np.nan)
            per["true_scores"].append(ts_np[i] if ok[i] else np.full(32, np.nan, np.float32))
            per["pick_metres"].append(float(pm[i]))
            per["expert_metres"].append(float(em[i]))
            per["min_dist"].append(float(min_d[i]))
            per["spread"].append(float(spread[i]))
            per["clean5"].append(float(clean5[i]) if ok[i] else np.nan)
            per["clean6"].append(float(clean6[i]) if ok[i] else np.nan)
            per["nearest"].append(int(nearest[i]))
            for nm, a in (("aux_cur", aux_c), ("aux_A", aux_A), ("aux_B", aux_B)):
                per[f"{nm}_sum"].append(float(a[i, 0]))
                per[f"{nm}_cnt"].append(float(a[i, 1]))
        if (bi + 1) % 10 == 0 or bi + 1 == len(batches):
            print(f"batch {bi + 1}/{len(batches)} {(time.time() - t0) / 60:.1f} min, label errors {label_errors}, peak {peak:.1f} GB", flush=True)
    lab.close()
    eval_seconds = time.time() - t0
    # ================================================================== summary
    P = {k: np.asarray(v) for k, v in per.items()}
    res = dict(spec="run3c/CLAUDE.md Part 5a items 1-7 + HISTORY.md 26 Nov 19:50 additions (module doc = definitions)",
               code=str(Path(__file__).resolve()), run=args.run, step=S, weights=str(wpath), updates_in_ckpt=int(ck.get("updates", -1)),
               knobs=dict(n_nav=int(len(sel[DATA.NAV])), n_lead=int(len(sel[DATA.LEAD])), heldout_lists=dict(navsim=n_sc[DATA.NAV], lead=n_sc[DATA.LEAD]),
                          sample_rule="np.linspace(0, n - 1, N).round() over index/scenes_heldout_{ds}.npz", micro=args.micro,
                          pool="look-alike draw only, cap 64, rng [SEED_DRAW, 5, ds, scene]", hit_pred_thr=HIT_PRED_THR,
                          stop_m=STOP_M, expert_moves_m=MOVE_M, expert_stops_m=STOP_M, reliability_bins=NB,
                          pick=dict(m=MA.DEFAULT_M, w=MA.DEFAULT_W, ruler="A best-safe", d_min=5.0, veto=None, ttc_ok_s=MA.TTC_OK_S,
                                    lane_ok_m=MA.LANE_OK_M)),
               label_errors=label_errors, label_error_examples=err_text,
               check_default_pick_max_abs_diff=float(max(check_default_pick) if check_default_pick else 0.0))
    # 1 + 7 (train log)
    rows, win = log_window(run_dir, S)
    res["item1_trainlog"] = summarise_log(win, f"steps [{S - 200}, {S})" if S > 0 else "first 10 logged steps (step 0 has none before it)")
    # 2
    pw = {}
    for (d_, s_, k), lst in sorted(PW.items()):
        a = np.concatenate([x[0] for x in lst])
        b_ = np.concatenate([x[1] for x in lst])
        c = np.concatenate([x[2] for x in lst])
        r_ = pairwise_bin(a.astype(bool), b_, c) if k in HZ else pairwise_num(a.astype(np.float64), b_.astype(np.float64), c)
        r_["n_paths"] = int(len(a))
        if k in HZ:
            r_["base_rate"] = float(a.mean()) if len(a) else None
        pw[f"{DSN[d_]} | {s_} | {k}"] = r_
    res["item2_pairwise"] = pw
    res["item2_reliability"] = REL.out()
    # 3
    pick = {}
    for d_ in range(2):
        m_ = (P["ds"] == d_)
        mo = m_ & P["ok"]
        stop = P["pick_metres"] < STOP_M
        moves = P["expert_metres"] >= MOVE_M
        estops = P["expert_metres"] < STOP_M
        band = ~moves & ~estops

        def share(mask):
            return dict(share=(float(stop[mask].mean()) if mask.sum() else None), n=int(mask.sum()))
        pick[DSN[d_]] = dict(
            true_score_of_pick=stats(P["pick_true"][mo]), best_of_32=stats(P["best_true"][mo]),
            gap_to_best_of_32=stats(P["best_true"][mo] - P["pick_true"][mo]),
            share_true_top=float((P["pick_true"][mo] >= P["best_true"][mo] - 1e-9).mean()) if mo.sum() else None, n_labelled=int(mo.sum()),
            stop_share_all=share(m_), stop_share_expert_moves=share(m_ & moves), stop_share_expert_stops=share(m_ & estops),
            stop_share_expert_3_to_5m=share(m_ & band), pick_metres=stats(P["pick_metres"][m_]), expert_metres=stats(P["expert_metres"][m_]))
    res["item3_pick"] = pick
    # 4
    res["item4_refinement"] = {DSN[d_]: dict(
        round1_predicted_hits=int(ref_acc["r1_pred_hit"][d_]), gone_by_round4=int(ref_acc["gone"][d_]),
        share_gone=(float(ref_acc["gone"][d_] / ref_acc["r1_pred_hit"][d_]) if ref_acc["r1_pred_hit"][d_] else None),
        of_gone_share_true_clean_round4=(float(ref_acc["gone_true_clean_r4"][d_] / ref_acc["gone"][d_]) if ref_acc["gone"][d_] else None),
        of_gone_true_hit_round1=int(ref_acc["gone_true_hit_r1"][d_]),
        of_those_share_true_clean_round4=(float(ref_acc["gone_true_hit_r1_clean_r4"][d_] / ref_acc["gone_true_hit_r1"][d_])
                                          if ref_acc["gone_true_hit_r1"][d_] else None)) for d_ in range(2)}
    # 5
    res["item5_proposals"] = {DSN[d_]: dict(min_dist_to_expert=stats(P["min_dist"][P["ds"] == d_]), spread_of_32=stats(P["spread"][P["ds"] == d_]))
                              for d_ in range(2)}
    # 6
    res["item6_agents"] = {k: v.out() for k, v in tally.items()}
    # 7
    s0 = None
    p0 = OUT_ROOT / (args.step0_from or args.run) / "step00000" / "results.json"
    if S != 0 and p0.exists():
        z = json.load(open(p0))
        s0 = dict(file=str(p0), item7_heldout=z.get("item7_loss_c_watch", {}).get("heldout"),
                  trainlog=z.get("item1_trainlog", {}).get("loss_c"))
    r3b = None
    cand = sorted(RUN3B_RUN.glob(f"eval_step{S:06d}_*.json"))
    if cand:
        z = json.load(open(cand[0]))
        pz = z["planner"].get("decoded agents", {})
        r3b = dict(file=str(cand[0]), passes="decoded agents", navsim=pz.get("NAVSIM"), lead=pz.get("LEAD"), clean_share="not in Run 3B's eval")
    held = {DSN[d_]: dict(min_dist_to_expert=stats(P["min_dist"][P["ds"] == d_]), spread_of_32=stats(P["spread"][P["ds"] == d_]),
                          share_of_32_clean_5_gates=stats(P["clean5"][(P["ds"] == d_) & P["ok"]]),
                          share_of_32_clean_6_gates=stats(P["clean6"][(P["ds"] == d_) & P["ok"]])) for d_ in range(2)}
    res["item7_loss_c_watch"] = dict(trainlog=res["item1_trainlog"].get("loss_c"), heldout=held,
                                     this_run_step0=s0 if S != 0 else "this is step 0", run3b_same_step=r3b or f"no Run 3B eval at step {S}")
    # 8
    aux = {}
    for d_ in range(2):
        m_ = (P["ds"] == d_) & np.isfinite(P["aux_cur_cnt"])
        out8 = dict(n_samples=int(m_.sum()))
        for nm, lab_ in (("aux_cur", "current (own key agents)"), ("aux_A", "fixed A (nearest proposal vs expert's key agents)"),
                         ("aux_B", "fixed B (all 32 vs expert's key agents)")):
            sm, cn = P[f"{nm}_sum"][m_].sum(), P[f"{nm}_cnt"][m_].sum()
            out8[lab_] = dict(l1=(float(sm / cn) if cn else None), valid_coords=int(cn),
                              samples_with_valid=int((P[f"{nm}_cnt"][m_] > 0).sum()))
        out8["valid_cells_per_path"] = dict(current_mean_over_32=stats(P["aux_cur_cnt"][m_] / 8 / 32),
                                            expert_path=stats(P["aux_A_cnt"][m_] / 8),
                                            share_samples_expert_no_valid=(float((P["aux_A_cnt"][m_] == 0).mean()) if m_.sum() else None))
        aux[DSN[d_]] = out8
    mall = np.isfinite(P["aux_cur_cnt"])
    aux["both"] = {nm: (float(P[f"{nm}_sum"][mall].sum() / P[f"{nm}_cnt"][mall].sum()) if P[f"{nm}_cnt"][mall].sum() else None)
                   for nm in ("aux_cur", "aux_A", "aux_B")}
    aux["trainlog_aux_key_l1"] = res["item1_trainlog"].get("losses", {}).get("aux_key_l1")
    res["item8_aux_key_l1"] = aux
    # 9
    rows_all, _ = log_window(run_dir, S)
    last = rows_all[-200:]
    med = float(np.median([r["timing"]["step"] for r in last])) if last else None
    done = rows_all[-1]["step"] + 1 if rows_all else 0
    now = datetime.now()
    fin = (now + timedelta(seconds=med * (TOTAL_STEPS - done))) if med else None
    res["item9_finish"] = dict(
        logged_steps=done, total_steps=TOTAL_STEPS, latest200_median_step_s=med,
        projected_finish_ist=(fin.strftime("%Y-%m-%d %H:%M") if fin else None), days_left=(med * (TOTAL_STEPS - done) / 86400 if med else None),
        window_median_step_s=res["item1_trainlog"].get("step_time_median_s"), now_ist=now.strftime("%Y-%m-%d %H:%M"),
        gpu=gpu_load(args.run), log_mtime=datetime.fromtimestamp(os.path.getmtime(run_dir / "train_log.jsonl")).strftime("%Y-%m-%d %H:%M"))
    res["eval_seconds"] = eval_seconds
    res["total_seconds"] = time.time() - t_start
    res["peak_gpu_gb_model_process"] = peak
    json.dump(res, open(out_dir / "results.json", "x"), indent=1, default=float)
    np.savez_compressed(open(out_dir / "per_sample.npz", "xb"), **{k: np.asarray(v) for k, v in P.items()})
    # ---- short print
    print(f"== {args.run} step {S}: n NAVSIM {len(sel[DATA.NAV])}, LEAD {len(sel[DATA.LEAD])}; label errors {label_errors}; "
          f"eval {eval_seconds / 60:.1f} min, peak {peak:.1f} GB; default-pick check {res['check_default_pick_max_abs_diff']:.2e}")
    w = res["item1_trainlog"]
    print(f"1 {w['window']}: step {w.get('step_time_median_s')} s, total {w.get('total_mean')}")
    for d_ in DSN:
        pk = pick[d_]
        print(f"3 {d_}: pick true {pk['true_score_of_pick'].get('mean')} best {pk['best_of_32'].get('mean')} top {pk['share_true_top']} | "
              f"stop all {pk['stop_share_all']} moves {pk['stop_share_expert_moves']} stops {pk['stop_share_expert_stops']} band {pk['stop_share_expert_3_to_5m']}")
        print(f"4 {d_}: {res['item4_refinement'][d_]}")
        print(f"5/7 {d_}: min_dist p50 {held[d_]['min_dist_to_expert'].get('p50')} spread p50 {held[d_]['spread_of_32'].get('p50')} "
              f"clean5 {held[d_]['share_of_32_clean_5_gates'].get('mean')} clean6 {held[d_]['share_of_32_clean_6_gates'].get('mean')}")
        print(f"8 {d_}: " + ", ".join(f"{k.split(' ')[0]} {k.split(' ')[1] if ' ' in k else ''} {v['l1']}" for k, v in aux[d_].items()
                                       if isinstance(v, dict) and "l1" in v))
        for k in HZ:
            print(f"2 {d_} {k}: " + " ".join(f"r{r}={pw.get(f'{d_} | planner round {r} | {k}', {}).get('acc')}" for r in (1, 2, 3, 4))
                  + f" pool={pw.get(f'{d_} | pool | {k}', {}).get('acc')}")
    print(f"6 NAVSIM all {res['item6_agents']['NAVSIM'].get('all')}")
    print(f"9 {res['item9_finish']}")


if __name__ == "__main__":
    main()

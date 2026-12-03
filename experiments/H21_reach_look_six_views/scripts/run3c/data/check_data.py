"""Run 3C data self-checks (contract run3c/CONTRACT.md). Writes {data.paddock_data}/run3c/index/check_data.json.
  1 one training batch (step 0): shapes per contract
  2 partners: same dataset + command, |d speed| <= 0.5, |d yaw rate| <= 0.05, different group; batch order / partner = i ^ 1
  3 shared_slots: the same anchor order in both partners
  4 rule pairs: >= 1 shared-anchor pair with Delta y != 0 on the rule fact inside the drawn shared rows
  5 pool_y = the source arrays (NAVSIM EPDMS, LEAD target) on 50 random samples; pool rows' anchors = pack anchor_pool
  6 teachers = the d_min 1.0 file rows (anchors) and = anchors of the file's pack rows
  7 images: frame order (NAVSIM: slot F0 frame k = Phase 1 F0 path k; LEAD: frame k = strip member k, frames f-6..f) and the fill rule
    on NAVSIM samples with missing L1 / R1; LEAD shifted records' cam2ego (cams 1 2 3 5) vs the one rig
  8 loader speed: pairs per second per dataset in one process, and samples per second through a DataLoader with 8 workers, 20 batches
usage: check_data.py [n_batches_speed]"""
import json
import pickle
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "{runs}/run3c/data")
import data as D  # noqa: E402

OUT = "{data.paddock_data}/run3c/index/check_data.json"


def nz_pairs(d):
    if len(d) < 2:
        return 0
    code = ((d.astype(np.int32) + 1) * (3 ** np.arange(d.shape[1]))).sum(1)
    _, c = np.unique(code, return_counts=True)
    return len(d) * (len(d) - 1) // 2 - int((c * (c - 1) // 2).sum())


def main():
    res = {}
    t0 = time.time()
    ds = D.Run3CData("train")
    sam = D.PairBatchSampler(ds, steps=10 ** 6, seed=0)
    res["init_s"] = round(time.time() - t0, 1)
    res["weights"] = {str(c): dict(f=list(w["f"]), w_rule_p10_50_90=np.percentile(w["w_rule"][w["q"] > 0], [10, 50, 90]).round(4).tolist(),
                                   rule_scenes=dict(light=int((w["r_light"] > 0).sum()), stop=int((w["r_stop"] > 0).sum())))
                      for c, w in sam.w.items()}
    descs = sam.batch(0)
    t = time.time()
    batch = D.collate([ds[d] for d in descs])
    res["batch0_load_s"] = round(time.time() - t, 1)
    # 1 shapes
    shp = {k: list(v.shape) for k, v in batch.items() if torch.is_tensor(v)}
    shp["pool_facts"] = {k: list(v.shape) for k, v in batch["pool_facts"].items()}
    shp["det"] = {k: list(v.shape) for k, v in batch["det"].items()}
    want = dict(images=[64, 6, 4, 3, 256, 512], frame_ok=[64, 6, 4], view_ok=[64, 6], cp=[64, 6, 29], rays=[64, 6, 512, 3],
                ego_status=[64, 4, 11], expert=[64, 8, 3], R=[64, 8], teachers=[64, 4, 8, 3], pool_paths=[64, 129, 8, 3],
                pool_valid=[64, 129], pool_anchor=[64, 129], pool_kind=[64, 129], pool_y=[64, 129], shared_slots=[64, 64])
    res["1_shapes"] = dict(shapes=shp, contract_mismatch={k: (shp.get(k), v) for k, v in want.items() if shp.get(k) != v},
                           ds_order=batch["ds"].tolist(), rules=batch["rule"])
    # 2 partners
    bad = []
    for i in range(0, 64, 2):
        a, b = batch["meta"][i], batch["meta"][i + 1]
        sc = ds.sc[a["ds"]]
        x, y = a["scene_i"], b["scene_i"]
        ok = (a["ds"] == b["ds"] and sc["cmd"][x] == sc["cmd"][y] and abs(sc["speed"][x] - sc["speed"][y]) <= 0.5
              and abs(sc["yaw"][x] - sc["yaw"][y]) <= 0.05 and sc["group"][x] != sc["group"][y] and a["group"] != b["group"]
              and a["pair_id"] == b["pair_id"])
        if not ok:
            bad.append((i, a["token"], b["token"]))
    res["2_partners"] = dict(pairs=32, bad=bad, partner_is_i_xor_1=bool((batch["partner"] == torch.arange(64) ^ 1).all()))
    # 3 shared order, 4 rule pairs
    s_bad, rule_rows = [], []
    for i in range(0, 64, 2):
        sl = batch["shared_slots"][i]
        n = int(batch["n_shared"][i])
        a1 = batch["pool_anchor"][i][sl[:n].long()]
        a2 = batch["pool_anchor"][i + 1][batch["shared_slots"][i + 1][:n].long()]
        if int(batch["n_shared"][i + 1]) != n or not torch.equal(a1, a2) or not bool((a1[1:] > a1[:-1]).all()):
            s_bad.append(i)
        rule = batch["rule"][i]
        if rule:
            f = batch["pool_facts"]
            rows1, rows2 = sl[:n].long(), batch["shared_slots"][i + 1][:n].long()
            if rule == "light":
                kn = (f["red_known"][i][rows1].bool().all(1) & f["red_known"][i + 1][rows2].bool().all(1)).numpy()
                d = (f["red"][i][rows1] - f["red"][i + 1][rows2]).numpy()[kn]
            else:
                d = (f["stop"][i][rows1] - f["stop"][i + 1][rows2]).numpy()
            rule_rows.append(dict(i=i, rule=rule, n_shared=n, nonzero_pairs=nz_pairs(np.round(d).astype(np.int8)), info=batch["meta"][i]["shared"]))
    res["3_shared_order_bad"] = s_bad
    res["3_n_shared_p10_50_90"] = np.percentile(batch["n_shared"].numpy(), [10, 50, 90]).tolist()
    res["4_rule_pairs"] = rule_rows
    # 5 pool_y and anchors, 6 teachers
    rng = np.random.default_rng(1)
    y_bad, a_bad, t_bad, t_pack_bad, checked = 0, 0, 0, 0, 0
    tz = {c: np.load(D.TEACH.format(ds=n)) for n, c in (("navsim", D.NAV), ("lead", D.LEAD))}
    for _ in range(25):
        code = int(rng.choice([D.NAV, D.LEAD]))
        q = sam.q[code]
        i = int(rng.choice(len(q), p=q))
        c = sam.cands[code](i)
        desc = (code, i, int(rng.choice(c)), "", 10 ** 7 + checked)
        pair = ds[desc]
        for side, s in enumerate(pair):
            checked += 1
            j = s["meta"]["pack_i"]
            o = ds.packs[code].blob(j)
            y_all, off = ds.y[code]
            rows = s["pool_rows"]
            n = 1 + len(rows)
            y_bad += int(not np.array_equal(s["pool_y"][:n].numpy(), y_all[off[j] + np.r_[0, rows]]))
            a_bad += int(not np.array_equal(s["pool_anchor"][1:n].numpy(), o["anchor_pool"][rows - 1].astype(np.int32)))
            si = s["meta"]["scene_i"]
            z = tz[code]
            key = s["meta"]["token"]
            hit = np.where(z["token"] == key)[0]
            if code == D.LEAD:
                hit = hit[z["shifted"][hit] == s["meta"]["shifted"]]
            r = hit[0]
            nt = int(z["n"][r])
            anch = ds.a8 if code == D.NAV else ds.a9
            t_bad += int(s["n_teach"] != nt or not np.allclose(s["teachers"][:nt].numpy(), anch[z["anchors"][r][:nt].astype(np.int64)]))
            prow = z["rows"][r][:nt].astype(np.int64)
            t_pack_bad += int(not np.array_equal(o["anchor_pool"][prow - 1].astype(np.int64), z["anchors"][r][:nt].astype(np.int64)))
    res["5_pool_y"] = dict(samples=checked, y_mismatch=y_bad, anchor_mismatch=a_bad)
    res["6_teachers"] = dict(samples=checked, mismatch_vs_file_anchors=t_bad, file_rows_vs_anchors_mismatch=t_pack_bad)
    # 7 images
    lr = pickle.load(open(f"{D.IDX}/nav_lr.pkl", "rb"))
    tok_part = [t for t, v in lr.items() if 0 < v[2].sum() < 8]
    tok_none = [t for t, v in lr.items() if v[2].sum() == 0]
    pos = {str(t): k for k, t in enumerate(ds.sc[D.NAV]["token"])}
    img_checks = []
    for tok in [t for t in tok_part if t in pos][:3] + [t for t in tok_none if t in pos][:2]:
        i = pos[tok]
        j, m, o, s, g = ds._base(D.NAV, i)
        r = ds.p1.row(int(ds.p1_k[i]))
        im3 = cv2.imread(f"{D.P1_IMG}/{r['images'][1][3]}")[:, :, ::-1].transpose(2, 0, 1)
        im0 = cv2.imread(f"{D.P1_IMG}/{r['images'][1][0]}")[:, :, ::-1].transpose(2, 0, 1)
        fok = s["frame_ok"].numpy()
        ex = lr[tok][2]
        fill_ok = True
        for v, sl in enumerate((4, 5)):
            if not fok[sl].any():
                fill_ok &= bool((s["images"][sl] == 0).all()) and not bool(s["view_ok"][sl]) and float(s["cp"][sl, 28]) == 0.0
                continue
            pres = np.where(fok[sl])[0]
            for t in range(4):
                if not fok[sl, t]:
                    d = np.abs(pres - t) * 2 - (pres > t)
                    fill_ok &= bool(torch.equal(s["images"][sl, t], s["images"][sl, pres[np.argmin(d)]]))
        img_checks.append(dict(token=tok, frame_ok_l1r1=fok[4:].astype(int).tolist(), exists=ex.astype(int).tolist(),
                               f0_frame3_is_t=bool(np.array_equal(s["images"][1, 3].numpy(), im3)),
                               f0_frame0_is_t_minus_1_5=bool(np.array_equal(s["images"][1, 0].numpy(), im0)), fill_rule_ok=fill_ok))
    # LEAD frame order + rig vs records
    lead_checks = []
    sys.path.insert(0, "{runs}/enc6v_check")
    import enc6v as E
    rig = json.loads(str(np.load(f"{D.IDX}/lead_rig.npz")["rig"]))
    c2e = {k: E.lead_cam(rig[k])["cam2ego"] for k in rig}
    rig_err, n_sh = [], 0
    for i in list(rng.choice(len(ds.sc[D.LEAD]["pack_i"]), 60, replace=False)):
        j = int(ds.sc[D.LEAD]["pack_i"][i])
        m = ds.packs[D.LEAD].meta[j]
        r = ds._route(m["v2_file"])[m["v2_i"]]
        n_sh += int(r["shifted"])
        for k_i, cam in enumerate(("1", "2", "3", "5")):
            rig_err.append(float(np.abs(np.asarray(r["cam2ego"][k_i], np.float64) - c2e[cam]).max()))
        if len(lead_checks) < 2:
            jj, mm, oo, s, g = ds._base(D.LEAD, int(i))
            zf = ds._zip(r["images"]["archive"])
            st = cv2.imdecode(np.frombuffer(zf.read(r["images"]["members"][3]), np.uint8), cv2.IMREAD_COLOR)
            f0 = cv2.resize(st[:, 384:768], (512, 256), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].transpose(2, 0, 1)
            lead_checks.append(dict(token=m["token"], frames=[int(x) for x in r["images"]["frames"]],
                                    f0_frame3_is_member3=bool(np.array_equal(s["images"][1, 3].numpy(), f0)), frame_ok_all=bool(s["frame_ok"].all())))
    res["7_images"] = dict(navsim=img_checks, lead=lead_checks, lead_rig_vs_record_cam2ego_max=max(rig_err), lead_records_checked=60,
                           lead_shifted_in_check=n_sh)
    # 8 speed
    sp = {}
    for code, name in ((D.NAV, "navsim"), (D.LEAD, "lead")):
        q = sam.q[code]
        r2 = np.random.default_rng(5)
        t = time.time()
        for k in range(12):
            i = int(r2.choice(len(q), p=q))
            ds[(code, i, int(r2.choice(sam.cands[code](i))), "", 2 * 10 ** 7 + k)]
        sp[name] = dict(pairs_per_s_one_process=round(12 / (time.time() - t), 2))
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    sam2 = D.PairBatchSampler(ds, steps=nb + 2, seed=3)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sam2, num_workers=8, collate_fn=D.collate, prefetch_factor=2)
    it = iter(dl)
    next(it); next(it)
    t = time.time()
    k = 0
    for _ in it:
        k += 1
    dt = time.time() - t
    sp["dataloader_8_workers"] = dict(batches=k, seconds=round(dt, 1), samples_per_s=round(64 * k / dt, 1), s_per_batch=round(dt / k, 2))
    res["8_speed"] = sp
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "1_shapes"}, indent=1, default=str)[:6000])
    print("SHAPES", json.dumps(res["1_shapes"]["contract_mismatch"]), res["1_shapes"]["shapes"]["pool_facts"], res["1_shapes"]["shapes"]["det"])
    print("CHECK_DATA_DONE", flush=True)


if __name__ == "__main__":
    main()

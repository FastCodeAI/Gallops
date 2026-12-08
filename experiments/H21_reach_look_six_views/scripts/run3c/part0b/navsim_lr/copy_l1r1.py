"""Run 3C Part 0b item 6: NAVSIM CAM_L1 / CAM_R1 images for every navtrain sample's 1.5 s history (held-out logs included),
at Phase 1's size, on local disk. Phase 1's 4-camera copy (paddock-data/phase1-images) is not touched.

Pass 1 (local only): the openscene navtrain log pickles (phase0a-labels/openscene_navtrain_logs, as Phase 1's
count_images_navsim.py) -> for every navtrain token, log frames i-3 .. i, the CAM_L1 / CAM_R1 data_path; one listing per
(log, camera) of the local navtrain_current split 1 and of Naren's NAS copy -> source per image (local preferred) or missing.
Pass 2: Phase 1's rule exactly (phase1-data/resize_images_navsim.py convert): crop round(H * 28 / 1080) rows top and bottom,
cv2.resize to 512 x 256 INTER_LINEAR, JPEG q95 (BGR in, as decoded) -> OUT/<data_path>, written as .tmp then renamed; an
existing output is skipped, never overwritten (resumable). One NAS job, W processes sharded by log.
   $PY copy_l1r1.py <workers>"""
import collections
import gzip
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import yaml

cv2.setNumThreads(1)
D = "{data.paddock_data}/phase0a-labels"
NAS = "{data.nas}/naren/navsim/sensor_blobs/trainval"
LOCAL1 = "{data.home}/navsim-current1/current_split_1"
OUT = "{data.paddock_data}/navsim-l1r1/navsim"
RES = "{data.paddock_data}/run3c/part0b/navsim_lr"
CAMS = ("CAM_L1", "CAM_R1")
HIST = 4
QUALITY = 95


def crop_rows(h):
    return int(round(h * 28 / 1080))


def convert(buf):
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    c = crop_rows(img.shape[0])
    small = cv2.resize(img[c:img.shape[0] - c], (512, 256), interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    assert ok
    return enc.tobytes(), img.shape


def pass1():
    jobs_p = f"{RES}/jobs.json.gz"
    if os.path.exists(jobs_p):
        return json.load(gzip.open(jobs_p, "rt"))
    cfg = yaml.safe_load(open(f"{D}/scene_filter_naren/navtrain.yaml"))
    tokens = set(cfg["tokens"])
    need, listing = {}, {}
    per_sample_missing = collections.Counter()
    n_samples = 0
    t0 = time.time()

    def where(rel):
        d, name = os.path.dirname(rel), os.path.basename(rel)
        if d not in listing:
            got = {}
            for tag, root in (("local", LOCAL1), ("nas", NAS)):
                try:
                    got[tag] = set(os.listdir(f"{root}/{d}"))
                except FileNotFoundError:
                    got[tag] = set()
            listing[d] = got
        g = listing[d]
        return "local" if name in g["local"] else "nas" if name in g["nas"] else None

    logs = sorted(cfg["log_names"])
    for li, lg in enumerate(logs):
        frames = pickle.load(open(f"{D}/openscene_navtrain_logs/{lg}.pkl", "rb"))
        for i, f in enumerate(frames):
            if f["token"] not in tokens:
                continue
            n_samples += 1
            miss = 0
            for j in range(i - HIST + 1, i + 1):
                for cam in CAMS:
                    rel = frames[j]["cams"][cam]["data_path"]
                    if rel not in need:
                        need[rel] = where(rel)
                    miss += need[rel] is None
            per_sample_missing[miss] += 1
        if li % 100 == 0:
            print(f"pass1 {li}/{len(logs)} logs, {n_samples} samples, {len(need)} images, {time.time() - t0:.0f}s", flush=True)
    src = collections.Counter(str(v) for v in need.values())
    out = dict(samples=n_samples, logs=len(logs), cams=CAMS, unique_images=len(need), by_source=dict(src),
               samples_by_missing_images=dict(sorted(per_sample_missing.items())),
               missing_examples=sorted(k for k, v in need.items() if v is None)[:100],
               jobs=[(k, v) for k, v in sorted(need.items()) if v is not None], seconds=round(time.time() - t0))
    os.makedirs(RES, exist_ok=True)
    with gzip.open(jobs_p, "wt") as fh:
        json.dump(out, fh)
    print("PASS1_DONE", json.dumps({k: v for k, v in out.items() if k not in ("jobs", "missing_examples")}), flush=True)
    return out


def do_log(args):
    log, items = args
    n_new = n_skip = nbytes = 0
    errors, shapes = [], {}
    for rel, src in items:
        dst = f"{OUT}/{rel}"
        if os.path.exists(dst):
            n_skip += 1
            continue
        try:
            buf = open(f'{LOCAL1 if src == "local" else NAS}/{rel}', "rb").read()
            enc, shp = convert(buf)
            shapes[str(shp)] = shapes.get(str(shp), 0) + 1
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst + ".tmp", "wb") as fh:
                fh.write(enc)
            os.replace(dst + ".tmp", dst)
            n_new += 1
            nbytes += len(enc)
        except Exception as e:  # noqa: BLE001
            errors.append((rel, repr(e)))
    return log, n_new, n_skip, nbytes, errors, shapes


def main():
    W = int(sys.argv[1])
    p1 = pass1()
    by_log = {}
    for rel, src in p1["jobs"]:
        by_log.setdefault(rel.split("/")[0], []).append((rel, src))
    print(f"pass2 {len(p1['jobs'])} images in {len(by_log)} logs -> {OUT}, {W} workers", flush=True)
    t0 = time.time()
    tot = dict(new=0, skip=0, bytes=0)
    errors, shapes = [], {}
    with Pool(W) as pool:
        for i, (log, n_new, n_skip, nb, err, shp) in enumerate(pool.imap_unordered(do_log, sorted(by_log.items()))):
            tot["new"] += n_new
            tot["skip"] += n_skip
            tot["bytes"] += nb
            errors += err
            for k, v in shp.items():
                shapes[k] = shapes.get(k, 0) + v
            if i % 20 == 0 or err:
                el = time.time() - t0
                print(f'{time.strftime("%H:%M:%S")} {i + 1}/{len(by_log)} logs, new {tot["new"]} skipped {tot["skip"]} '
                      f'errors {len(errors)}, {tot["bytes"] / 1e9:.2f} GB written, {tot["new"] / max(el, 1):.0f} img/s', flush=True)
                for e in err[:5]:
                    print("ERROR", e, flush=True)
    res = dict(samples=p1["samples"], unique_images=p1["unique_images"], by_source=p1["by_source"],
               samples_by_missing_images=p1["samples_by_missing_images"], missing_examples=p1["missing_examples"],
               written=tot["new"], skipped_existing=tot["skip"], errors=len(errors), error_list=errors[:200],
               gb_written=round(tot["bytes"] / 1e9, 2), source_shapes=shapes, seconds=round(time.time() - t0), out=OUT,
               rule="crop round(H*28/1080) rows top+bottom, cv2.resize 512x256 INTER_LINEAR, JPEG q95 (Phase 1's)")
    p = f"{RES}/copy_result.json"
    assert not os.path.exists(p), "never overwrite"
    json.dump(res, open(p, "w"), indent=1)
    print("COPY_L1R1_DONE", json.dumps({k: v for k, v in res.items() if k not in ("error_list", "missing_examples")}), flush=True)


if __name__ == "__main__":
    main()

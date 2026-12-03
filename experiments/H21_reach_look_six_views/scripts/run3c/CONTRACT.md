# Run 3C code contract (v3 spec, CLAUDE.md). Interfaces between data/, model/, losses, train. 25 Nov.

Layout: run3c/{data, model, train.py, tests}. Python = {runs}/mmcv-sm120/.venv/bin/python (Run 3B's env).
Import Run 3B / run 3A / enc6v / views360 code, never edit it. Outputs: {data.paddock_data}/run3c/.

## Views, frames, geometry (enc6v_check/enc6v.py is the reference)
- View slots (both datasets): 0 B0, 1 F0, 2 L0, 3 R0, 4 L1, 5 R1  (= enc6v SLOTS; LEAD cams 5 2 1 3 6 4).
- Frames oldest first: 0 = t-1.5, 1 = t-1, 2 = t-0.5, 3 = t (LEAD f-6, f-4, f-2, f). Tubelet 1 = frames (0, 1), tubelet 2 = (2, 3).
- Image 512 x 256 RGB uint8. NAVSIM: Phase 1's copies (B0 F0 L0 R0, phase1-images/navsim) + navsim-l1r1/navsim (L1, R1), same rule.
  LEAD: lead360 strip (2304 x 384, camera k at columns (k-1)*384..k*384), full 384 x 384 tile squashed to 512 x 256 INTER_LINEAR
  (enc6v shape "squash-e").
- cp (6, 29) float32 = enc6v.cam_params(cam, shape, present) for the processed image (NAVSIM shape "nav", LEAD "squash-e");
  present (index 28) = view_ok. project = enc6v.project_t(P (B, N, 3), cp (B, 6, 29)) -> grid (B, 6, N, 2) in [-1, 1], ok (B, 6, N).
- rays (6, 512, 3) float32 = enc6v.token_rays(cam, shape) (true rays through the distortion, token centres 16 x 32, row-major).
- Missing images: frame_ok (6, 4) bool. A missing frame is filled with the nearest PRESENT frame of the same view (prefer the
  later one), never black; a view with no frame at all -> zeros, view_ok False (masked everywhere).

## Sample (one per scene; the dataset returns a PAIR of samples: the scene and its matched partner)
images uint8 (6, 4, 3, 256, 512) | frame_ok bool (6, 4) | view_ok bool (6,) | cp float32 (6, 29) | rays float32 (6, 512, 3)
ego_status float32 (4, 11)  (Run 3B's: rows t-1.5..t = pose x y h, vel x y, acc x y, command one-hot 4)
expert float32 (8, 3) | R float32 (8,) expert's metres so far | ntg bool
teachers float32 (4, 8, 3) + n_teach int  (Part 0b teacher files, d_min 1.0: paddock-data/run3c/part0b/teachers/{ds}_dmin1.0.npz)
pool_paths float32 (129, 8, 3): row 0 = expert, rows 1.. = drawn pool rows (zero pad) | pool_valid bool (129,)
pool_anchor int32 (129,) global anchor id (-1 expert / pad) | pool_kind int8 (129,): 0 expert, 1 look-alike, 2 shared, -1 pad
pool_facts dict of (129, 8): hit offroad left_route stop wrong_way red (0/1) red_known comfort (float32 0/1), metres_sofar,
   ttc (min(.,4)), cutin_brake (min(nan_to_num,8)), lane_off  -- exactly r3b/data.py scorer_rows
pool_y float32 (129,) loss-B target: NAVSIM stored EPDMS (run3a-facts navtrain facts.today col 12, record row r+1 = pack row r),
   LEAD part0b lead_target targets.npz target_main
pool_a, pool_b float32 (129,) T4 parts (pack a, b)  [for the T4 ladder in reports]
shared_slots int32 (64,): pool row of the k-th shared anchor, -1 pad; THE SAME anchor order in both samples of a pair
   (sorted by anchor id), so shared_slots[k] of s1 and of s2 hold the same anchor. n_shared int.
det: agent_class int64 (64,), agent_box float32 (64, 7), agent_vel float32 (64, 2), agent_mask bool (64,), agent_count int
   (Run 3B v2's D targets, run3b_data2.py docstring)
label_meta dict (Run 3B Run3BData.label_meta, what gpulab needs)
meta dict: ds (0 NAVSIM, 2 LEAD), token, group (log or route), pack_i, scene_i (index in the dataset's train list), pair_id,
   rule ('' / 'light' / 'stop'), w_rule float (importance weight for the red-light and stop-sign fact losses; 1.0 elsewhere is
   NOT assumed: see spec, Data: rule pairs), q, r_light, r_stop (sampler probabilities of this scene)

## Pool draw per sample (KNOBS): 64 look-alikes (Run 3B r3b/data.py draw(), DRAW_PER 16, its cap set to 64) + 64 shared anchors
with the partner: anchors in both scenes' pools; per pair, d(k) = y(s1,k) - y(s2,k) (8 steps, the 9 loss-A facts) ; take half
from anchors with d != 0 on some fact (rule pair: d != 0 on the pair's rule fact first), half from the rest; deterministic
from pair_id so both samples pick the same anchors. Look-alikes that are also shared are kept once (shared wins).

## Batch (64 = 32 NAVSIM + 32 LEAD): batch_sampler yields 32 pair descriptors; collate flattens to 64 samples ordered
[NAVSIM pairs..., LEAD pairs...], partner of position i = i ^ 1. Per dataset 16 pairs; the first 2 are light rule pairs, next 2
stop rule pairs (when the dataset has rule partners; otherwise ordinary). Ordinary scene draw: Run 3B's weights (stop-sign x2,
LEAD VRU x4); partner uniform among the scene's matched partners (same command, |dv| <= 0.5 m/s, |d yaw rate| <= 0.05 rad/s,
different log / route). Rule pairs: scene uniform over scenes with >= 1 rule partner of that kind, partner uniform over its list.
Deterministic in (seed, step).

## Model inputs (train.py moves to GPU): images, frame_ok, view_ok, cp, rays, ego_status (+ augmentation on GPU in train.py).

## Changes (data fork, 25 Nov ~21:15)
- Informative shared anchor (pool draw preference): d != 0 at some step on a BINARY loss-A fact (hit, off road, left the route,
  stop sign, wrong way, red light with the colour known at all 8 steps in both scenes). The number facts are left out of this test:
  their scaled values differ by > 0.05 on almost every shared anchor (first check: 185 of 187), so with them every anchor counted as
  informative and the half / half preference did nothing. Loss A itself still uses all 9 facts.
- Extra per-sample fields: pool_rows (np, pack rows of pool rows 1.., not collated), n_teach, n_shared. Extra batch keys: ds, ntg,
  n_teach, n_shared, w_rule (64,), rule (list), label_meta (list), meta (list), partner (= arange(64) ^ 1). Helper
  data.lidar2img_from_cp(cp) -> (.., 6, 4, 4) pinhole ego -> processed-image pixel (distortion ignored; for the agent decoder's
  ray code if wanted; the looks use enc6v.project_t).
- pool_y row 0 = the expert's own stored target (NAVSIM human EPDMS; LEAD expert target_main).
- w_rule is set for every sample (primary and partner) from its own scene's q / r_light / r_stop; the partner's draw probability is not
  modelled. Held-out: ordinary pairs only, w_rule 1, teachers empty (n_teach 0: the Part 0b teacher files cover the training side).
- Rule-pair index (index/rules_{ds}.npz): up to 20 light and 20 stop partners per scene, scanning at most 300 matched candidates per
  kind in a seeded order (scenes without a red / stop failure scan only candidates that have one).
- Construct: `import data as D` (sys.path run3c/data); `ds = D.Run3CData("train")`; `sam = D.PairBatchSampler(ds, steps, seed, start)`;
  `DataLoader(ds, batch_sampler=sam, collate_fn=D.collate, num_workers=8..10)`; sam.batch(b) gives step b's descriptors (for
  labeller prep). Held-out: `D.Run3CData("heldout")` + `D.PairBatchSampler(dh, steps)`.

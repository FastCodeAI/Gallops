<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H23 · Scoring each path on its own predicted future (DA-WAM) picks safer paths than scoring the scene alone

**Mitish** · NAVSIM, KITScenes, nuScenes, neuroNCAP, Bench2Drive, AlpaSim · ⏳ running · 7 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

## Question

Drive-JEPA's scorer judges all 32 paths from the same scene features; it never sees what each path would lead to. DA-WAM (arXiv 2608.19085) predicts a short future latent per path and scores the path on it. Does DA-WAM drive better than released Drive-JEPA, open and closed loop? First the authors' released weights, as H22 tested ActWorld; then our own training of it (Drive-JEPA planner, V-JEPA 2.1 + LoRA r32, EMA target).

## Hypothesis

DA-WAM scores higher than released Drive-JEPA on AlpaSim's 30 scenes, with more scenes better than worse, and is not lower on neuroNCAP 15 and Bench2Drive 7. Refuted if AlpaSim is equal or lower.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

## Runs

| Run | Started from | Trained | Data | Code | Checkpoint |
|---|---|---|---|---|---|
| **H23.released**<br>The authors' released DA-WAM weights against released Drive-JEPA, through paddock's gate (--tier all), then AlpaSim's 30 scenes | released | —; frozen: everything: the authors' navsim_final.ckpt (V-JEPA 2.1 ViT-L + LoRA, Drive-JEPA-style planner, future predictor, scorer) as published | kitscenes `val` 186 keyframes (eval) — the gate's KITScenes subset, 117 scenes (37 keyframes in places of the training data left out of the verdict, as the gate does)<br>nuscenes `val` 1,000 samples (eval) — the gate's nuScenes subset, 143 clusters<br>navsim `navtest` 1,018 scenes (eval) — the gate's NAVSIM subset, 126 logs; NAVSIM v2 EPDMS<br>neuroncap `official` 15 samples (eval) — the gate's neuroNCAP subset, 15 scenario-scene pairs, one run each<br>bench2drive `bench2drive220` 7 routes (eval) — the gate's Bench2Drive subset: 7 of the 220 routes<br>alpasim `public_2601` 30 scenes (eval) — the gate's 10 scenes, and the 30 scenes of H22's step 2 that the prediction names | LeapWM/da-wam @ `2a97cafde7d75f9d2e7642dc027e1432f3600cc1` | `{weights}/DA-WAM/`<br>sha256 (navsim_final.ckpt) `7aa1d473c2a60a041c55bd4445a9c63726d53ef92afa20a9eb07f4ccd6a92de1`<br>files: navsim_final.ckpt `7aa1d473c2a6`, vjepa2_1_vitl.pt `7ea9b7cb4a75`<br>shipped as the authors' Hugging Face release (Ruiguo1/DA-WAM); the V-JEPA 2.1 encoder it loads is the other member |
| **H23.r1**<br>Small scale: DA-WAM trained as released (Drive-JEPA planner, V-JEPA 2.1 + LoRA), stage 1 Joint30 (A2) then the safety round (A3); 10% of navtrain, 10 epochs, seed 0, one GPU | V-JEPA 2.1 ViT-L released weights (frozen, fresh LoRA r32 on Q and V); planner, predictor and scorer from scratch | LoRA r32 on Q and V, planner (32 proposals), future predictor and dense decoder (A2, A3), scorer; frozen: V-JEPA 2.1 base weights, EMA target encoder (updated by EMA, not by gradient) | navsim `navtrain` 9,229 scenes (train) — a 10 % slice of navtrain's logs, cached by scripts/small.sh cache; the builder kept 9,229 of the slice's 11,123 scenes | LeapWM/da-wam @ `2a97cafde7d75f9d2e7642dc027e1432f3600cc1` | `{data.dawam}/exp/ke/h22_small_a3/12.07_23.34/checkpoints/`<br>sha256 `b50b71b73499b8627a3dae13706242555765282afe7eb739b3d041c366a54e6e`<br>shipped as a Lightning checkpoint, loaded by paddock's dawam adapter as DAWAM_CHECKPOINT (with V-JEPA 2.1, the released vjepa2_1_vitl.pt) |
| **H23.r2**<br>Frozen base: released Drive-JEPA loaded and frozen; only DA-WAM's future predictor and scorer train, stage 1 as released, all of navtrain, 10 epochs, seed 0, one GPU | released Drive-JEPA checkpoint (drive_jepa_perception_based_agent_vitl_v2.ckpt), V-JEPA 2.0 ViT-L; future predictor and scorer from scratch | future predictor and dense decoder, scorer; frozen: V-JEPA 2.0 encoder, BEV features, planner (32 proposals), EMA target encoder (a copy of the frozen encoder) | navsim `navtrain` 79,572 scenes (train) — all of navtrain's 1,192 logs; the builder kept 79,572 of 103,288 scenes (77 %; r1's slice kept 83 %), with no errors logged | — | — |

- **H23.released:** Nothing trained. Paddock model dawam (branch mitish/dawam, upstream LeapWM/da-wam 2a97caf), momentum off (DA-WAM has none), so the earlier plan's with/without-momentum arm does not apply. The first gate run (7 Dec, adapter 8e21692) sent the car's lateral velocity and acceleration as 0; df5dba3 fixed it, and our feed then matched DA-WAM's own dataloader on 40 of 40 NAVSIM scenes. Everything was re-run on 8 Dec at df5dba3 (scripts/bench_queue2.sh, tools.gate smoke --tier all, gate folder dawam-released-fix); only that run is recorded. The fix moved NAVSIM 0.791 to 0.795. Baselines: released Drive-JEPA's runs in the queue checkout at paddock 9ace6b50 (H22's D+m where it has one). AlpaSim 30 (scripts/bench_queue3.sh, then bench_final.sh to re-run 9 scenes whose bridge did not start under load, with the bridge wait raised from 60 s to 300 s, paddock 1675f4f): run 20261208T081016-5fcf43, 30 of 30 scenes with records, paired against H22 step 2's Drive-JEPA run 20261206T180744-538ed6 (Siddesh's config; ours differs from it in nothing under [benchmarks.alpasim]).
- **H23.r1:** A2 (stage 1 with the anchor loss, 10 epochs) then A3 (the safety round, 2 epochs from A2's last checkpoint), each on r1's 10 % cache (9,229 scenes; scripts/small.sh). The control C (future off) was stopped when the team's base became released Drive-JEPA (2026-12-07), so P1/P2 were not tested; A3 was compared with released Drive-JEPA instead. Through paddock with the same adapter as H23.released (DAWAM_CHECKPOINT set to A3's last.ckpt; scripts/bench_queue2.sh step 3, bench_queue4.sh). neuroNCAP 15, Bench2Drive 7 and AlpaSim 10 were started and stopped on 2026-12-08 with every other job of that night, when together they filled the shared server; not re-run. A filter, not a fair match: A3 learned from a tenth of the data Drive-JEPA did.
- **H23.r2:** Prediction P7/P8 committed before training (0ac1314). The 1-epoch pipeline test on r1's 10 % cache finished its epoch (val score 0.868, not a result) on 2026-12-08. The full navtrain cache is built (79,572 scenes, scripts/cache_full.sh under scripts/cache_guard.sh, 8 workers, 2026-12-09). Training (scripts/train_frozen_full.sh, started by scripts/start_training.sh only when 30 GB of GPU and 40 GB of RAM are free) waits for the shared GPU.

## Results

★ marks the headline.

| Run | Result | Baseline | Strength | Source |
|---|---|---|---|---|
| H23.released ★ | AlpaSim scene_score 0.571 → **0.488** (n=30 scenes)<br>30 scenes, H22 step 2's set; SE 0.067; t -1.24; NEUTRAL (t crit 2.04, MDE 0.194). 9 scenes better, 12 the same, 9 worse. At-fault collision 0.100 to 0.133, off-road 0.100 to 0.167, progress 0.550 to 0.554 (all NEUTRAL). The prediction (P5: higher, and more scenes better than worse) is refuted: lower, and as many worse as better. | released Drive-JEPA, H22 step 2's run 20261206T180744-538ed6, paired per scene | ●●○○ moderate | alpasim30_compare.json and SUMMARY.txt (POINTERS.md) |
| H23.released | NAVSIM EPDMS 0.857 → 0.795 (n=1,018 scenes)<br>the gate's NAVSIM subset; t -5.47; gate REGRESSION, t clustered on 126 logs, MDE 0.032. Most of the loss is lane keeping (0.960 to 0.903) and driving direction (0.986 to 0.928). The paper's 89.2 (NAVSIM v2) uses a corrected scoring filter and a no-jump rerank; both models here run without the rerank, the same way. NAVSIM v1 (PDMS) was not run. | released Drive-JEPA, drivejepa:20261130T203116-f1e39f, paired per scene | ●●○○ moderate · open-loop | released_all_fix.json (tools.gate check on gate.toml), POINTERS.md |
| H23.released | KITScenes ADE (m) 2.517 → 2.120 (n=186 keyframes)<br>the gate's KITScenes subset; SE 0.217; t 1.83; gate NEUTRAL, t clustered on 117 scenes (t crit 1.98), MDE 0.612 | released Drive-JEPA, drivejepa:20261201T004858-d4e371, paired per keyframe | ●●○○ moderate · open-loop | released_all_fix.json (tools.gate check on gate.toml), POINTERS.md |
| H23.released | nuScenes L2 avg (m) 2.431 → 2.382 (n=1,000 samples)<br>the gate's nuScenes subset; SE 0.119; t 0.42; gate NEUTRAL, t clustered on 143 units, MDE 0.335 | released Drive-JEPA, drivejepa:20261130T211213-46948f, paired per sample | ●●○○ moderate · open-loop | released_all_fix.json (tools.gate check on gate.toml), POINTERS.md |
| H23.released | neuroNCAP NCAP score (0-5) 3.679 → 2.997 (n=15 scenario pairs)<br>the gate's 15 scenario-scene pairs; SE 0.655; t -1.04; gate NEUTRAL (t crit 2.145), MDE 1.97: only a large change would show | released Drive-JEPA, drivejepa:20261204T061125-46fd4e, paired | ●●○○ moderate | released_all_fix.json (tools.gate check on gate.toml), POINTERS.md |
| H23.released | Bench2Drive driving score 51.8 → 65.4 (n=7 routes)<br>the gate's 7 routes; SE 19.0; t 0.72; gate NEUTRAL (t crit 2.45), MDE 63.8. Noisy: the first (pre-fix) run of the same weights scored 76.3; Drive-JEPA's three runs of these routes scored 59.0, 49.6 and 51.8. The 20- and 30-route runs are under checks and P9. | released Drive-JEPA, drivejepa:20261204T050331-0ebf38, paired per route | ●●○○ moderate | released_all_fix.json (tools.gate check on gate.toml), POINTERS.md |
| H23.released | AlpaSim scene_score 0.498 → 0.444 (n=10 scenes)<br>the gate's 10 scenes; SE 0.082; t -0.66; the gate printed CONFIG DIFFERS on driver_profile alone (drivejepa against dawam; dawam/alpasim.yaml holds Drive-JEPA's settings); re-paired with that key allowed: NEUTRAL, MDE 0.258 | released Drive-JEPA, drivejepa:20261204T061641-486de8, paired per scene | ●●○○ moderate | alpasim10_allow_driver_profile.json (POINTERS.md) |
| H23.r1 | NAVSIM EPDMS 0.857 → 0.741 (n=1,018 scenes)<br>the gate's NAVSIM subset; t -10.54; REGRESSION by tools.gate compare (126 logs, MDE 0.031); expected for a model trained on a tenth of the data. Not a gate run. | released Drive-JEPA, drivejepa:20261130T203116-f1e39f, paired per scene | ●●○○ moderate · open-loop | ours_navsim_fix.json (POINTERS.md) |
| H23.r1 | KITScenes ADE (m) 2.491 → 2.318 (n=223 keyframes)<br>paddock's KITScenes run, no overlap filter (223 keyframes in 140 scenes); SE 0.195; t 0.89; NEUTRAL by tools.gate compare (140 scenes, MDE 0.550); comfort REGRESSED (0.363 to 0.117). Not a gate run. | released Drive-JEPA, drivejepa:20261201T004858-d4e371, paired per keyframe | ●●○○ moderate · open-loop | ours_kitscenes.json (POINTERS.md) |
| H23.r1 | nuScenes L2 avg (m) 2.431 → 2.469 (n=1,000 samples)<br>the gate's nuScenes subset; SE 0.181; t -0.21; NEUTRAL by tools.gate compare (143 units, MDE 0.510); collision rate 0.021 to 0.004 (GAIN), comfort REGRESSED (0.412 to 0.076). Not a gate run. | released Drive-JEPA, drivejepa:20261130T211213-46948f, paired per sample | ●●○○ moderate · open-loop | ours_nuscenes.json (POINTERS.md) |

## Regression gate

**H23.released** — 8 Dec 2026, all tier, against released Drive-JEPA's runs in the queue checkout at paddock 9ace6b50, through gate.toml (tools.gate check): ⛔ **FAIL**

| Benchmark | Metric | Baseline | Candidate | t | MDE | Units | Verdict |
|---|---|---|---|---|---|---|---|
| NAVSIM | epdms | 0.857 | 0.795 | -5.47 | 0.032 | 126 | 🔴 REGRESSION |
| KITScenes | ade | 2.517 | 2.120 | 1.83 | 0.612 | 117 | ⚪ NEUTRAL |
| nuScenes | l2_avg | 2.431 | 2.382 | 0.42 | 0.335 | 143 | ⚪ NEUTRAL |
| neuroNCAP | ncap_score | 3.679 | 2.997 | -1.04 | 1.974 | 15 | ⚪ NEUTRAL |
| Bench2Drive | driving_score | 51.76 | 65.43 | 0.72 | 63.78 | 7 | ⚪ NEUTRAL |
| AlpaSim | scene_score | 0.498 | 0.444 | -0.66 | 0.258 | 10 | ▫️ CONFIG DIFFERS |

Overall FAIL: NAVSIM REGRESSED (0.857 to 0.795, t -5.47), on 126 logs, far beyond its MDE (0.032), so it is not the chance FAIL a single pair can give. Every other pair NEUTRAL; AlpaSim's CONFIG DIFFERS is driver_profile alone, NEUTRAL once allowed. The quick tier's single-unit pairs (Bench2Drive, AlpaSim: TOO FEW UNITS, CONFIG DIFFERS; neuroNCAP 3 pairs NEUTRAL) decide nothing. Paddock prints that the two runs used different paddock code (9ace6b50 against df5dba3) and different model repos: the adapter is part of the difference, as for every new model.

## Checks that decided something

- **Bench2Drive, released weights, 20 routes (exploratory)** (9 Dec): The gate's 7 routes plus 13 more (the gate's seeded draw at n = 20 less the 7), each model once: Drive-JEPA 44.9, DA-WAM 55.3 (+10.4), 10 routes better, 4 the same, 6 worse, paired t 1.17 (t crit 2.09), MDE 26.2: a tie that leans to DA-WAM. Exploratory: the 13 were added after the 7 were seen. Swings are large both ways (SequentialLaneChange 27 to 100 twice, HardBreakRoute 14 to 80; HazardAtSideLaneTwoWays 100 to 20, ParkedObstacleTwoWays 76 to 28). → Run a fresh 30-route test of both models, with its rule written first (PREDICTIONS.md, P9).

## Evidence outside this repo

- The released weights are not trained here: navsim_final.ckpt and vjepa2_1_vitl.pt are the authors' release (Hugging Face Ruiguo1/DA-WAM, linked from LeapWM/da-wam at 2a97caf); POINTERS.md lists them with bytes and sha256.
- The paddock adapter is on paddock branch mitish/dawam (model dawam; not pushed yet, no PR). The gate ran it at df5dba3; paddock/ here holds a copy of the adapter at that commit and the AlpaSim bridge patch (1675f4f) the 30-scene run used.
- The gate's records, the AlpaSim 30 and Bench2Drive runs, r1's checkpoint and r2's training cache sit off-repo at the training site; POINTERS.md lists them with bytes and sha256.
- Registered as H22 on 2026-12-07 and renumbered to H23 the same week (be5f649): Siddesh's ActWorld record (PR #43) reached H22 first. r1's run folders keep the old name (h22_small_a2, h22_small_a3).

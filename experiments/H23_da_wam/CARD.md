<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H23 · Scoring each path on its own predicted future (DA-WAM) picks safer paths than scoring the scene alone

**Mitish** · NAVSIM, KITScenes, nuScenes, neuroNCAP, Bench2Drive, AlpaSim · ❔ inconclusive · 7 Dec – 13 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

**Evidence for:** D27 ([decision log](../README.md#decision-log))

## Question

Drive-JEPA's scorer judges all 32 paths from the same scene features; it never sees what each path would lead to. DA-WAM (arXiv 2608.19085) predicts a short future latent per path and scores the path on it. Does DA-WAM drive better than released Drive-JEPA, open and closed loop? First the authors' released weights, as H22 tested ActWorld; then our own training of it (Drive-JEPA planner, V-JEPA 2.1 + LoRA r32, EMA target).

## Hypothesis

DA-WAM scores higher than released Drive-JEPA on AlpaSim's 30 scenes, with more scenes better than worse, and is not lower on neuroNCAP 15 and Bench2Drive 7. Refuted if AlpaSim is equal or lower.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

## What we learned

Not adopted, but can be considered for the future final architecture. DA-WAM's future predictor and scorer, trained on a frozen released Drive-JEPA (r2), are not shown to beat Drive-JEPA on equal inputs. The gate FAILs it on NAVSIM v2 (0.857 to 0.833, t -3.60, beyond its MDE): less time to collision and comfort, more progress. Closed loop it was higher and regressed nowhere: Bench2Drive's 30 routes 40.9 to 55.1 (t 2.49, GAIN), AlpaSim's 30 scenes 0.571 to 0.683 (t 2.04, a tie by the gate's reading, t crit 2.045; 12 scenes better, 4 worse), neuroNCAP's 20 pairs 4.01 to 3.79 (t -0.63, NEUTRAL). The gain cannot be put down to predicting the future: there was no future-off control and one seed, and the two paddock adapters feed different inputs (lateral velocity and acceleration, momentum). Pending follow-ups 1 (Drive-JEPA on the same inputs) and 2 (future off). The authors' released weights, reported in paddock, FAIL the gate on NAVSIM (0.795) and the AlpaSim rule (0.488).

## Runs

| Run | Started from | Trained | Data | Code | Checkpoint |
|---|---|---|---|---|---|
| **H23.r1**<br>Small scale: DA-WAM trained as released (Drive-JEPA planner, V-JEPA 2.1 + LoRA), stage 1 Joint30 (A2) then the safety round (A3); 10% of navtrain, 10 epochs, seed 0, one GPU | V-JEPA 2.1 ViT-L released weights (frozen, fresh LoRA r32 on Q and V); planner, predictor and scorer from scratch | LoRA r32 on Q and V, planner (32 proposals), future predictor and dense decoder (A2, A3), scorer; frozen: V-JEPA 2.1 base weights, EMA target encoder (updated by EMA, not by gradient) | navsim `navtrain` 9,229 scenes (train) — a 10 % slice of navtrain's logs, cached by scripts/small.sh cache; the builder kept 9,229 of the slice's 11,123 scenes | LeapWM/da-wam @ `2a97cafde7d75f9d2e7642dc027e1432f3600cc1` | `{data.dawam}/exp/ke/h22_small_a3/12.07_23.34/checkpoints/`<br>sha256 `b50b71b73499b8627a3dae13706242555765282afe7eb739b3d041c366a54e6e`<br>shipped as a Lightning checkpoint, loaded by paddock's dawam adapter as DAWAM_CHECKPOINT (with V-JEPA 2.1, the released vjepa2_1_vitl.pt) |
| **H23.r2**<br>Frozen base: released Drive-JEPA loaded and frozen; only DA-WAM's future predictor and scorer train, stage 1 as released, all of navtrain, 10 epochs, seed 0, one GPU | released Drive-JEPA checkpoint (drive_jepa_perception_based_agent_vitl_v2.ckpt), V-JEPA 2.0 ViT-L, all 495 of its tensors; the scorer starts from Drive-JEPA's own 30 scorer tensors plus DA-WAM's 39 new ones, and the future predictor from scratch | future predictor and dense decoder, scorer (13.3 M); frozen: V-JEPA 2.0 encoder, BEV features, planner (32 proposals), EMA target encoder (a copy of the frozen encoder) | navsim `navtrain` 79,572 scenes (train) — all of navtrain's 1,192 logs; the builder kept 79,572 of 103,288 scenes (77 %; r1's slice kept 83 %), with no errors logged | commit `37bfab4` | `{data.dawam_nas}/exp/ke/h23_frozen/12.12_00.00/checkpoints/`<br>sha256 `2be2f7c9c94802879b74a3636fa6f1a7aff7a543cc2db4fddaef557dbacbbed8`<br>shipped as a Lightning checkpoint, loaded by paddock's dawam adapter as DAWAM_CHECKPOINT, with DAWAM_ENCODER=2.0 and DAWAM_PRETRAIN set to Drive-JEPA's V-JEPA 2.0 encoder (vitl_merge_3dataset_e50.pt) |

- **H23.r1:** A2 (stage 1 with the anchor loss, 10 epochs) then A3 (the safety round, 2 epochs from A2's last checkpoint), each on r1's 10 % cache (9,229 scenes; scripts/small.sh). The control C (future off) was stopped when the team's base became released Drive-JEPA (2026-12-07), so P1/P2 were not tested; A3 was compared with released Drive-JEPA instead. Through paddock with the same adapter as the released weights' runs (DAWAM_CHECKPOINT set to A3's last.ckpt; scripts/bench_queue2.sh step 3, bench_queue4.sh). neuroNCAP 15, Bench2Drive 7 and AlpaSim 10 were started and stopped on 2026-12-08 with every other job of that night, when together they filled the shared server; not re-run. A filter, not a fair match: A3 learned from a tenth of the data Drive-JEPA did.
- **H23.r2:** Prediction P7/P8 committed before training (0ac1314), P10/P11 before any r2 benchmark finished (3e4965b, 64f45a5). Pipeline test first: 1 epoch on r1's 10 % cache (not a result). Trained 12-13 Dec 2026 at 37bfab4, with one uncommitted change: small.sh's optional GPU-memory hook (scripts/gpu_reserve/), committed later in 64f45a5 and bd5a956; on the shared GPU, 10 epochs, 10,340 steps (scripts/train_frozen_full.sh); two earlier starts were stopped by our own memory watchdog, which over-counted RAM, and were not resumed. The last epoch is the one evaluated, as written beforehand; all 10 were kept and none was chosen by score. All 495 tensors of released Drive-JEPA load (PREDICTIONS.md's 495/495); 30 of them are its scorer, which r2 trains, so 465 stay frozen, and after training those 465 are bit-identical in the checkpoint, and the EMA target encoder differs from the encoder only by rounding (relative 3e-6). Through paddock at be04b39 with DAWAM_ENCODER=2.0; our own runs after the gate use the same settings (scripts/bench_frozen.sh, bench_frozen_extra.sh).

## Results

★ marks the headline.

| Run | Result | Baseline | Strength | Source |
|---|---|---|---|---|
| H23.r1 | NAVSIM EPDMS 0.857 → 0.741 (n=1,018 scenes)<br>the gate's NAVSIM subset; t -10.54; REGRESSION by tools.gate compare (126 logs, MDE 0.031); expected for a model trained on a tenth of the data. Not a gate run. | released Drive-JEPA, drivejepa:20261130T203116-f1e39f, paired per scene | ●●○○ moderate · open-loop | ours_navsim_fix.json (POINTERS.md) |
| H23.r1 | KITScenes ADE (m) 2.491 → 2.318 (n=223 keyframes)<br>paddock's KITScenes run, no overlap filter (223 keyframes in 140 scenes); SE 0.195; t 0.89; NEUTRAL by tools.gate compare (140 scenes, MDE 0.550); comfort REGRESSED (0.363 to 0.117). Not a gate run. | released Drive-JEPA, drivejepa:20261201T004858-d4e371, paired per keyframe | ●●○○ moderate · open-loop | ours_kitscenes.json (POINTERS.md) |
| H23.r1 | nuScenes L2 avg (m) 2.431 → 2.469 (n=1,000 samples)<br>the gate's nuScenes subset; SE 0.181; t -0.21; NEUTRAL by tools.gate compare (143 units, MDE 0.510); collision rate 0.021 to 0.004 (GAIN), comfort REGRESSED (0.412 to 0.076). Not a gate run. | released Drive-JEPA, drivejepa:20261130T211213-46948f, paired per sample | ●●○○ moderate · open-loop | ours_nuscenes.json (POINTERS.md) |
| H23.r2 ★ | AlpaSim scene_score 0.571 → **0.683** (n=30 scenes)<br>30 scenes, H22 step 2's set; SE 0.055; t 2.04; Prediction P7 supported: higher, with 12 scenes better, 14 the same and 4 worse. NEUTRAL by tools.gate compare, just short of a GAIN (t 2.0448, t crit 2.045, MDE 0.159). Progress 0.550 to 0.698 (GAIN); at-fault collision 0.100 to 0.067 and off-road 0.100 to 0.133 (one scene each, NEUTRAL). The deciding test named before training. The two adapters differ (DA-WAM's keeps lateral velocity and acceleration in the input, Drive-JEPA's zeroes them; momentum on for Drive-JEPA only), so the gain is the whole setup's, not shown to be the new parts' alone. | released Drive-JEPA, H22 step 2's run 20261206T180744-538ed6, paired per scene | ●●○○ moderate | frozen_alpasim30_compare.json (POINTERS.md) |
| H23.r2 | Bench2Drive driving score 40.9 → 55.1 (n=30 routes)<br>30 routes (P9's); SE 5.68; t 2.49; GAIN by tools.gate compare (t crit 2.045, MDE 16.5); prediction P11 supported: 17 routes better, 7 the same, 6 worse. Route completion 56.3 to 69.5 (GAIN), collision rate 0.30 to 0.20 (NEUTRAL). One drive per route, and the baseline run is the one P9 used, so the two gains are not independent. Not a gate run. | released Drive-JEPA, P9's run 20261211T042406-8d2206, paired per route | ●●○○ moderate | frozen_b2d30_compare.json (POINTERS.md) |
| H23.r2 | neuroNCAP NCAP score (0-5) 4.009 → 3.794 (n=20 scenario pairs)<br>all 20 official scenario-scene pairs; SE 0.341; t -0.63; NEUTRAL by tools.gate compare (t crit 2.093, MDE 1.01); prediction P10 supported (no REGRESSION): 3 pairs better, 13 the same, 4 worse. One run each. Not a gate run. | released Drive-JEPA, H22's run 20261207T064622-a9117d, the same single run of each pair | ●●○○ moderate | frozen_ncap20_compare.json (POINTERS.md) |
| H23.r2 | NAVSIM EPDMS 0.857 → 0.833 (n=1,018 scenes)<br>the gate's NAVSIM subset; SE 0.007; t -3.60; gate REGRESSION, t clustered on 126 logs, MDE 0.019. Time to collision 0.988 to 0.980 and comfort 0.977 to 0.951 are worse beyond chance, progress 0.867 to 0.888 is better; collisions and drivable area unchanged. | released Drive-JEPA, drivejepa:20261130T203116-f1e39f, paired per scene | ●●○○ moderate · open-loop | frozen_all.json (tools.gate check on gate_frozen.toml), POINTERS.md |
| H23.r2 | KITScenes ADE (m) 2.517 → 1.619 (n=186 keyframes)<br>the gate's KITScenes subset; SE 0.192; t 4.67; gate GAIN, t clustered on 117 scenes (t crit 1.98), MDE 0.543 | released Drive-JEPA, drivejepa:20261201T004858-d4e371, paired per keyframe | ●●○○ moderate · open-loop | frozen_all.json (tools.gate check on gate_frozen.toml), POINTERS.md |
| H23.r2 | nuScenes L2 avg (m) 2.431 → 2.157 (n=1,000 samples)<br>the gate's nuScenes subset; SE 0.114; t 2.42; gate GAIN, t clustered on 143 units (t crit 1.98), MDE 0.321. Collision rate 0.021 to 0.007 (GAIN); comfort 0.412 to 0.287 (REGRESSION). | released Drive-JEPA, drivejepa:20261130T211213-46948f, paired per sample | ●●○○ moderate · open-loop | frozen_all.json (tools.gate check on gate_frozen.toml), POINTERS.md |
| H23.r2 | neuroNCAP NCAP score (0-5) 3.679 → 3.391 (n=15 scenario pairs)<br>the gate's 15 scenario-scene pairs; SE 0.457; t -0.63; gate NEUTRAL (t crit 2.145), MDE 1.38. With Bench2Drive 7, prediction P8 is supported (no REGRESSION). | released Drive-JEPA, drivejepa:20261204T061125-46fd4e, paired | ●●○○ moderate | frozen_all.json (tools.gate check on gate_frozen.toml), POINTERS.md |
| H23.r2 | Bench2Drive driving score 51.8 → 61.9 (n=7 routes)<br>the gate's 7 routes; SE 19.7; t 0.51; gate NEUTRAL (t crit 2.45), MDE 66.2: it can show almost nothing; the 30 routes are the result to read | released Drive-JEPA, drivejepa:20261204T050331-0ebf38, paired per route | ●●○○ moderate | frozen_all.json (tools.gate check on gate_frozen.toml), POINTERS.md |
| H23.r2 | AlpaSim scene_score 0.498 → 0.580 (n=10 scenes)<br>the gate's 10 scenes; SE 0.145; t 0.57; the gate printed CONFIG DIFFERS on driver_profile alone; re-paired with that key allowed: NEUTRAL (t crit 2.26, MDE 0.457). The 30 scenes are the result to read | released Drive-JEPA, drivejepa:20261204T061641-486de8, paired per scene | ●●○○ moderate | frozen_alpasim10_allow_driver_profile.json (POINTERS.md) |

## Regression gate

**H23.r2** — 13 Dec 2026, all tier, against released Drive-JEPA's runs in the queue checkout at paddock 9ace6b50, through gate_frozen.toml (tools.gate check): ⛔ **FAIL**

| Benchmark | Metric | Baseline | Candidate | t | MDE | Units | Verdict |
|---|---|---|---|---|---|---|---|
| NAVSIM | epdms | 0.857 | 0.833 | -3.60 | 0.019 | 126 | 🔴 REGRESSION |
| KITScenes | ade | 2.517 | 1.619 | 4.67 | 0.543 | 117 | 🟢 GAIN |
| nuScenes | l2_avg | 2.431 | 2.157 | 2.42 | 0.321 | 143 | 🟢 GAIN |
| neuroNCAP | ncap_score | 3.679 | 3.391 | -0.63 | 1.378 | 15 | ⚪ NEUTRAL |
| Bench2Drive | driving_score | 51.76 | 61.87 | 0.51 | 66.17 | 7 | ⚪ NEUTRAL |
| AlpaSim | scene_score | 0.498 | 0.580 | 0.57 | 0.457 | 10 | ▫️ CONFIG DIFFERS |

Overall FAIL on NAVSIM alone (0.857 to 0.833, t -3.60 on 126 logs, beyond its MDE of 0.019), so not the chance FAIL a single pair can give. KITScenes and nuScenes are GAINs, the closed-loop pairs NEUTRAL; AlpaSim's CONFIG DIFFERS is driver_profile alone, NEUTRAL once allowed. The quick tier's pairs (neuroNCAP 3 pairs 3.179 to 2.476 NEUTRAL; Bench2Drive and AlpaSim one unit each, TOO FEW UNITS and CONFIG DIFFERS) decide nothing. The baseline runs differ from earlier gates' rows: Bench2Drive 7 reads 51.76 and AlpaSim 10 0.498 here, where earlier rows read 59.04 and 0.4162, different runs of the same released Drive-JEPA (its three runs of these 7 routes scored 59.0, 49.6 and 51.8). Paddock marks every r2 run invalid for the leaderboard because the checkpoint is set through the environment, and prints that the two runs used different paddock code and model repos.

## Checks that decided something

- **The authors' released DA-WAM weights, through paddock (gate --tier all, AlpaSim 30, Bench2Drive 30)** (12 Dec): Reported in paddock, not here, since nothing trained. Gate FAIL on NAVSIM v2 (0.857 to 0.795, t -5.47, beyond its MDE of 0.032; KITScenes, nuScenes, neuroNCAP 15 and Bench2Drive 7 NEUTRAL). AlpaSim 30 0.571 to 0.488 (t -1.24, NEUTRAL; 9 scenes better, 12 the same, 9 worse): P5 refuted. Bench2Drive 30 40.9 to 56.2 (t 2.20, GAIN; 16 routes better, 7 the same, 7 worse): P9 supported. → Do not adopt the released weights. Test the idea on our own base instead: DA-WAM's new parts on a frozen released Drive-JEPA (r2).
- **Bench2Drive, released weights, 20 routes (exploratory)** (9 Dec): The gate's 7 routes plus 13 more (the gate's seeded draw at n = 20 less the 7), each model once: Drive-JEPA 44.9, DA-WAM 55.3 (+10.4), 10 routes better, 4 the same, 6 worse, paired t 1.17 (t crit 2.09), MDE 26.2: a tie that leans to DA-WAM. Exploratory: the 13 were added after the 7 were seen. Swings are large both ways (SequentialLaneChange 27 to 100 twice, HardBreakRoute 14 to 80; HazardAtSideLaneTwoWays 100 to 20, ParkedObstacleTwoWays 76 to 28). → Run a fresh 30-route test of both models, with its rule written first (PREDICTIONS.md, P9).

## Evidence outside this repo

- The released weights are not trained here: navsim_final.ckpt and vjepa2_1_vitl.pt are the authors' release (Hugging Face Ruiguo1/DA-WAM, linked from LeapWM/da-wam at 2a97caf); POINTERS.md lists them with bytes and sha256.
- The paddock adapter is in paddock PR #PADDOCK_PR (branch mitish/dawam), pending review (model dawam). The released weights' gate ran it at df5dba3 and r2's at be04b39, which adds the DAWAM_ENCODER switch (default unchanged). paddock/ here holds a copy of the adapter at be04b39, the da-wam patch it needs for r2 (0001) and the AlpaSim bridge patch (1675f4f) the 30-scene runs used.
- The authors' released weights train nothing here, so their results are paddock's, not this repo's: the gate (--tier all), AlpaSim 30 (P5) and Bench2Drive 30 (P9), with the Drive-JEPA Bench2Drive 30 run r2 pairs against (20261211T042406-8d2206), are in paddock PR #PADDOCK_PR (branch mitish/dawam) and docs/models/dawam.md there. The [[checks]] entry below cites them as the reason r2 was built.
- The gate's records, the AlpaSim 30 and Bench2Drive runs, r1's and r2's checkpoints and r2's training cache sit off-repo at the training site; POINTERS.md lists them with bytes and sha256.
- Registered as H22 on 2026-12-07 and renumbered to H23 the same week (be5f649): Siddesh's ActWorld record (PR #43) reached H22 first. r1's run folders keep the old name (h22_small_a2, h22_small_a3).

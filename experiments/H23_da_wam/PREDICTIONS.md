# H23 — predictions, written before the first run

**Commit this file before anything trains.** Its commit date is the evidence that the predictions
came first; a prediction written after the result is not one.

- **Renumbered 2026-12-08 from H22 to H23, before main:** Siddesh's ActWorld record took H22 first (PR #43). Only the id changed; every prediction stands as committed. ActWorld is cited below by its new id, H22.
- **Written:** 2026-12-07, by Mitish. **Revised 2026-12-07, before any training:** the base moved from H04
  (WA-JEPA, frozen) to DA-WAM as the paper built it (released Drive-JEPA planner, V-JEPA 2.1 + LoRA r32,
  EMA target), so the work depends on no one else's data; the H04 version is run r2, later.
- **Hypothesis:** DA-WAM's per-path future (A2) scores higher on navtest than the same model trained the
  same way with the future switched off (C).

## Arms (r1, small scale)

Same code, data, epochs and seed; only the future switch and the safety round differ.
10% of navtrain (98 train + 21 val logs, seeded), 10 epochs, batch 8 x 8 accumulated, one GPU, seed 0.

- **C:** future off (the paper's "no future prediction", 93.31).
- **A2:** future on (the paper's "action-conditioned future", 93.46).
- **A3:** A2 + the stage 2 safety round (the paper's 93.68).

**Revised 2026-12-07 (evening), after C crashed, before any navtest score.** The released code can
run its counterfactual anchor loss only through the future predictor (`score_external_trajectories` raises
with the future off), so C died at epoch 2, when the loss switched on. C cannot be trained the way A2 is.
So P1 and P2 now compare **C vs A2-nojoint**: both with the anchor loss off, only the future switch
differs. A2 (with the anchor loss, the paper's Joint30) keeps running and is the parent of A3 (P3).
Seen before this revision: training losses, and C's epoch-0 val score in its crash log (0.584); no navtest score.

**Revised again 2026-12-07 (night), before any navtest score: C and A2-nojoint stopped, P1, P2 and P4 dropped.**
Whether a future helps at all is already answered: by the paper's own ablation (93.31 -> 93.46) and, for an
imagined future in our setting, by H22 (ActWorld-JEPA, AlpaSim 0.571 -> 0.562). The question left is the one
H23 asks of the team's base (cameras -> encoder -> 32 plans -> scorer -> drive the best, i.e. Drive-JEPA):
does DA-WAM (A2, then A3) beat released Drive-JEPA, above all in closed loop. So the test is P3, P5 and P6.

## What will be measured

| # | Benchmark / subset | Metric | Baseline | Predicted | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|---|
| P1 | NAVSIM v1 navtest | PDMS | C | A2-nojoint − C = +0.1 to +0.4 (paper: +0.15) | A2 > C | A2 ≤ C |
| P2 | Same | NC, TTC | C | up (paper: NC +0.4, TTC +0.9); EP down (paper: −0.9) | NC and TTC up | NC or TTC down |
| P3 | Same | PDMS | A2 | A3 − A2 = +0.1 to +0.3 (paper: +0.22) | A3 > A2 | A3 ≤ A2 |
| P4 | Full scale (r1 full, if run) | PDMS | C | A2 − C ≥ seed spread, 2 seeds | as P1, on both seeds | within the seed spread |

Small-scale absolute scores will be far below the paper's (10% data, 10 epochs); only the differences count.
One seed at small scale cannot separate +0.15 from noise; small scale is a filter, the full run decides.

## Benchmarks after training (written 2026-12-07, after the small runs started, before any result)

The same matrix as H22's ActWorld test, through Paddock, against released Drive-JEPA, with and without momentum:

| Kind | Benchmark | Scale | Role |
|---|---|---|---|
| Open loop | KITScenes, nuScenes, NAVSIM | as H22 (ActWorld) | filter |
| Closed loop | neuroNCAP | 15 crash tests (200 only if AlpaSim passes) | check |
| Closed loop | Bench2Drive | 7 routes (220 only if AlpaSim passes) | check |
| Closed loop | **AlpaSim** | **30 scenes** | **decider** |

| # | Benchmark | Metric | Baseline | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|
| P5 | AlpaSim, 30 scenes | mean score | released Drive-JEPA, same settings | DA-WAM higher, and more scenes better than worse | equal or lower (H22's ActWorld: 0.571 -> 0.562, dropped) |
| P6 | neuroNCAP 15, Bench2Drive 7 | score, DS | released Drive-JEPA | not lower | lower |

Order: released DA-WAM weights first (the paper's own model, no training), then our full-run checkpoint.

## Run r2: DA-WAM's new parts on a frozen released Drive-JEPA (written 2026-12-08, before r2 trains)

**Seen before this was written:** the released DA-WAM weights against released Drive-JEPA, through Paddock's gate:
NAVSIM v2 0.857 -> 0.795 (regression); KITScenes, nuScenes, neuroNCAP 15, Bench2Drive 7, AlpaSim 10 neutral;
AlpaSim 30 0.571 -> 0.488, 9 better / 12 same / 9 worse, so P5 is refuted for the released weights. r1's A3 (10%)
on NAVSIM v2: 0.741. Those weights differ from Drive-JEPA in more than the future (V-JEPA 2.1 + LoRA, own training),
so they test the paper's model, not the idea on our base. r2 isolates the idea.

**Setup:** released Drive-JEPA (V-JEPA 2.0 ViT-L, BEV, 32-path planner) loaded whole and frozen (overlay
`frozen`: 495/495 tensors equal after load, 611 M parameters frozen). Only DA-WAM's future predictor and scorer
train (13.3 M parameters), stage 1 as released (future on, Joint anchor loss on, warm-up 2 + ramp 2 epochs),
10 epochs on all of navtrain, batch 8 x 8 accumulated, seed 0, one GPU. No safety round in r2 (its launcher fixes
the encoder settings); it follows only if r2 passes. The 32 paths are Drive-JEPA's own; only the pick can change.
Checkpoint: the last epoch. A 1-epoch run on r1's 10% cache comes first, to test the pipeline; its scores are not used.

| # | Benchmark | Metric | Baseline | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|
| P7 | AlpaSim, 30 scenes | mean score | released Drive-JEPA (H22's run, 0.571) | higher, and more scenes better than worse | equal or lower, or no more better than worse |
| P8 | neuroNCAP 15, Bench2Drive 7 | score, DS | released Drive-JEPA | not lower (gate: no REGRESSION) | a REGRESSION |

Reported, not deciding: KITScenes, nuScenes, NAVSIM v2. Expected: small changes either way (same paths, new pick);
prior is low, since H22 (ActWorld) and the released DA-WAM both failed this AlpaSim rule.

**Decision:** P7 and P8 supported -> the safety round, then the full recipe. Otherwise H23 closes as refuted.

## Released weights, Bench2Drive 30 routes (written 2026-12-10, before the run)

**Seen before this was written:** Bench2Drive 7 (the gate's subset) 51.8 -> 65.4, NEUTRAL (MDE 63.8); an earlier
run of the same DA-WAM weights on those 7 scored 76.3, Drive-JEPA's three runs 59.0 / 49.6 / 51.8. Then,
exploratory: 13 more routes (the gate's seeded draw at n = 20, less the 7), each model once. Over the 20:
44.9 -> 55.3, 10 better / 4 same / 6 worse, paired t 1.17 (MDE 26.2). Not a result: the routes were added
after the first 7 were seen.

**Setup:** the gate's seeded draw at n = 30 (`tools/gate_subsets.py`, `balanced_pick`, seed 20261022), which holds
the 20 above and 10 routes neither model has driven:
14194, 17598, 17655, 18356, 1956, 2373, 24211, 24258, 24294, 24785, 2539, 26406, 26458, 2668, 26944, 27506, 27529,
28111, 2844, 2847, 2989, 3074, 3255, 3482, 3520, 3676, 3712, 3717, 3800, 4183.
Both models run fresh on all 30, once each, one after the other, through the same Paddock config: released
DA-WAM (`dawam`) and released Drive-JEPA (`drivejepa`). No earlier route result is reused. Paired by route.

| # | Benchmark | Metric | Baseline | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|
| P9 | Bench2Drive, 30 routes | driving score | released Drive-JEPA, run alongside | mean higher, more routes better than worse, and paired t >= 2.045 (df 29, 5 %, two-sided) | mean equal or lower, or no more routes better than worse |

Between the two (higher, but t < 2.045) is a tie, as the gate would read it. A route counts as the same if the
scores are within 1 point. Prior: a tie that leans to DA-WAM, from the 20 routes; this run decides whether that
lean holds on routes not chosen after seeing results.

## r2, two larger closed-loop sets (written 2026-12-13, before any r2 benchmark finished)

**Seen before this was written:** everything above, the released weights' Bench2Drive 30 (P9: 40.9 -> 56.2, t 2.20,
16 better / 7 same / 7 worse, GAIN), and r2's training log (10 epochs, val score 0.918 at the last). No benchmark
result of r2: its gate had started on KITScenes. Mitish asked for both, because P8's 15 pairs and 7 routes are too
few to show anything but a large change.

**Setup:** r2's last epoch, after the gate and AlpaSim 30 end, one run at a time (scripts/bench_frozen_extra.sh).
neuroNCAP has 20 official scenario-scene pairs (25 were asked for; 20 is all there are): all 20, once each, paired
with the same run of H22's Drive-JEPA (20261207T064622-a9117d, 10 runs each). Bench2Drive: P9's 30 routes, once
each, paired with P9's Drive-JEPA run (20261211T042406-8d2206).

| # | Benchmark | Metric | Baseline | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|
| P10 | neuroNCAP, 20 pairs | NCAP score | released Drive-JEPA (H22's run) | not lower (no REGRESSION) | a REGRESSION |
| P11 | Bench2Drive, 30 routes | driving score | released Drive-JEPA (P9's run) | as P9: higher, more routes better than worse, t >= 2.045 | equal or lower, or no more routes better than worse |

P7 and P8 still decide H23. P11 also says where the released weights' Bench2Drive gain came from: if r2 repeats it,
the per-path future is a likely cause; if not, it more likely came from DA-WAM's encoder and training.

## Controls

- C: the same model and training with the future off, so a gain is the future's, not the setup's.
- Same cache, logs, epochs and seed for every arm.
- At full scale, 2 seeds per arm.

## Decision rules

- If A2 > C at small scale: run C and A2 in full (2 seeds), then A3; then gate in Paddock.
- If A2 ≤ C at small scale: one more seed at small scale; if it repeats, drop and record the negative.
- (The H04 / WA-JEPA version planned as r2 was dropped on 2026-12-07: the team's base is released Drive-JEPA.)

## Selection

Checkpoints are chosen on the 21 held-out val logs (the last epoch unless val says otherwise); results are
reported on navtest, which plays no part in the choice.

## r3 and r4, follow-up 2 (added 2026-12-29, after both ran: no prediction was written for them)

r3 (anchor loss off) and r4 (future off, control C above) were trained on 22-25 Dec and benchmarked on 24-29 Dec
without a written prediction. They answer r2's open question, whether its gain is the future's, by comparison with
r2 on the same sets, not by a rule written first, so they decide nothing on their own. Read them as the control
the arms above planned and r1 did not run.

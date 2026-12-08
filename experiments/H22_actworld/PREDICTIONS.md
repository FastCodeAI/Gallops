# H22 — predictions, written before the first run

**Commit this file before anything trains.** Its commit date is the evidence that the predictions
came first; a prediction written after the result is not one. Nothing in H22 trains, so here the
rule is: committed before the first GPU run (step 0's parity check, check 4).

- **Written:** 2026-11-26, by Siddesh (structure); the predicted values are Siddesh's to fill in
  before step 1, and the commit that fills them is the one that counts.
- **Hypothesis:** On the released Drive-JEPA base, ActWorld's reranker with its three selectors picks
  better than the base's own score, with momentum on and off.

> **Added 8 Dec 2026, after every run (the only change since; nothing below it was edited):** step 1's
> values were never filled in. Siddesh decided on 30 Nov that step 1 would run without predictions, so
> the P1–P7 table and the decision rules below stay `TODO`, and step 1 is reported as measured. Steps 2
> and 3 have rules, written before their runs: the sections at the end of this file (03b9a1f, 33400ab).

## The four arms

Every arm runs the same weights: released Drive-JEPA (sha256 `740335c8…`, paddock's
`DRIVEJEPA_CHECKPOINT`) plus, in the A arms, ActWorld's `_actworld_planner` from
`actworld_navsim_v2.ckpt`. The base tensors in that file are bit-identical to ours (check 1).

| Arm | Paddock model | `ACTWORLD_RERANK` | `DRIVEJEPA_MOMENTUM` | What picks the plan |
|---|---|---|---|---|
| **D+m** | `drivejepa` (the queue's existing baselines) | — | on | base score, momentum re-score, argmax |
| **D** | `drivejepa` | — | off | base score, argmax |
| **A+m** | `actworld` | on | on | base and reranked score, momentum re-score on both, argmax, then the gain, candidate and variant selectors |
| **A** | `actworld` | on | off | as A+m, with no momentum re-score |

`actworld` with `ACTWORLD_RERANK=off` must equal `drivejepa` sample for sample (check 4); it is a
wiring check, not an arm.

## What will be measured

Baseline is the left arm of each pair; a gain is positive in the metric's better direction. All
values TODO(Siddesh).

| # | Pair | Benchmark / subset | Metric | Baseline value | Predicted change | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|---|---|
| P1 | D+m → A+m (the headline) | the gate's subsets: NAVSIM, KITScenes, nuScenes, neuroNCAP, Bench2Drive, AlpaSim | each subset's own score | the queue's D+m baselines | TODO | TODO | TODO |
| P2 | D → A (reranker alone) | as P1 | as P1 | TODO | TODO | TODO | TODO |
| P3 | D → D+m (momentum alone, base) | as P1 | as P1 | TODO | TODO | TODO | TODO |
| P4 | A → A+m (momentum alone, reranked) | as P1 | as P1 | TODO | TODO | TODO | TODO |
| P5 | interaction (A+m − D+m) − (A − D) | as P1 | as P1 | — | TODO | TODO | TODO |
| P6 | D → A | NAVSIM v1 navtest | PDMS | TODO | TODO | TODO | TODO |
| P7 | D → A | navhard (NAVSIM v2, two-stage) | EPDMS | TODO | TODO | TODO | TODO |

Every NAVSIM row (P1–P7) carries the A mark: the selectors were calibrated on navtest
(`adapted`, `selected-on-report`). The closed-loop rows are the ones that can decide the hypothesis.

## Controls

- **Wiring:** `actworld` with the reranker off against `drivejepa`, momentum off for both, same 50
  navtest tokens: trajectories must match sample for sample (check 4).
- **Base identity:** the base tensors are bit-identical to released Drive-JEPA (check 1), so a
  difference between arms is the reranker and selectors, not the weights.
- **Momentum alone:** P3 and P4 measure momentum without the reranker's change, so P1 is not
  read as the reranker's effect when part of it is momentum's.
- TODO(Siddesh): anything else, such as the gain selector's acceptance rate per arm, logged per step
  as `gain_accepted`.

## Decision rules

- If supported: TODO(Siddesh).
- If refuted: TODO(Siddesh).
- If inconclusive: TODO(Siddesh).

## Selection

Nothing is selected in H22: the weights, selectors and settings are the authors' release, used as
shipped (`navsim_v2/scripts/release_environment.sh`). The authors chose them against navtest,
which is why every NAVSIM number is marked; the gate's other benchmarks are untouched by that
choice and report it.

## Step 2 (written 6 Dec, before any step-2 run): closed loop, add-on against base, momentum on

A+m (actworld) against D+m (drivejepa), both at their model.yaml defaults with momentum on, on
AlpaSim's 30-scene set (`public_2601_30scenes`, the set of the earlier Drive-JEPA and Alpamayo
30-scene campaigns; 10 of its scenes are the gate's alpasim subset). Paired by scene, metric
`scene_score`, standard error clustered on the scene as `tools.gate compare` computes it.

**The add-on is promising if all three hold:**

1. the mean of A+m − D+m is at least **+0.03**;
2. its **t is at least 1.0**;
3. on **no scene** is A+m worse than D+m by more than **0.3**.

If either arm lost a scene, the comparison is incomplete and the rule is not applied. Only a
promising result starts the neuroNCAP stage (paddock's standard full set, D+m then A+m, compared
the same way). The bar is deliberately low (t ≥ 1.0, not significance): it decides whether to
spend about a day of closed-loop GPU time on neuroNCAP, not whether to ship.

## Step 3 (written 7 Dec, before any step-3 run): neuroNCAP, add-on against base, momentum on

Question: does ActWorld's reranker improve crash-test driving on our Drive-JEPA?

A+m (actworld) against D+m (drivejepa), both at their model.yaml defaults with momentum on, on
neuroNCAP's full official set: 20 scenario-scene pairs over 14 scenes, 10 runs each, 200 samples.
Paired by sample, metric `ncap_score` (0 to 5), standard error clustered as `tools.gate compare`
computes it.

**The reranker improves crash-test driving if both hold:**

1. the mean of A+m − D+m is at least **+0.15**;
2. its **t is at least 1.5**.

`tools.gate compare` clusters neuroNCAP on the scenario-scene pair (20 clusters). The question
names the scene, so t is also computed with the same formula clustered on the 14 scenes, and the
rule passes only if both are at least 1.5. That is the more conservative of the two readings; the
mean is the same either way. If either arm did not finish all 200 samples, the result is
incomplete and the rule is not applied.

Reported beside the rule, not part of it: the collision rate of each arm, and the result per
scenario type (frontal, side, stationary).

This follows step 2, whose AlpaSim rule failed (A+m − D+m −0.008 on 30 scenes, t −0.24), so the
bar is set higher than step 2's: t 1.5 rather than 1.0, and a mean of 0.15, 3 % of the scale.

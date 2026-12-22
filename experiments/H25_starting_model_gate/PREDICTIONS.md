# H25 — predictions, written before the first run

**Commit this file before anything trains.** Its commit date is the evidence that the predictions
came first; a prediction written after the result is not one.

- **Written:** 16 Dec 2026, by Naren, as a draft from the 19 Nov plan's step 0 and "If a step fails"
  table. **The owner confirms or edits it, and commits, before the first gate job;** that commit is the
  one that counts.
- **Hypothesis:** the Physical AI AV retrain (GC05.run2, or H20.r2, H20's history-hidden control) beats released
  Drive-JEPA at the full gate, AlpaSim gaining and nothing regressing.

H25 trains nothing: its runs are gate jobs on existing weights (`trained = []`).

## Before the first job

- Pin H20.r2's checkpoint by sha256 (`gallops experiments checkpoint`); H20's record has none, and a
  verdict about weights nobody can identify is not evidence. GC05.run2 (Physical AI AV retrain) is pinned: `29d5f9517c2e`.
- Both candidates run with momentum on and the 64° crop at 2 Hz (D16, D17), as the queue's released
  baselines do.

## What will be measured

| # | Benchmark / subset | Metric | Baseline | Predicted | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|---|
| P1 | AlpaSim, H24's 60-scene selection set (MDE 0.14, measured in `H24.alpasim-noise`; not the 30 trial scenes) | scene_score | released, momentum on | GC05.run2 +0.14 or more (GC05 measured +0.23) | GAIN | NEUTRAL, or REGRESSION |
| P2 | KITScenes, nuScenes, NAVSIM gate subsets | each benchmark's own score | released | no change | NEUTRAL or GAIN on all three | REGRESSION on any |
| P3 | Bench2Drive, neuroNCAP closed tier | driving score; NCAP score | released | no change | NEUTRAL or GAIN | REGRESSION |
| P4 | as P1–P3, for H20.r2 | as above | released | as for GC05.run2; no prediction of which is higher | as above | as above |

## Controls

Released Drive-JEPA through the same queue, same tiers, same paddock commit. GC05.run2 and H20.r2 differ in
recipe (H20.r2 retrained on cached tokens without GridMask, from a later Physical AI AV retrain that is not registered), so their difference is a
starting-point choice, not a test of either change.

## Decision rules

- **Exactly one candidate SHIPs:** it is the ladder's start, and gallops-v0.1 (a decision row with `version`).
- **Both SHIP:** start from the one with the higher AlpaSim score on the selection set only if their
  difference clears its MDE (0.14). It almost surely will not: on the 30 trial scenes H20.r2 led GC05.run2 by
  0.0734 against a 30-scene MDE of 0.187 (`H24.alpasim-noise`). Otherwise start from GC05.run2, the one with
  the longer record, unless H20.r2 leads on NAVSIM by more than its MDE.
- **Neither SHIPs, and GC05.run2 regresses on KITScenes, nuScenes or NAVSIM:** the gain is specific to
  AlpaSim's world. Start H27 from released Drive-JEPA; H27's data mix becomes essential.
- **HOLD on the closed tier with nothing regressed:** read each NEUTRAL with its MDE. Do not enlarge the
  AlpaSim set to chase a gain under 0.14: seeing 0.05 takes about 450 scenes.

## Selection

The choice between the two candidates is made on the gate subsets and H24's AlpaSim selection set. H24's
report split is not read by H25.
The 30 AlpaSim trial scenes are not used: they chose both candidates already.

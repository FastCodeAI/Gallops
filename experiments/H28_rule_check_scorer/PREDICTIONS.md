# H28 — predictions, written before the first run

**Commit this file before anything trains.** Its commit date is the evidence that the predictions
came first; a prediction written after the result is not one.

- **Written:** 16 Dec 2026, by Naren, as a draft from the 19 Nov plan's step 3, its "What each step
  should move" row and its "If a step fails" rows. **The owner confirms or edits it, and commits, before
  the first training step;** that commit is the one that counts. Sizes marked "set by the owner" depend
  on H26's count and H24's subsets.
- **Hypothesis:** a scorer trained on rule-check grades of H27's menus raises NAVSIM, AlpaSim and
  Bench2Drive, with KITScenes, nuScenes and neuroNCAP holding.

## What will be measured

Each row for recipe A (rule checks only) and recipe B (rule checks, then most human-like among the paths
that pass), against H27 with its kept scorer.

| # | Benchmark / subset | Metric | Predicted | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|
| P1 | NAVSIM, the gate's 1,000 scenarios | EPDMS | higher | GAIN | REGRESSION |
| P2 | AlpaSim, H24's 60-scene selection set (MDE 0.14) | scene_score | higher, by 0.14 or more; a smaller gain cannot be decided on AlpaSim | GAIN | REGRESSION |
| P3 | Bench2Drive gate routes | driving score | higher; its MDE is 17–38, so a NEUTRAL here decides nothing | GAIN | REGRESSION |
| P4 | KITScenes, nuScenes | picked path ADE / L2 at 3 s | no change for B; may worsen for A | NEUTRAL or GAIN | REGRESSION |
| P5 | neuroNCAP closed tier | NCAP score | no change | NEUTRAL or GAIN | REGRESSION |
| P6 | AlpaSim, every drive | stalls: a scene where the car travels under a quarter of the human's distance | no more than H27's | as many or fewer | more (rule checks over-reward braking) |

At least one of P1–P3 must gain for a recipe to be supported.

## Controls

- H27's checkpoint with its kept scorer, momentum on: the same menus, so a change is the scorer's.
- Recipe A against recipe B isolates the human-likeness tie-break.
- Stalls (P6) are counted from the drives, because H20 showed an offline pull-away rate that passed did
  not predict pull-away in the car.

## Decision rules

- **One recipe supported:** it is the ladder's model after H28; gate `--tier all`; a SHIP against the
  current version bumps it.
- **A supported, B also supported:** keep B if it holds KITScenes and nuScenes better; otherwise A.
- **KITScenes or nuScenes drop:** the safe picks are less human-like. Prefer B.
- **The car hesitates or stops (P6):** read how hard braking is graded in the labels before retraining.
- **Both recipes refuted:** keep H27's scorer with momentum; the rule-check scorer becomes a research track.

## Selection

The checkpoint is chosen on held-out graded moments (a validation slice of H26's sets), not on the gate.
The gate decides keep or drop. H24's report split is not read.

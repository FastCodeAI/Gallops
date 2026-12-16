# H27 — predictions, written before the first run

**Commit this file before anything trains.** Its commit date is the evidence that the predictions
came first; a prediction written after the result is not one.

- **Written:** 16 Dec 2026, by Naren, as a draft from the 19 Nov plan's step 2, its "What each step
  should move" row and its "If a step fails" rows. **The owner confirms or edits it, and commits, before
  the first training step;** that commit is the one that counts. Sizes marked "set by the owner" are
  left open on purpose: they depend on H25's start and H24's subsets.
- **Hypothesis:** one generator trained on every real-camera dataset draws better menus on KITScenes,
  nuScenes and NAVSIM and keeps AlpaSim.

## What will be measured

| # | Benchmark / subset | Metric | Baseline | Predicted | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|---|
| P1 | KITScenes, the gate's keyframes | best path on the menu, ADE at 3 s | H25's start | lower, by more than the MDE (set by the owner) | GAIN | NEUTRAL or worse |
| P2 | nuScenes, the gate's keyframes | best path on the menu, L2 at 3 s | H25's start | lower | GAIN | NEUTRAL or worse |
| P3 | NAVSIM, the gate's 1,000 scenarios | EPDMS of the pick | H25's start | higher | GAIN | REGRESSION |
| P4 | AlpaSim gate subset (10 scenes: catches only a drop of about 0.34, `H24.alpasim-noise`) | scene_score | H25's start | no change | NEUTRAL or GAIN | REGRESSION |
| P5 | Bench2Drive, neuroNCAP | their own scores | H25's start | may dip | (not decisive) | (not decisive; recorded) |
| P6 | every benchmark | picked path vs best path on the menu | H25's start | gap may widen | (diagnostic) | (diagnostic) |

## Controls

- **The same training on Physical AI AV alone**, same schedule, steps and seed. H20's two arms showed that
  retraining alone moved AlpaSim by 0.09 on 30 scenes (inside that pair's 30-scene MDE of 0.15, so not
  shown either way); without this arm a gain cannot be put on the mix.
- The encoder stays frozen and the scorer is H25's, unchanged, so a change in the menu is the generator's.

## Decision rules

- **Supported:** H27's checkpoint is the start for H28, whose scorer is trained on its menus.
- **Best path does not improve:** the mix dilutes each world. Rebalance once, raising the weakest
  benchmark's share, then decide.
- **AlpaSim regresses:** Physical AI AV's share is too small. Raise it once, then decide.
- **The Physical-AI-only control does as well:** the gain is retraining, not the mix. Record it, and
  carry the cheaper recipe.

## Selection

The checkpoint is chosen on held-out moments of each training dataset (a validation slice per dataset,
listed in the run's data), not on the gate. The gate decides keep or drop. H24's report split is not read;
AlpaSim training data stays off all 913 `public_2601` scenes, as GC05's did.

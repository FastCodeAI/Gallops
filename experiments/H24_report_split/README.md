# H24 — Report split for the ladder

**Owner:** Naren · **Started:** 16 Dec 2026 · **Status:** planned (enabler)

The facts are in [experiment.toml](experiment.toml). This page is the account.

## Why

The consolidation plan of 19 Nov (Siddesh) builds one model in rungs: a starting model through the full
gate ([H25](../H25_starting_model_gate/README.md)), the generator on all real-camera data
([H27](../H27_generator_real_camera_mix/README.md)), then a rule-check scorer
([H28](../H28_rule_check_scorer/README.md)). Each rung keeps or drops a change on the gate's subsets. That
is selection, and CLAUDE.md is plain about it: select on one split, report on another, because a number
chosen as the best of several reads high and cannot be corrected afterwards.

Two sets we might have used are already spent:

- **The 30 AlpaSim trial scenes** chose GC05 (Physical AI AV retrain) over two later, unregistered retrains and H05 (camera
  memory), and are the
  scenes H20's two arms were compared on.
- **The 20 "never used" AlpaSim scenes** were read by H17 (`H17.closed-loop`: 0.6353 against 0.7644).

## What it gives

Per benchmark, a scene list that:

- is disjoint from every gate subset, from GC05's and H17's AlpaSim scenes, and from every training set the
  ladder reads (record the list read, not the tier);
- is drawn at random within paddock's strata (turns, speeds, places), seed recorded;
- is large enough that the gain the ladder predicts clears its MDE (H02's method). On AlpaSim that means
  well over 10 clips: H02 put the 10-clip MDE at about 0.23 (argued), as large as GC05's whole gain;
- is committed before H25 runs, and read once, by the final model and its starting model together.

## Decision

None yet. When the lists are committed, a decision row records them and the seed.

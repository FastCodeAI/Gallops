# H26 — Count graded moments

**Owner:** Siddesh (proposed), with Navvrat · **Started:** 16 Dec 2026 · **Status:** planned (enabler)

The facts are in [experiment.toml](experiment.toml).

## Why

Step 1 of the consolidation plan of 19 Nov. The rule-check scorer ([H28](../H28_rule_check_scorer/README.md))
learns a grade per candidate path, and a grade needs a map and the other road users. Human paths exist in
every dataset; grades exist only where both are available. The plan expects NAVSIM, Bench2Drive and the
Physical AI AV simulator subset (about 1,600 clips) to have both. GC05's grader
(`03_grade_candidates`) and H04's sub-score labels are the two graders already in the repository.

## What it gives

Per dataset and split: moments with a usable map, moments with other road users' boxes, moments with both,
and the scene list each count was read from. Also the overlap of each with H24's report split, which must
be zero.

## Decision

None yet. If the count outside NAVSIM is small, H28 trains its scorer on NAVSIM and Bench2Drive only.

# H27 — Generator: all real-camera data

**Owner:** Siddesh (proposed) · **Started:** 16 Dec 2026 · **Status:** planned (hypothesis)

The facts are in [experiment.toml](experiment.toml); the predictions in [PREDICTIONS.md](PREDICTIONS.md).

## Why

Step 2 of the consolidation plan of 19 Nov, option A of its generator recipe. GC05 retrained the
generator on 127,000 Physical AI AV moments and lifted AlpaSim from 0.5433 to 0.7697 on 30 scenes; GC04
did the same on Bench2Drive. Each learned one world and was measured only there. GC01 found that on
KITScenes the best of the 32 candidates is already 0.37 m from the human path while the pick is 2.36 m
away (D01), so the generator's menu is judged by its best path, and the scorer, retrained in H28, by its pick.

The generator goes first because the scorer must be trained on the menus it will see.

## Plan

From H25's starting model: encoder frozen, scorer kept, generator trained on Physical AI AV, nuPlan/NAVSIM,
nuScenes and KITScenes together; beside it, the same schedule on Physical AI AV alone. Bench2Drive's data
(option B) is added only if Bench2Drive is still low after H28.

## Decision

None yet.

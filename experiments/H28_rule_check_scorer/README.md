# H28 — Rule-check scorer on new menus

**Owner:** Navvrat (proposed), with Siddesh · **Started:** 16 Dec 2026 · **Status:** planned (hypothesis)

The facts are in [experiment.toml](experiment.toml); the predictions in [PREDICTIONS.md](PREDICTIONS.md).

## Why

Step 3 of the consolidation plan of 19 Nov. Every track found the scorer to be the weak part (D11). Of the
scorer targets tried, closest to the human broke driving (H07.exp3, GC01), the simulator's grade did not
help (a Physical AI AV retrain trained on the simulator's grade, per the 19 Nov plan; not in this
registry), and rule checks are the one that has not regressed a benchmark at the
gate (H04, HOLD on 20 Nov). That evidence is on the 4-camera stack, with pick weights tuned on the logs that
chose that version, so this is the real test on the single front camera. GC05's scorer diagnosis
(`08_scorer_diagnosis`) found the map-dependent checks readable from front-camera features, which says it
can work; H18 (FAIL on NAVSIM) is the warning that a richer target can cost NAVSIM.

## Plan

From H27's checkpoint: generator and encoder frozen; the scorer trained on rule-check grades of H27's own
menus, on H26's graded moments; recipes A and B side by side; momentum on at pick time.

## Decision

None yet.

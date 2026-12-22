<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H28 · A scorer trained on rule-check grades of the new generator's menus picks safer paths on the single front camera

**Navvrat, Siddesh** · KITScenes, nuScenes, NAVSIM, AlpaSim, Bench2Drive, neuroNCAP · 📝 planned · 16 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

**Builds on:** [H27](../H27_generator_real_camera_mix/CARD.md), [H26](../H26_graded_moments/CARD.md), [H04](../H04_subscore_scorer_navsim/CARD.md), [H18](../H18_fact_scorer_navsim_lead/CARD.md)

## Question

Which target should the scorer learn on the single front camera? Closest to the human won KITScenes and nuScenes and broke driving (H07.exp3: gate FAIL; GC01: never picks a stop). Rule checks held NAVSIM and raised Bench2Drive on the 4-camera stack (H04, gate HOLD), with pick weights tuned on the logs that chose that version; a richer fact target cost NAVSIM (H18, gate FAIL). GC05's scorer diagnosis found the map-dependent checks readable from front-camera features. Does a rule-check scorer, trained on H27's menus with the generator frozen, lift the closed-loop benchmarks without costing the open-loop ones?

## Hypothesis

Trained on rule-check grades of H27's menus (H26's graded moments), generator and encoder frozen, momentum on at pick time, the scorer raises NAVSIM, AlpaSim and Bench2Drive against H27 with its kept scorer, and KITScenes, nuScenes and neuroNCAP hold. Two recipes are run side by side: (A) rule checks only; (B) rule checks first, then the most human-like among the paths that pass. Refuted for a recipe if any benchmark REGRESSES or if none of NAVSIM, AlpaSim and Bench2Drive gains; if both recipes are refuted, H27's scorer with momentum stays and the rule-check scorer becomes a research track.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

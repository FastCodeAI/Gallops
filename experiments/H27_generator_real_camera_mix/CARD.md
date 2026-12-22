<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H27 · One generator trained on every real-camera dataset draws better menus on KITScenes, nuScenes and NAVSIM and keeps AlpaSim

**Siddesh** · KITScenes, nuScenes, NAVSIM, AlpaSim, Bench2Drive, neuroNCAP · 📝 planned · 16 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

**Builds on:** [H25](../H25_starting_model_gate/CARD.md), [GC05](../GC05_physicalai_retrain/CARD.md), [GC04](../GC04_bench2drive/CARD.md)

## Question

Each generator retrain so far learned one world: Physical AI AV (GC05) lifted AlpaSim, Bench2Drive's data lifted Bench2Drive (GC04), and neither was run on the other benchmarks. Does one generator trained on all real-camera data (Physical AI AV, nuPlan/NAVSIM, nuScenes, KITScenes), from H25's starting model with its scorer kept, draw menus whose best path is closer to the human on every open-loop benchmark without losing AlpaSim?

## Hypothesis

Retraining the generator alone on the real-camera mix, encoder frozen and scorer kept, brings the best path on the menu closer to the human on KITScenes and nuScenes and raises NAVSIM, while AlpaSim holds. A small drop in the picked path is expected and is H28's to fix. Refuted if the best path on the menu does not improve on KITScenes and nuScenes beyond their MDE, or if AlpaSim REGRESSES; and if the same training on Physical AI AV alone does as well, the gain is retraining, not the mix.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

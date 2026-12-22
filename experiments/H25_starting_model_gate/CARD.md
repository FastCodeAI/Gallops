<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H25 · The consolidation ladder starts from the Physical AI AV retrain: GC05 or H20's control beats released Drive-JEPA at the full gate

**Siddesh, Naren** · KITScenes, nuScenes, NAVSIM, AlpaSim, Bench2Drive, neuroNCAP · 📝 planned · 16 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

**Builds on:** [GC05](../GC05_physicalai_retrain/CARD.md), [H20](../H20_motion_history/CARD.md)

## Question

Which model does the ladder build on? The two strongest AlpaSim numbers on record were never through the full gate: GC05.run2 (Physical AI AV retrain, 0.5433 → 0.7697 on 30 scenes) and H20's history-hidden control (H20.r2, 0.8431 against its starting model's 0.7527 on the same 30 scenes, no rule written for it). Both were chosen on those 30 scenes, and neither has been run on KITScenes, nuScenes, NAVSIM, Bench2Drive or neuroNCAP. If either SHIPs against released Drive-JEPA it earns gallops-v0.1, the first version.

## Hypothesis

The Physical AI AV retrain keeps its AlpaSim gain on scenes it was not chosen on and costs nothing elsewhere: at the full gate (quick and closed tiers) GC05.run2 gains on AlpaSim against released Drive-JEPA with no benchmark regressing, and so does H20.r2. Refuted for a candidate if any benchmark REGRESSES, or if its AlpaSim gain is NEUTRAL on H24's 60-scene AlpaSim selection set (MDE 0.14, `H24.alpasim-noise`). If GC05.run2 regresses on KITScenes, nuScenes or NAVSIM, the gain is specific to AlpaSim's world and the ladder starts from released.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

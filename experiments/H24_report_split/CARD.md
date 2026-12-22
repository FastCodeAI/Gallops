<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H24 · A report split per benchmark, drawn before the consolidation ladder and opened once, on its final model; and AlpaSim's measured noise

**Naren** · KITScenes, nuScenes, NAVSIM, AlpaSim, Bench2Drive, neuroNCAP · ⏳ running · 16 Dec 2026 · enabler

[← all experiments](../README.md#enablers) · [the account](README.md) · [experiment.toml](experiment.toml)

**Builds on:** [H02](../H02_smallest_valid_gate/CARD.md)

## Question

Which scenes, per benchmark, stay unread until the consolidated model is final, and how many AlpaSim scenes does a rung need to see the gain it predicts? Every rung of the ladder (H25, H27, H28) chooses on the gate's subsets, so after a few rungs the final number on those subsets is a maximum over choices and reads high; that cannot be corrected afterwards. And H02's AlpaSim MDE (about 0.23 on 10 scenes) was argued, never measured.

## Hypothesis

Not a claim: an enabler. It gives, per benchmark, a committed list disjoint from every gate subset and from every AlpaSim scene a record drove, and AlpaSim's paired noise measured from the per-scene tables already committed. Done when every list is committed, the KITScenes gate decides on the half it keeps, and no rung's record reads a report list.

## Predictions

⚠️ Not pre-registered: an enabler; it measures noise from tables already committed and draws lists, and claims nothing that could have been predicted

## What we learned

AlpaSim is noisier than H02 argued. From 15 pairs of checkpoints driven on the same scenes (380 paired scene differences, H20 and H17), the per-scene difference has a pooled spread of 0.379, so the gate's 10 scenes detect only about 0.34, not 0.23; 30 scenes detect 0.19, 60 detect 0.14, 120 detect 0.10. Seeing a 0.05 gain takes about 450 scenes. AlpaSim repeats a drive exactly (H20's starting model on 30 scenes, two experiments apart: largest difference 5e-7), so all of this is scene-to-scene spread, not seed noise. One consequence for the ladder: H20.r2 (history-hidden control), 0.0734 above GC05.run2 (Physical AI AV retrain) on 30 scenes, is well inside that pair's 30-scene MDE of 0.187; it is not shown to be the better starting model. Drawn on 17 Dec, seed 20261217: AlpaSim report 120 scenes and a separate 60-scene selection set, from the 862 of public_2601 no record drove; NAVSIM all 11,128 navtest scenarios outside the gate; nuScenes all 4,119 val keyframes outside the gate; Bench2Drive 40 of the 213 routes outside the gate; KITScenes 103 val keyframes from 58 of 117 val scenes; neuroNCAP runs 1-10 of all 20 official pairs.

## Runs

| Run | Started from | Trained | Data | Code | Checkpoint |
|---|---|---|---|---|---|
| **H24.alpasim-noise**<br>AlpaSim's paired noise, measured from per-scene scores already committed (H20, H17) | — | — | — | — | — |
| **H24.draw**<br>the report split per benchmark and the AlpaSim selection set, drawn once | — | — | — | — | — |

- **H24.alpasim-noise:** Cost: CPU, seconds. Reads H20's 30-scene table (06_closed_loop_30_scenes/REPORT.md) and H17's 12-, 18- and 20-scene tables, nothing else. Five checkpoints (GC05.run2; H17's and H20's starting model, a later unregistered Physical AI AV retrain; H17 memory carried and reset, H20.r1 and H20.r2), every pair with at least 10 shared scenes. MDE = 2.80 x spread / sqrt(n): two-sided 5%, 80% power, H02's standard. The scores pile up at 0 and 1, so the normal approximation is rough below about 20 scenes; the numbers size a test, they do not grade one. Per-pair numbers in tables/alpasim_noise.json.
- **H24.draw:** Seed 20261217, one generator per benchmark. A simple random draw, not stratified: the gate subsets weigh rare driving more on purpose, the report split estimates the full benchmark. Drawn lists and counts in report_split/ (summary.json); NAVSIM and nuScenes are a rule (all outside the gate), kept as a count and sha256. Inputs: paddock's gate subsets (tools/gate_smoke/*.toml at 6d4b02e1), AlpaSim's suite table, a full navtest run (12,146 scenarios) and a full nuScenes val run (5,119 keyframes) of released Drive-JEPA, and bench2drive220.xml.

## Results

★ marks the headline.

| Run | Result | Baseline | Strength | Source |
|---|---|---|---|---|
| H24.alpasim-noise ★ | AlpaSim MDE, 10 scenes (paired, 80% power, two-sided 5%) 0.23 → **0.336** (n=380 paired scene differences)<br>15 checkpoint pairs; pooled spread of the per-scene difference 0.379; AlpaSim repeats a drive to 5e-7 | H02's argued figure | ●●○○ moderate | tables/alpasim_noise.json |
| H24.alpasim-noise | AlpaSim MDE, 60 scenes (the ladder's selection set) 0.137 (n=380 paired scene differences) | — | ●●○○ moderate | tables/alpasim_noise.json |
| H24.alpasim-noise | AlpaSim MDE, 120 scenes (the report split) 0.097 (n=380 paired scene differences) | — | ●●○○ moderate | tables/alpasim_noise.json |
| H24.alpasim-noise | AlpaSim H20.r2 (history-hidden control) minus GC05.run2 (Physical AI AV retrain), 30 scenes, against that pair's 30-scene MDE 0.0734 (n=30 scenes)<br>MDE 0.187 for this pair at 30 scenes: not distinguishable | — | ●●○○ moderate · selected-on-report | tables/alpasim_noise.json |

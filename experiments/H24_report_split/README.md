# H24 — Report split for the ladder

**Owner:** Naren · **Started:** 16 Dec 2026 · **Status:** running (enabler)

The facts are in [experiment.toml](experiment.toml). This page is the account.

## Why

The consolidation plan of 19 Nov (Siddesh) builds one model in rungs: a starting model through the full
gate ([H25](../H25_starting_model_gate/README.md)), the generator on all real-camera data
([H27](../H27_generator_real_camera_mix/README.md)), then a rule-check scorer
([H28](../H28_rule_check_scorer/README.md)). Each rung keeps or drops a change, and that raises two
problems:

1. **The tests may be too small to see the gains.** H02 put AlpaSim's 10-scene MDE at about 0.23, argued
   from past swings, never measured.
2. **Choosing on the same scenes inflates them.** A number chosen as the best of several reads high, and
   that cannot be corrected afterwards. CLAUDE.md: select on one split, report on another.

## 1. AlpaSim's noise, measured (`H24.alpasim-noise`)

[scripts/alpasim_noise.py](scripts/alpasim_noise.py) reads the per-scene tables H20 and H17 already
committed: five checkpoints, 15 pairs, 380 paired scene differences. AlpaSim repeats a drive exactly
(H20's and H17's starting model, a later unregistered Physical AI AV retrain, driven on the same 30
scenes by both experiments: largest difference 5e-7), so the spread of
a per-scene difference is all scene-to-scene, not seed noise.

| Scenes | Smallest change detectable (80% power, two-sided 5%) |
|---:|---:|
| 10 (the gate) | 0.34 |
| 30 | 0.19 |
| 60 (the selection set below) | 0.14 |
| 120 (the report split below) | 0.10 |
| about 450 | 0.05 |

The gate's 10 scenes catch only a drop of about a third of the score. And H20's control, 0.0734 above
GC05.run2 (Physical AI AV retrain) on 30 scenes, is well inside that pair's 30-scene MDE (0.187): it is not shown to be better.

## 2. The lists, drawn once (`H24.draw`)

[scripts/draw_report_split.py](scripts/draw_report_split.py), seed 20261217, 17 Dec 2026. A simple random
draw, not stratified: the gate subsets weigh rare driving more on purpose, while a report number should
estimate the whole benchmark.

| Benchmark | Report split | Left out | sha256 of the list |
|---|---|---|---|
| AlpaSim | [120 scenes](report_split/alpasim.txt) of `public_2601` | the 51 any record drove (gate's 10, the 30 trial scenes, H17's 20 and their swaps) | `a5bee7ee6b55` |
| NAVSIM | 11,128 scenarios: all of navtest outside the gate (a rule; no list stored) | the gate's 1,018 | `b409a3437288` |
| nuScenes | 4,119 keyframes: all scored val outside the gate (a rule; no list stored) | the gate's 1,000 | `47ea312411c6` |
| Bench2Drive | [40 routes](report_split/bench2drive.txt) | the gate's 7 | `b1bc48adfd66` |
| KITScenes | [103 val keyframes](report_split/kitscenes.txt), from 58 of 117 val scenes | the other 59 scenes; `overlap_train_val` | `bd0524e42dc1` |
| neuroNCAP | runs 1–10 of all 20 official pairs | run 0, which the gate reads | — |

Beside them: an AlpaSim **selection set** of [60 scenes](report_split/alpasim_selection.txt) (`ee522a8ba667`)
for any rung that must choose on AlpaSim, and [40 replacements](report_split/alpasim_replacement_order.txt), in
the order they are used when a scene cannot run (`680227fce1fb`). For NAVSIM and nuScenes the hash is of the
sorted ids, one a line, so anyone can check they computed the same set. Counts are in [summary.json](report_split/summary.json).

## Rules for every rung

- **No rung reads a report list.** It is read once, by the final model and its starting model together.
- **Decide on the benchmark that can see the gain.** Name it, the gain expected and the subset's MDE in
  PREDICTIONS.md before training. NAVSIM's gate subset sees about 0.0035 EPDMS (H02), far smaller than
  any rung's expected move; AlpaSim's 10 scenes only catch a collapse.
- **A rung that must choose on AlpaSim uses the 60-scene selection set** (MDE 0.14), never the 30 trial
  scenes, which chose GC05.run2 already. A predicted AlpaSim gain under 0.14 cannot be decided on AlpaSim at
  all; say so in the predictions and decide elsewhere.
- **Training stays off the AlpaSim suite.** GC05 kept all 913 of `public_2601` out of training
  (08_scorer_diagnosis, "exam overlap"); H27 and H28 must do the same.

## Still to do

- **KITScenes needs a paddock change.** The gate runs all 223 keyframes, so the report half above is
  currently read by every gate. Paddock's `tools/gate_smoke/kitscenes.toml` must decide on the other 83 val
  keyframes only. Until then, a rung's KITScenes verdict reads the report half too.
- **Check the AlpaSim scenes download and run**, in list order; swap any that cannot from the replacement
  order, in its own commit that says why.
- When both are done, a decision row records the lists and the seed, and H24 is done.

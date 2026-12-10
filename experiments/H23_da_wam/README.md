# H23 — Per-path future latents for the scorer (DA-WAM)

**Owner:** Mitish · **Started:** 2026-12-07 · **Status:** running

The facts — runs, data, checkpoints, results, gate verdicts — live in
[experiment.toml](experiment.toml) and are rendered into the repository README. This page is the
account: why, what was done, what it showed, and what was decided.

Registered as H22 and renumbered to H23 (be5f649), because Siddesh's ActWorld record (PR #43) reached H22 first.
r1's run folders keep the old name.

## Why

Released Drive-JEPA's scorer judges all 32 candidate paths from the same scene features. It never sees what each
path would lead to. DA-WAM (arXiv 2608.19085) predicts a short future latent for each path (0.5 s ahead) and
scores the path on it. Its authors report NAVSIM v1 PDMS 93.7, the same as Drive-JEPA's own 93.7, and leave
Drive-JEPA out of their closed-loop table. The question for us is whether it drives better than our base,
above all in closed loop.

## What was done

- **H23.released:** the authors' weights, unchanged, against released Drive-JEPA through paddock's gate
  (`--tier all`), then on AlpaSim's 30 scenes, the set the prediction names. A paddock adapter (`dawam`) was
  written for it; a copy is in [paddock/](paddock/). One input bug was found and fixed before the recorded run:
  the car's lateral velocity and acceleration were sent as 0. After the fix, our input matched DA-WAM's own
  dataloader on 40 of 40 NAVSIM scenes.
- **H23.r1:** the paper's recipe trained by us on 10 % of navtrain (A2, then the safety round A3), as a cheap
  filter. Its control arm was stopped when the team's base became released Drive-JEPA.
- **H23.r2:** the idea alone. Released Drive-JEPA is loaded and frozen, and only DA-WAM's two new parts
  (future predictor and scorer, 13.3 M parameters) train on all of navtrain. The 32 paths stay Drive-JEPA's own,
  so any change comes from the pick. The training cache is built; training waits for the shared GPU.
- **Bench2Drive beyond 7 routes:** the 7-route gate pair is too small to see anything (MDE 63.8). An
  exploratory 20-route comparison led to a fresh 30-route run of both models, its rule (P9) written first.

## What it showed

Measured, released weights against released Drive-JEPA (paired; t clustered on the independent unit):

| Benchmark | Drive-JEPA | DA-WAM | t | MDE | Gate |
|---|---:|---:|---:|---:|---|
| NAVSIM v2 EPDMS (126 logs) | 0.857 | 0.795 | −5.47 | 0.032 | REGRESSION |
| KITScenes ADE, m (117 scenes) | 2.517 | 2.120 | 1.83 | 0.612 | NEUTRAL |
| nuScenes L2, m (143 units) | 2.431 | 2.382 | 0.42 | 0.335 | NEUTRAL |
| neuroNCAP 15 (0–5) | 3.68 | 3.00 | −1.04 | 1.97 | NEUTRAL |
| Bench2Drive 7 (driving score) | 51.8 | 65.4 | 0.72 | 63.8 | NEUTRAL |
| AlpaSim 10 | 0.498 | 0.444 | −0.66 | 0.258 | NEUTRAL (driver_profile allowed) |
| **AlpaSim 30** (the prediction's test) | 0.571 | 0.488 | −1.24 | 0.194 | not a gate pair |

- **The gate FAILs** on NAVSIM. The loss is mostly lane keeping (0.960 to 0.903) and driving direction
  (0.986 to 0.928). It is far beyond the MDE, so it is not chance.
- **The prediction is refuted for the released weights:** on AlpaSim 30 it is lower, with 9 scenes better and
  9 worse. Off-road rose from 10 % to 17 % of scenes, and at-fault crashes from 10 % to 13 %.
- **Bench2Drive is the one closed-loop test that leans to DA-WAM:** 20 routes 44.9 to 55.3 (t 1.17, not
  significant, exploratory). The 30-route run decides whether that lean holds.
- **Our small model (r1, A3)** loses on NAVSIM (0.741) and ties on KITScenes and nuScenes, as expected from a
  tenth of the data.

Argued, not measured: the released weights differ from Drive-JEPA in more than the future (V-JEPA 2.1 with LoRA,
their own training), so these runs test the paper's model, not the idea on our base. r2 tests the idea.

## Decision

None yet. The gate FAILs the released weights, so they are not adopted. Still running: Bench2Drive 30 (P9) and
r2's training (P7, P8). If r2 is flat or worse, H23 closes as negative; if it passes, the safety round, then the
full recipe.

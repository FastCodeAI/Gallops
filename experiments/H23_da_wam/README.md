# H23 — Per-path future latents for the scorer (DA-WAM)

**Owner:** Mitish · **Started:** 2026-12-07 · **Status:** done, closed 13 Dec 2026 (D27) and again after follow-up 2
on 29 Dec 2026 (D28): negative. The gain does not come from the predicted future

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

- **The authors' released weights** (not a run here: they train nothing, so their results are paddock's, in
  paddock PR #260): unchanged, against released Drive-JEPA through paddock's gate (`--tier all`), then on
  AlpaSim's 30 scenes, the set the prediction names. A paddock adapter (`dawam`) was written for it; a copy is in
  [paddock/](paddock/). One input bug was found and fixed before the recorded run: the car's lateral velocity and
  acceleration were sent as 0. After the fix, our input matched DA-WAM's own dataloader on 40 of 40 NAVSIM scenes.
- **H23.r1:** the paper's recipe trained by us on 10 % of navtrain (A2, then the safety round A3), as a cheap
  filter. Its control arm was stopped when the team's base became released Drive-JEPA.
- **H23.r2, the frozen model:** released Drive-JEPA is loaded and frozen, and only DA-WAM's two new parts (future
  predictor and scorer, 13.3 M parameters) train, on all of navtrain for 10 epochs. The scorer starts from
  Drive-JEPA's own scorer weights plus DA-WAM's new ones. The paths come from Drive-JEPA's own frozen planner;
  training can change only which one is picked. The launcher held 22 GB of the shared GPU for the whole run
  (32.7 GPU hours), not only at validation's peak, so a colleague's job that grew was the one refused; `small.sh`
  now reserves only with an explicit, agreed opt-in.
- **More closed-loop routes:** the gate's 7 Bench2Drive routes are too few to see anything (MDE 63.8). 13 more
  routes gave a tie (20 routes, exploratory), so both models drove fresh runs over the gate's seeded 30, 20 of
  them seen in the exploratory look, with the rule written first (P9). r2 later drove the same 30 (P11) and neuroNCAP's 20 pairs (P10).
- **Follow-up 2, after the first close (r3, r4):** r2 trained again on the same cache, epochs, seed and code, once
  with DA-WAM's anchor loss off (r3; the future predictor stays on, since the loss runs only through it) and once
  with the future off as well (r4). With the future off the model builds Drive-JEPA's own scorer, so r4 is released
  Drive-JEPA with its scorer trained 10 more epochs on navtrain: the control C that r1 planned and never ran. Both
  drove the sets r2 drove. No prediction was written for them first (PREDICTIONS.md says so); they are read against
  r2. Each run was stopped once (r3 by a NAS read error, r4 when benchmarks beside it filled the server's memory) and
  continued from its last checkpoint (`RESUME_CKPT`).

## What it showed

Measured, against released Drive-JEPA (paired; t clustered on the independent unit):

| Benchmark | Drive-JEPA | Released DA-WAM | t | Frozen model (r2) | t | r2's verdict |
|---|---:|---:|---:|---:|---:|---|
| **AlpaSim 30** (decides H23) | 0.571 | 0.488 | −1.24 | **0.683** | 2.04 | NEUTRAL, just short |
| **Bench2Drive 30** | 40.9 | 56.2 | 2.20 | **55.1** | 2.49 | GAIN |
| neuroNCAP 20 (0–5) | 4.01 | not run | | 3.79 | −0.63 | NEUTRAL |
| NAVSIM v2 EPDMS | 0.857 | 0.795 | −5.47 | 0.833 | −3.60 | **REGRESSION** |
| KITScenes ADE, m | 2.517 | 2.120 | 1.83 | 1.619 | 4.67 | GAIN |
| nuScenes L2, m | 2.431 | 2.382 | 0.42 | 2.157 | 2.42 | GAIN |
| neuroNCAP 15 (0–5) | 3.68 | 3.00 | −1.04 | 3.39 | −0.63 | NEUTRAL |
| Bench2Drive 7 | 51.8 | 65.4 | 0.72 | 61.9 | 0.51 | NEUTRAL |
| AlpaSim 10 | 0.498 | 0.444 | −0.66 | 0.580 | 0.57 | NEUTRAL (driver_profile allowed) |

The small sets (7, 10, 15) are the gate's; each sits inside the larger set, which is the one to read. The released
weights' column is paddock's result (paddock PR #260), shown here because it is why r2 was built.

- **The frozen model passed all four of its rules.** AlpaSim 30 (P7): 12 scenes better, 14 the same, 4 worse.
  neuroNCAP 15 and Bench2Drive 7 (P8) and neuroNCAP 20 (P10): no regression. Bench2Drive 30 (P11): 17 better,
  7 the same, 6 worse.
- **The gate still FAILs it, on NAVSIM v2 alone.** Time to collision and comfort are worse beyond chance, and
  progress is better: it drives a little more boldly. nuScenes comfort is worse too.
- **The closed-loop gains are mostly progress.** On AlpaSim 30 and Bench2Drive 30, progress rose beyond chance;
  crashes and off-road did not change beyond chance.
- **The released weights** fail the gate on NAVSIM and their AlpaSim rule (P5: 9 scenes better, 9 worse), but gain
  on Bench2Drive 30 (P9: 16 better, 7 the same, 7 worse).
- **Our small model (r1, A3)** loses on NAVSIM (0.741) and ties on KITScenes and nuScenes, as expected from a
  tenth of the data.

### Follow-up 2: what turning the parts off did

| Benchmark | Drive-JEPA | r2: future + loss | r3: future, no loss | r4: no future, no loss |
|---|---:|---:|---:|---:|
| **AlpaSim 30** | 0.571 | 0.683 (t 2.04) | 0.642 (t 1.71) | 0.630 (t 0.93) |
| **Bench2Drive 30** | 40.9 | 55.1 (GAIN) | 53.5 (GAIN) | **56.2 (GAIN)** |
| neuroNCAP 20 (0–5) | 4.01 | 3.79 | 3.59 | **4.11** |
| KITScenes ADE, m (whole run) | 2.491 | 1.583 (GAIN) | 1.626 (GAIN) | **1.568 (GAIN)** |
| nuScenes L2, m | 2.431 | 2.157 (GAIN) | 1.968 (GAIN) | **1.933 (GAIN)** |
| NAVSIM v2 EPDMS (newer baseline) | 0.903 | not run on this baseline | 0.895 (NEUTRAL) | 0.896 (NEUTRAL) |

r2's KITScenes cell is its whole run in paddock #260 (20261213T052847-987c7e), not the gate subset in its record. Each cell is paired with released Drive-JEPA; a verdict is named where the pair is a GAIN or REGRESSION, and the rest
are NEUTRAL. The NAVSIM row uses the gate manifest's newer Drive-JEPA run (0.903), so it cannot be set beside r2's
0.833, which was paired with the older one (0.857).

- **With the future off, nothing gets measurably worse.** Paired with r2 directly, r4 is within noise on every
  closed-loop set: lower on AlpaSim 30 (0.683 to 0.630, t −1.34), higher on Bench2Drive 30 (t 0.17) and neuroNCAP 20
  (t 1.23). r3, the loss off alone, is the lowest of the three on Bench2Drive and neuroNCAP (not paired with r2). The
  future predictor and the anchor loss add nothing these sets can see.
- **What r2 gained, r4 gains too:** Bench2Drive 30 (t 2.78), KITScenes and nuScenes. On AlpaSim 30 neither clears
  the bar against Drive-JEPA (r2 t 2.04, r4 t 0.93). r4 shows the same pattern of more
  progress and less comfort on NAVSIM and nuScenes. It comes from training Drive-JEPA's scorer 10 more epochs on
  navtrain.

## What this does not show

- **That predicting the future causes the gain.** At the first close this was open. Follow-up 2 answered it: with the
  future off (r4) the Bench2Drive and open-loop gains are still there, and r4 is within noise of r2 everywhere, so a
  better-trained scorer explains them.
- **That the gain is DA-WAM's parts alone.** Paddock's two adapters differ: DA-WAM's keeps the car's sideways
  velocity and acceleration in the input, as NAVSIM's own data does, where Drive-JEPA's sets both to zero; and
  Drive-JEPA runs with its momentum-aware selection on, which DA-WAM does not have. Either could move the scores.
  PREDICTIONS.md's "only the pick can change" holds for training, not for this comparison.
- **That each prediction came first, to an outsider.** Each was committed before its runs (P7 and P8 in 0ac1314, P9 in
  f82fc76, P10 and P11 in 3e4965b and 64f45a5), but the branch was not pushed until this record's PR, so the order
  rests on local commit dates.
- **How stable it is.** One training run (seed 0) per arm and one drive per route. Both Bench2Drive 30 gains share one
  Drive-JEPA run, so if that run was unlucky, both look better than they are.

## Decision

**After follow-up 2: negative** (Mitish, 29 Dec 2026; D28 in `experiments/decisions.toml`). By the rule, r2's gate
FAIL on NAVSIM v2 stands. Follow-up 2 explains the rest: scoring each path on its predicted future is not what improved
the frozen model, since r4, with the future and the anchor loss off, is within noise of r2 on every set it was paired
with r2 on. DA-WAM's future predictor is not taken further. Whether r2 still loses on NAVSIM under paddock's fixed
NAVSIM scoring (#258, which r3's and r4's runs have and r2's does not) is not known. What did help, training Drive-JEPA's own
scorer longer on navtrain, is a separate claim; if the team wants it, it needs its own hypothesis, a second seed and
the gate.

The first close, kept for the record:

**Not adopted, but the frozen model can be considered for the future final architecture, after follow-ups 1
and 2** (Mitish, 13 Dec 2026, reworded
22 Dec after review; D27 in `experiments/decisions.toml`).

- The gate FAILs the frozen model on NAVSIM v2, and the regression stands (t −3.60, beyond its MDE of 0.019, on
  126 logs). [docs/experiments.md](../../docs/experiments.md#deciding) says not to build on such a checkpoint, so
  the base does not change and nothing builds on r2.
- **Why not negative:** the closed-loop rules all passed, and Bench2Drive 30 gained. But the deciding test,
  AlpaSim 30, is a tie by the gate's own reading (t 2.0448 against 2.045), the two adapters feed different inputs,
  and there is no future-off control and only one seed. That is an open question, not a refutation: the registry's
  word for it is `inconclusive`.
- **Why not positive:** that needs a SHIP.
- The released weights are not adopted.

PREDICTIONS.md planned the safety round if P7 and P8 passed. It was not run; H23 closes first, and it is follow-up 3.

Possible follow-ups, each its own run or hypothesis:

1. Drive-JEPA with the same inputs as the frozen model, on AlpaSim 30 and Bench2Drive 30: no training needed, and it
   says whether the gain is DA-WAM's at all. Still open; it now bears on r4 as much as on r2.
2. The frozen model trained with the future off (control C), on the same sets. Done: r3 and r4 (above).
3. The safety round, aimed at the NAVSIM loss; then the gate again.

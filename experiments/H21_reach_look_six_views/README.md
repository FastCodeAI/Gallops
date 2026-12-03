# H21 — Reach look: one planner that proposes and judges, over 6 views × 4 frames

**Owner:** Navvrat · **Started:** 25 Nov 2026 (spec), trained 26 Nov – 2 Dec · **Status:** running — gated by hand,
FAIL against released Drive-JEPA on NAVSIM, nuScenes and neuroNCAP's closed loop; no paddock ref carries its adapter
(hypothesis)

The facts are in [experiment.toml](experiment.toml), and what is off the repository is in [POINTERS.md](POINTERS.md).
This page is the account. The spec the run followed is [specs/run3c_v33_spec.md](specs/run3c_v33_spec.md), Navvrat's
v3.3 of 26 Nov, verbatim, with the run notes kept while it ran at its end.

## Why

The fact-scorer model ([H18](../H18_fact_scorer_navsim_lead/README.md), called Run 3B while it ran) fails closed loop.
The spec's hypothesis is that, in ordinary states where a clean path still exists, its facts and proposals work from
path shape and ego motion, not from the scene: the other cars and the road rules. This run builds a planner that has to
read the scene to predict its facts, and looks further around each waypoint, on all six cameras and four frames. The
spec sets no pass marks: every number goes next to H18's, and Navvrat decides.

## What was done

The reach-look model (`H21.reach-look`, called Run 3C v3.3 while it ran):

- **Encoder:** WA-JEPA ViT-L, base frozen, with a fresh LoRA (rank 32 on Q and V of all 24 blocks, B = 0). Six cameras
  (NAVSIM F0, L0, R0, L1, R1, B0; LEAD's six), four frames (t − 1.5, − 1, − 0.5 s, t) as two tubelets, 512 × 256.
  Every token carries its true ray through the camera's distortion and a time-slice embedding.
- **Planner:** 32 paths × 8 waypoints, 4 rounds through one shared block. Each round decodes absolute poses, then looks
  per waypoint: a footprint look (H18's) and a **reach look**, 8 heads of points on a disc that grows with time
  (r0 3 m, v_max 18 m/s, 32 points at 4 s), each a pillar from 0.5 to 14 m so traffic-light heads are sampled.
- **Facts:** per waypoint, 6 hazards (hit, off road, wrong way, red light, stop sign, left the route) as "has it
  happened by t", and lane offset, closeness and cut-in braking as values. Hit, closeness, cut-in braking and off road
  see no pose code (gate 1), and loss A trains them on the double difference of matched scene pairs (gate 2), so path
  shape alone cannot predict them.
- **Pick:** not trained. The score multiplies the six gates and averages progress, TTC ok, lane ok and comfort with
  the spec's default numbers (from the rulebooks); the pick is the highest score among the 32. The spec fits these
  numbers after training (Part 5b) and locks them before its benchmarks; that has not been done.
- **Data:** H18's: 98,831 NAVSIM and 116,069 LEAD training samples, 32 of each per batch as matched pairs, with rule
  pairs for red lights and stop signs. Facts are labelled live for every proposed path; 0 label errors over the run.
- **Training:** 23,506 steps (7 passes), 26 Nov to 2 Dec, in three segments after a box freeze and a killed process,
  each resumed from the last saved checkpoint into a new folder (details in the run's notes in
  [experiment.toml](experiment.toml)). The last two used an optimized trainer that keeps the same batches and learning
  rates.
- **Checkpoint:** the last step, the end of the schedule. The spec's checkpoint choice (every pass's held-out pick side
  by side, Navvrat picks) had not been made when it was gated.

The code as it ran is in [scripts/](scripts/) (training, data index, teachers, held-out evaluation, inference, the
gate's launchers) and [paddock/](paddock/) (the `run3c` and `run3c_nav` adapters in each of the two local worktrees the
gate ran from, and the AlpaSim driver profile as a diff). Machine roots are placeholders;
[AS_RUN_SHA256.txt](AS_RUN_SHA256.txt) holds each file's sha256 as it ran, and the sha256 of each module it imported in
place from H18 and the 6-view checks, every one older than the run; H18's modules equal H18's as-run hashes.

### How it is fed in evaluation

One file, `scripts/run3c/infer/run3c_infer.py`, loads the checkpoint and makes the pick, behind both adapters. On 50
held-out NAVSIM samples fed from the raw images with each log's true distortion it reproduces the trainer's tensors
exactly (largest difference 0.0); through the adapter's mean distortion it picks the same path on 49 of 50 (median
0.004 m). `run3c_nav` feeds the gate's NAVSIM copy, which has no L1 and R1: those two views are masked as missing, and
on the same 50 samples it picks what the six-view feed picks 44 times. These checks were first run before the last edit of
`run3c_infer.py`, `golden_nav.py` and the adapters (2 Dec, 22:25 against 22:30–22:36); re-run on 3 Dec on exactly the
hashed files, they give the same numbers (only the timings differ), and the geometry check the same file (POINTERS.md).
KITScenes runs with no origin correction: paddock's ego origin there is at the camera pod, about 1.45 m from where a
rear-axle origin would be for this rig. Bench2Drive moves paddock's actor origin to the
rear axle LEAD was trained at (1.3886 m) and scores comfort as 1, as in training.

## What it showed

The gate, against released Drive-JEPA, run by hand on 2–3 Dec (every pair and its caveats are in
[experiment.toml](experiment.toml)):

| Subset | Released | H21 | t | Gate |
|---|---:|---:|---:|---|
| KITScenes ADE, m (117 scenes, 186 val keyframes) | 2.537 | 2.471 | 0.33 | NEUTRAL |
| nuScenes L2, m (143 scenes) | 2.431 | 2.774 | −2.20 | REGRESSION |
| NAVSIM EPDMS (126 logs) | 0.857 | 0.811 | −4.93 | REGRESSION |
| neuroNCAP, quick (3 pairs) | 3.18 | 1.67 | −1.98 | NEUTRAL |
| Bench2Drive, crash check (route 3717) | 37.67 | 16.81 | — | TOO FEW UNITS |
| AlpaSim, crash check (1 clip) | 0.000 | 0.000 | — | TOO FEW UNITS |
| neuroNCAP, closed loop (15 pairs) | 3.68 | 2.19 | −2.45 | REGRESSION |
| Bench2Drive, closed loop (7 routes) | 59.04 | 66.21 | 0.54 | NEUTRAL |
| AlpaSim, closed loop (10 scenes) | 0.416 | 0.331 | −0.50 | NEUTRAL |

Measured, held out (1,008 NAVSIM + 1,008 LEAD samples, the same as H18's reports; the pass-7 report is
https://claude.ai/artifact/WsnW2W2ULhHjXZ3Krqwoot): the default pick's true score is
0.725 on NAVSIM and 0.721 on LEAD, against 0.857 and 0.895 for the best of its own 32 proposals. Where the expert stops,
the pick still moves in 29 of 37 NAVSIM and 128 of 133 LEAD samples. The proposals sit as close to the expert as H18's
(NAVSIM 0.205 m against 0.207) and spread wider (5.39 m against 3.60). The auxiliary agent decoder finds more agents
than H18's (NAVSIM 10–20 m recall 0.718 against 0.579), though the planner never reads it.

Not measured: whether the gap between the pick and the best of 32 is the facts or the default numbers (the spec's Part
5b ladder and fit), and whether the facts now use the scene (Part 5b's shape-vs-scene and light-swap checks).

## Decision

The gate says FAIL. No decision has been taken on it yet; the spec's next steps (checkpoint choice, Part 5b and the
score fit) are Navvrat's.

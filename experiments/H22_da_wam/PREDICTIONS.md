# H22 — predictions, written before the first run

**Commit this file before anything trains.** Its commit date is the evidence that the predictions
came first; a prediction written after the result is not one.

- **Written:** 2026-12-07, by Mitish
- **Hypothesis:** scoring each of the 32 paths on its own predicted 0.5 s future latent raises navtest
  EPDMS over a retrained H04 control by at least 0.35, and does not lower the Bench2Drive driving score.

## Arms

All arms use the same data, epochs (20), batch (64) and pick as H04's `run3a-train`. 2 seeds each.

- **C:** H04 retrained (the control).
- **A1:** + one shared future for all 32 paths.
- **A2:** + one future per path (the paper's idea).
- **A3:** A2 + the stage 2 safety round.

## What will be measured

| # | Benchmark / subset | Metric | Baseline | Predicted | Counts as support if | Counts as refuted if |
|---|---|---|---|---|---|---|
| P1 | NAVSIM navtest, human filter, locked pick | EPDMS | C (H04 was 87.30) | A2 − C = +0.3 to +0.5 | A2 − C ≥ 0.35 and above the seed spread of C | A2 − C < seed spread |
| P2 | Same | EPDMS | A1 | A2 − A1 > 0 | A2 > A1 on both seeds | A1 ≥ A2 (then "per path" is not the reason) |
| P3 | Same | NC, TTC | C | up; EP slightly down (paper: NC +0.4, TTC +0.9, EP −0.9) | NC and TTC up | NC or TTC down |
| P4 | Bench2Drive, all 220 routes, 2 Hz | driving score | C (H04 was 52.15) | no drop; maybe +1 to +3 | ≥ C | below C by more than the gate's bar |
| P5 | Paddock gate, `--tier all` | verdict | C | not FAIL | SHIP or HOLD | FAIL |

## Controls

- C: same training without the predictor, so any gain is not from retraining noise.
- A1: shared future, so any gain is from "per path", not just from extra layers.
- Predictor switched off at test time (zeros): the score should drop, showing the scorer uses it.
- 2 seeds per arm; a gain smaller than the seed spread counts as no gain.

## Decision rules

- If supported: run A3, then gate the best arm; if SHIP, propose it for the main architecture.
- If refuted: drop per-path futures; record that judging paths by predicted futures did not help our scorer.
- If inconclusive: add a seed, or try a longer future (1.0 s), only if the A2 − C gap is positive on
  both seeds.

## Selection

Epoch and arm are chosen on held-out navtrain logs (not navtest). Results are reported on navtest and
Bench2Drive, which play no part in the choice.

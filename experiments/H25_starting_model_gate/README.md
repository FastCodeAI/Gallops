# H25 — Ladder start: full gate

**Owner:** Siddesh (proposed), with Naren · **Started:** 16 Dec 2026 · **Status:** planned (hypothesis)

The facts are in [experiment.toml](experiment.toml); the predictions in [PREDICTIONS.md](PREDICTIONS.md).

## Why

Step 0 of the consolidation plan of 19 Nov: put the model the ladder starts from through the full gate,
same settings as every later rung, so each later step is compared with a known starting point.

The plan named 0.1.7. Since then, H20's control arm (`H20.r2`: the same retraining with the motion
history always hidden) scored 0.8431 on the 30 AlpaSim scenes, against 0.7527 for its starting model
(0.1.8b) and 0.7697 for 0.1.7 on GC05's 30. No rule was written for that arm, it was chosen on those 30
scenes, and its checkpoint is not pinned. It is the strongest AlpaSim number we have, so it is gated beside
0.1.7 rather than assumed.

## Plan

1. Pin H20.r2 by sha256.
2. Queue 0.1.7 and H20.r2, `--tier all`, against the queue's released baselines.
3. Copy both verdicts into runs `H25.r1` (0.1.7) and `H25.r2` (H20.r2); decide by PREDICTIONS.md.

## Decision

None yet.

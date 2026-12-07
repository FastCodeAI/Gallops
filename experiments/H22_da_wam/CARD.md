<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H22 · Scoring each path on its own predicted future (DA-WAM) picks safer paths than scoring the scene alone

**Mitish** · NAVSIM, Bench2Drive · 📝 planned · 7 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

**Builds on:** [H04](../H04_subscore_scorer_navsim/CARD.md)

## Question

H04's scorer judges all 32 paths from the same scene tokens; it never sees what each path would lead to. DA-WAM (arXiv 2608.19085) predicts a short future latent per path and scores the path on it. Does adding that to H04 pick safer paths, in open loop and in closed loop?

## Hypothesis

A 2-layer predictor that turns each of the 32 paths into its own 0.5 s future latent (trained against the frozen WA-JEPA tokens of the real next frame, on the expert-matched path only), read by the scorer, raises navtest EPDMS over a retrained H04 control by at least 0.35 (the smallest change H02 found NAVSIM can detect) and does not lower the Bench2Drive driving score. Refuted if the gain is below the seed spread, or if a shared (not per-path) future does as well.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

## Runs

| Run | Started from | Trained | Data | Code | Checkpoint |
|---|---|---|---|---|---|
| **H22.r1**<br>Small-scale arms C, A1, A2 (10% of batches, 10 epochs, seed 0), to see the effect before full runs | scratch, as H04's run3a-train | planner, scorer, future predictor (A1, A2); frozen: WA-JEPA encoder (cached tokens), agent decoder (H04's) | — | [dawam.toml](../../recipes/dawam.toml) | — |

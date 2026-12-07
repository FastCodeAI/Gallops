<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H22 · Scoring each path on its own predicted future (DA-WAM) picks safer paths than scoring the scene alone

**Mitish** · NAVSIM, KITScenes, nuScenes, neuroNCAP, Bench2Drive, AlpaSim · 📝 planned · 7 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

## Question

Drive-JEPA's scorer judges all 32 paths from the same scene features; it never sees what each path would lead to. DA-WAM (arXiv 2608.19085) predicts a short future latent per path and scores the path on it. Reproduced as the paper built it (released Drive-JEPA planner, V-JEPA 2.1 + LoRA r32, EMA target), does the future help, first at small scale and then in full? A later run moves it onto H04's WA-JEPA model.

## Hypothesis

DA-WAM with its per-path future (A2) scores higher on navtest than the same model and training with the future switched off (C), as in the paper's ablation (PDMS 93.31 -> 93.46, and 93.68 after the safety round, A3). Refuted if A2 - C is within the seed spread, or negative.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

## Runs

| Run | Started from | Trained | Data | Code | Checkpoint |
|---|---|---|---|---|---|
| **H22.r1**<br>Small scale: DA-WAM as released (Drive-JEPA planner, V-JEPA 2.1 + LoRA), arms C (future off), A2 (on), A3 (A2 + safety round); 10% of navtrain, 10 epochs, seed 0, one GPU | V-JEPA 2.1 ViT-L released weights (frozen, fresh LoRA r32 on Q and V); planner, predictor and scorer from scratch | LoRA r32 on Q and V, planner (32 proposals), future predictor and dense decoder (A2, A3), scorer; frozen: V-JEPA 2.1 base weights, EMA target encoder (updated by EMA, not by gradient) | — | — | — |
| **H22.r2**<br>Later: the per-path future on H04's frozen WA-JEPA model (overlay dawam on run3a), target = the next sample's cached tokens | scratch, as H04's run3a-train | planner, scorer, future predictor; frozen: WA-JEPA encoder (cached tokens), agent decoder (H04's) | — | [dawam.toml](../../recipes/dawam.toml) | — |

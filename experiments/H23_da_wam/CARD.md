<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H23 · Scoring each path on its own predicted future (DA-WAM) picks safer paths than scoring the scene alone

**Mitish** · NAVSIM, KITScenes, nuScenes, neuroNCAP, Bench2Drive, AlpaSim · 📝 planned · 7 Dec 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

## Question

Drive-JEPA's scorer judges all 32 paths from the same scene features; it never sees what each path would lead to. DA-WAM (arXiv 2608.19085) predicts a short future latent per path and scores the path on it. Does DA-WAM drive better than released Drive-JEPA, open and closed loop? First the authors' released weights, as H22 tested ActWorld; then our own training of it (Drive-JEPA planner, V-JEPA 2.1 + LoRA r32, EMA target).

## Hypothesis

DA-WAM scores higher than released Drive-JEPA on AlpaSim's 30 scenes, with more scenes better than worse, and is not lower on neuroNCAP 15 and Bench2Drive 7. Refuted if AlpaSim is equal or lower.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

## Runs

| Run | Started from | Trained | Data | Code | Checkpoint |
|---|---|---|---|---|---|
| **H23.r1**<br>Small scale: DA-WAM trained as released (Drive-JEPA planner, V-JEPA 2.1 + LoRA), stage 1 Joint30 (A2) then the safety round (A3); 10% of navtrain, 10 epochs, seed 0, one GPU | V-JEPA 2.1 ViT-L released weights (frozen, fresh LoRA r32 on Q and V); planner, predictor and scorer from scratch | LoRA r32 on Q and V, planner (32 proposals), future predictor and dense decoder (A2, A3), scorer; frozen: V-JEPA 2.1 base weights, EMA target encoder (updated by EMA, not by gradient) | — | — | — |
| **H23.r2**<br>Frozen base: released Drive-JEPA loaded and frozen; only DA-WAM's future predictor and scorer train, stage 1 as released, all of navtrain, 10 epochs, seed 0, one GPU | released Drive-JEPA checkpoint (drive_jepa_perception_based_agent_vitl_v2.ckpt), V-JEPA 2.0 ViT-L; future predictor and scorer from scratch | future predictor and dense decoder, scorer; frozen: V-JEPA 2.0 encoder, BEV features, planner (32 proposals), EMA target encoder (a copy of the frozen encoder) | — | — | — |

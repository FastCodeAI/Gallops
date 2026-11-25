<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H21 · ActWorld-JEPA's plan-conditioned reranker on released Drive-JEPA

**Siddesh** · NAVSIM, KITScenes, nuScenes, neuroNCAP, Bench2Drive, AlpaSim · ⏳ running · 26 Nov 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

## Question

Does ActWorld's plan-conditioned future prediction and bounded score correction (R3) improve released Drive-JEPA's pick, with and without momentum, open and closed loop? ActWorld-JEPA (arXiv 2611.16579) keeps Drive-JEPA's encoder, 32 proposals and scorer frozen and adds a small world model that predicts each proposal's future and corrects its score by a bounded amount, followed by three frozen selectors. Its authors report NAVSIM v2 navtest EPDMS 0.916. If the correction is real it is a change of pick only, with no retraining of the base, so it is cheap to ship.

## Hypothesis

On the released Drive-JEPA base, ActWorld's reranker with its three selectors (arm A) picks better than the base's own score (arm D), and keeps that gain when momentum-aware selection is on (A+m against D+m, the queue's existing baselines). The sizes, and what would refute it, are in PREDICTIONS.md; step 0 only proves the adapter is wired correctly.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

## Checks that decided something

- **Check 1: is ActWorld's base bit-identical to released Drive-JEPA?** (26 Nov): Yes. All 495 tensors outside _actworld_planner match the released checkpoint by name, shape, dtype and value (max abs diff 0.0); the released file's sha256 is ActWorld's F2_BASELINE_SHA256 (740335c8...). The planner adds 92 tensors, 3,045,656 parameters. Strength: proof. → the adapter loads the base from DRIVEJEPA_CHECKPOINT (the gate's file) and only _actworld_planner from ActWorld's file
- **Check 2: ActWorld's copy of Drive-JEPA against paddock's pin (e21f474)** (26 Nov): No change to a plan at the released settings: calibrate_score's comfort weight is read from ACTWORLD_EC_SELECTION_WEIGHT, default 2.0, the same as upstream Drive-JEPA's hard-coded 2; the other agent changes are training-only, off by default, or kernel chunking. Two findings: ActWorld's devkit recomputes aggregates after NAVSIM's human filter (issue #151), so it scores the same plans differently from paddock's devkit; and its release command scores without momentum (run_pdm_score.py), and drives refined proposals (actor stage). Strength: proof from the code, except that no plan changes, which is argued until check 4. → no patch to ActWorld's agent; H21.r1 compares the two scorers on the same plans if the reproductions differ
- **Check 3: adapter built, paddock verify** (26 Nov): First FAIL, on the release: upstream's own restore (ActWorldJEPAAgent.initialize, which run_pdm_score.py calls) refuses actworld_navsim_v2.ckpt under the documented command (critic variant f2_base_residual, stage actor), because the published file holds only its state dict, without the actworld_critic_variant and actworld_training_stage fields training writes, so it reads as legacy. Its tensors load exactly under either variant (0 missing, 0 unexpected), but the variants score differently (F2: base logit + 0.05 tanh(residual); legacy: a gated fusion), and the selectors are F2's. With the two fields supplied in memory (Siddesh's decision of 26 Nov; no tensor changed, the file keeps its sha256): PASS, 9 of 9 contract checks. Strength: proof. → the adapter supplies the two absent fields to ACTWORLD_CHECKPOINT at load, logs it and reports it in diagnostics(); upstream's run_navtest.sh gets the same through an in-memory wrapper (scripts/upstream_wrapper/); H21.r1 is the test of the fix; no issue opened with the authors yet
- **Check 4: reranker off against drivejepa, momentum off, 50 navtest scenes** (26 Nov): Parity: 50 of 50 plans bit-identical (max waypoint difference 0.0 m), the same 50 tokens. With the reranker off every plan driven is an original Drive-JEPA proposal (final pick = base pick, refinement 0 m, 50 of 50). With the reranker on, on the same 50: the final pick differs from the base pick on 6 (the gain selector accepted 2 reranks; the reranked argmax alone differs on 2), and the refinement moved the driven plan on all 50: per-plan maximum waypoint displacement median 3.8 mm, mean 6.9 cm, max 1.09 m (mean displacement max 0.66 m). So the A arms differ from D by reranking and refinement. Strength: proof for parity; the counts are measured on 50 scenes (smoke). → the adapter is wired as drivejepa with the reranker off; step 1 reads A against D as reranking plus refinement, not reranking alone

## Evidence outside this repo

- The weights are not trained here: actworld_navsim_v2.ckpt and the three navtest selectors (factor005.pkl, strict_variant_selector.pkl, multicomponent_gate_selector.pkl) are the authors' release on Hugging Face (shengkaizhang/ActWorld-JEPA); POINTERS.md lists them with bytes and sha256. Nothing in step 0 trains.
- The selectors were calibrated on navtest by the authors (upstream's loader accepts only selector files that declare navtrain fitting, but the deployment settings were chosen against navtest), so every NAVSIM number in this record carries paddock's A mark, recorded here as the flags adapted and selected-on-report.
- The paddock adapter is on paddock branch actworld-adapter (model actworld); upstream code is ActWorld-JEPA (adept-thu/ActWorld-JEPA) at 19616302, its navsim_v2/ tree.
- The checks' reports and the runs' outputs sit off-repo at the training site; POINTERS.md lists them with bytes and sha256.

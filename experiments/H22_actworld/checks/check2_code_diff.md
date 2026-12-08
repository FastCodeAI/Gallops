# H22 check 2 — ActWorld's copy of Drive-JEPA against the Drive-JEPA commit paddock pins

**Date:** 2026-11-26. **Compared:** ActWorld-JEPA `19616302fda4809c1aa11f4cb65920e077743bd9`, `navsim_v2/`, against
Drive-JEPA `e21f474` (paddock's `repos.yaml` pin), `navsim_v2/`, both clean (no paddock patches). The full diffs are
off-repo; POINTERS.md lists them with sha256. Read line by line; strength **proof** for "the code says so", **argued**
where an effect on a plan is reasoned rather than measured (check 4 measures it).

## Answer

**ActWorld's comfort weight is Drive-JEPA's.** `calibrate_score` (the momentum stage) in Drive-JEPA at `e21f474`
hard-codes `(14.0 * s + 2.0 * c) / 16.0`. ActWorld's copy reads the weight from `ACTWORLD_EC_SELECTION_WEIGHT`,
default `2.0`, and computes `(14.0 * s + w * c) / (14.0 + w)`; at `w = 2` that is the same expression, operation for
operation. The release sets it to 2 for the reranked score and `ACTWORLD_BASE_EC_SELECTION_WEIGHT=2` for the base
score (`scripts/release_environment.sh`). **Yes: upstream's EC weight is also 2.** (proof)

## Every behavioural difference in the agent (`navsim/agents/drive_jepa_perception_based/`)

| File | Change | Changes a plan? |
|---|---|---|
| `drive_jepa_model.py` | `calibrate_score(..., ec_selection_weight=None)`: weight from the argument or `ACTWORLD_EC_SELECTION_WEIGHT` (default 2.0), refused if negative or not finite | No at 2 (proof, above) |
| `score_module/scorer.py` | `ACTWORLD_INFERENCE_AUX_HEADS=1` runs the area and agent heads at inference too | No: unset is off, and they feed no score (proof) |
| `bevformer/multi_scale_deformable_attn_function.py` | the compiled kernel's `im2col_step` becomes `gcd(batch, step)` | No: chunking of the compiled kernel only (argued); paddock's cards take the pure-PyTorch path (patch 0001) |
| `drive_jepa_agent.py` | a `model_class` seam for the subclass; the training scorer pool uses spawn, a timeout and one rebuild; `compute_score(label_only=...)`; the loss keeps `_target_scores` | No at inference: every change is in training or construction (proof) |
| `score_module/compute_navsim_score.py` | `get_sub_score` loads the anchor index only when training | No at inference (proof) |

No other file in the agent differs.

## Outside the agent: how navtest is scored and loaded

| File | Change | Effect |
|---|---|---|
| `navsim/evaluate/pdm_score.py` | after NAVSIM's human filter sets a sub-score to 1, the aggregate columns (`multiplicative_metrics_prod`, `weighted_metrics`) are recomputed from the filtered sub-scores ("mirrors the upstream NAVSIM fix for Issue #151") | **Changes scores, not plans.** Paddock scores NAVSIM with Drive-JEPA's devkit, without this fix; ActWorld's `run_navtest.sh` scores with it. The same plans can score differently under the two (argued; H22.r1 measures it) |
| `navsim/common/dataloader.py` | optional manifest-authenticated loading for training; a sensor-availability filter that drops scenes whose blobs are missing | No for navtest with every blob present (argued) |
| `navsim/common/dataclasses.py` | an optional blob loader for cameras and lidar | No: unused by evaluation (proof) |
| `navsim/planning/script/run_pdm_score_sequential.py` | hands the agent the scene token for selector diagnostics when `ACTWORLD_SELECTOR_DIAGNOSTICS_DIR` is set | No (proof) |
| `navsim/planning/training/*`, `run_training.py`, `default_training.yaml`, `retrieve_scenario_tags.py`, `setup.py` | training and packaging | No at inference |

## The release scores without momentum

`run_navtest.sh` runs `run_pdm_score.py`, which calls `agent.compute_trajectory(agent_input)` with no previous plan
(identical to Drive-JEPA's at `e21f474`). `calibrate_score` runs only when `past_ego_simulated_states` is not None, so
the published 0.916 is a momentum-off number: the base and reranked scores are the raw ones. Drive-JEPA's own
release scores navtest with `run_pdm_score_sequential.py`, which feeds the previous plan. (proof)

## The released ActWorld command drives refined proposals

With `actworld_training_stage=actor` (the release), `ActWorldJEPAModel.forward` drives the planner's refined
proposals, not Drive-JEPA's originals (`actworld_model.py:331-340`; the originals are kept only for the critic
stage). So in the A arms the plan driven need not be one of the base's 32 trajectories; the variant selector then
chooses between refined and original for the pick. (proof)

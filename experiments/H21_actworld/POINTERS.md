# Pointers — what H21 uses or produced that is not in the repository

Nothing below is committed: weights by rule (`.gitignore`, `docs/checkpoints.md`), the rest for size. Locations are
templates: `{weights}`, `{runs}` and `{data.NAME}` come from `gallops.toml`. At the training site the files sit
where the last column says; the template location is where a copy belongs.

## Weights

The authors' release (Hugging Face `shengkaizhang/ActWorld-JEPA`), downloaded 2026-11-26 and checked with upstream's
`tools/verify_main_artifacts.py --benchmark navtest-v2` (every file passed). Nothing here was trained by H21.

| Item | Template location | Where it sits at the training site | Bytes | sha256 |
|---|---|---|---:|---|
| ActWorld NAVSIM v2 checkpoint: released Drive-JEPA's 495 tensors (bit-identical, check 1) plus `_actworld_planner` (92 tensors, 3,045,656 parameters) | `{weights}/actworld/actworld_navsim_v2.ckpt` | `{data.data8t}/actworld/weights/actworld_navsim_v2.ckpt` | 1,257,389,971 | `10f8652dde2e7b1d8b3899a63d7a4dfb0d96c5dc5afa9cd2a5face3dc065d319` |
| Gain selector (`ACTWORLD_F2_GAIN_SELECTOR_PATH`) | `{weights}/actworld/factor005.pkl` | `{data.data8t}/actworld/weights/factor005.pkl` | 880,210 | `c7fc59cce723c466258786b37cef24f9690c6f0d65062dc2b6938d87dbfc55bd` |
| Variant selector (`ACTWORLD_STRICT_VARIANT_SELECTOR_PATH`) | `{weights}/actworld/strict_variant_selector.pkl` | `{data.data8t}/actworld/weights/strict_variant_selector.pkl` | 51,157,412 | `57952fda90142b2ac037318ead0bd0c6a32a2d388ddebdb33e8deae53fa82526` |
| Candidate selector (`ACTWORLD_CANDIDATE_SELECTOR_PATH`) | `{weights}/actworld/multicomponent_gate_selector.pkl` | `{data.data8t}/actworld/weights/multicomponent_gate_selector.pkl` | 47,544,942 | `4fdb2757bde6b29eb3a893168c4c0d7f14834709d6759ab407332aaf9484fc55` |
| Released Drive-JEPA (paddock's `DRIVEJEPA_CHECKPOINT`; ActWorld's `F2_BASELINE_SHA256`) | `{data.navsim.exp}/Drive-JEPA-cache/drive_jepa_perception_based_agent_vitl_v2.ckpt` | the same | 3,735,352,913 | `740335c800e248598949c2f3c70700da79fe52f5fdc282b887d08fe112d30d05` |

The selectors are joblib files of scikit-learn models (random forests, a PCA and a scaler); loading one runs
pickled code from the authors' repository.

## Checks and runs

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|

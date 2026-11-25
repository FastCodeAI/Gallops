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
| Check 1 report | `{data.data8t}/actworld/checks/check1_base_identity.json` | 733 | `9537b5b6ce64616b3a2f73cec7ba438407fa3d8c6acc5419f3aafa9b93553536` |
| Check 2, the agent diff (ActWorld 19616302 against Drive-JEPA e21f474, `drive_jepa_perception_based/`) | `{data.data8t}/actworld/checks/check2_agent_vs_drivejepa_e21f474.diff` | 14,594 | `50532b8a5e245d84d3031d055f0f1255e9d8a0b571d0bf4d0ffacabf35de5a64` |
| Check 2, the whole `navsim_v2/` diff | `{data.data8t}/actworld/checks/check2_navsim_v2_vs_drivejepa_e21f474.diff` | 141,565 | `ffaa391ca21a408995ce0d265a6dc0e2667da12a1181c8a846bd8df03a5db0a7` |
| Check 3, `paddock verify --model actworld` | `{data.data8t}/actworld/step0/verify.log` | 531 | `90eb13f47db9696011f55c97dd420d6127ed5d05ec0b61d62c21e6ae596be0d7` |
| Check 3, `paddock verify --model actworld` with the two fields supplied (9 of 9) | `{data.data8t}/actworld/step0/verify2.log` | 783 | `4e1b8b3c7d88f3be35c5f92e573e7f2b992fb332657de6827b4bfd591121ca2d` |
| Check 4 report | `{data.data8t}/actworld/checks/check4_parity.json` | 1,638 | `7c70725874393f6ac4457b7aaf92776622fd22630d482a27789c1277a2d165e7` |
| Check 4, the node's pick log, reranker off (50 plans) | `{data.data8t}/actworld/step0/picks_rerank_off.jsonl` | 38,856 | `78c29291bd26d8803e00b0d1fe3720c53d6dfcae7f876aea5c326e8dd14512f5` |
| Check 4, the node's pick log, reranker on (50 plans) | `{data.data8t}/actworld/step0/picks_rerank_on.jsonl` | 40,390 | `386c8da31aa5c9f7fbf0e338a2827d75b2684a3441f3978f9c578772f3d8e3fd` |

The check 4 runs' per-sample records and plan dumps are under `{data.data8t}/actworld/paddock-runs/navsim/` by run id;
their tracked run.json and metrics.json (valid: false, site overrides) are kept beside them, not in paddock's results.

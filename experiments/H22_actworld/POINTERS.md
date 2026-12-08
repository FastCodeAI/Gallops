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
| H21.r1, paddock run 20261125T211525-7c6b83: run.json (valid: false, momentum override) | `{data.data8t}/actworld/check5/results/20261125T211525-7c6b83/run.json` | 2,837 | `393b433429187d1ac4f1d33d2c331821cf7b08dd6012bda5781043cd9c0ba4b5` |
| H21.r1, paddock run: metrics.json | `{data.data8t}/actworld/check5/results/20261125T211525-7c6b83/metrics.json` | 4,028 | `b487fba2c81353307a0ff7481e122790dbafed67a1d7a2e1960a2efbd55d2c46` |
| H21.r1, paddock run: merged scorer CSV, 12,146 scenes | `{data.data8t}/actworld/paddock-runs/navsim/actworld/20261125T211525-7c6b83/scores.csv` | 989,892 | `9d18f16ca76bf8de1832d2959d8e40b45a39123e4f40adc381bc437cdfa7a18d` |
| H21.r1, paddock run: per-sample records | `{data.data8t}/actworld/paddock-runs/navsim/actworld/20261125T211525-7c6b83/samples.jsonl` | 5,479,743 | `ae2acefff829b05ff5a467e1737b1586d62c2e1b3f5cb7149445931c78a39ea3` |
| H21.r1, the node's pick log, 12,146 plans | `{data.data8t}/actworld/check5/picks_rerank_on_full.jsonl` | 9,765,887 | `bf1e55825b3f0990ba560a2b0d28ef59652eea0258e236cbd50ae4684cd71e73` |
| H21.r1, upstream run_navtest.sh: CSV | `{data.data8t}/actworld/navsim-exp/actworld_navtest_release/2026.11.26.07.27.52/2026.11.26.08.57.16.csv` | 991,457 | `eebe53976067ba13618f15fd3f8dc739c1fbfb6f698ac2f79547e9c29d7fb9cd` |
| H21.r1, upstream run_navtest.sh: log | `{data.data8t}/actworld/upstream_navtest/run_navtest.log` | 7,096,287 | `138ce7e5845ed9c0c02e83314cd7d403a759b4cfe55264c44faa5a7e5d113fa2` |
| H21.r1, upstream's plans, dumped by the wrapper | `{data.data8t}/actworld/upstream_navtest/plans/trajectories.jsonl` | 4,459,456 | `53d4700ff15edb0eb5e4301a5809bc2461cc1bb29272fb59c1a46361d6f49e8a` |
| H21.r1, upstream's plans scored by paddock's scorer: CSV | `{data.data8t}/actworld/check5/replay_upstream_plans/2026.11.26.09.34.21.csv` | 993,872 | `c8cef5921321185fff9b85311a3bea2eaa08ea45d94fa7db3f56a756f124cb5f` |
| H21.r1, the comparison (scripts/check5_compare.py) | `{data.data8t}/actworld/checks/check5_compare.json` | 4,215 | `ed796f01158745586b2914a33f4eb315afbdff3892320b9491f86fd702d817a4` |
| The wrapper as run for H21.r1 (scripts/upstream_wrapper/sitecustomize.py at gallops commit 61eed32; edited 30 Nov to read H21_ACTWORLD_VARIANT, default unchanged; the edited copy was never run) | `{data.data8t}/actworld/upstream_wrapper/sitecustomize.py` (now the edited copy) | 3,376 | `b865b032adbe70828f2d1be2f8f43ba431154a421fa8c8ca5c9389d5256d15ee` |
| H21.r2, paddock verify with the legacy critic (fails: the gain selector needs F2's residual logits) | `{data.data8t}/actworld/r2/verify_legacy.log` | 460 | `609a44bd12bc04e865265e6b5827516babc6718a01bfb467bfb2ce0927306b0c` |
| Momentum-on parity, the comparison (scripts/momentum_parity.py) | `{data.data8t}/actworld/momentum_parity/momentum_parity.json` | 989 | `5383db64b732fe5b5c75d1776297f660f7e49b2427aeabf3a318b7f881152e20` |
| Test 1 (comfort lead), per-term counterfactuals on H21.r1's upstream CSV (scripts/comfort_lead.py) | `{data.data8t}/actworld/comfort_lead.json` | 2,726 | `d06764a15a759f3a06467fa74021d9a56a94aa203756db67dc5089ec45f2b3fe` |
| H21.r3, paddock streamed navtest: merged scorer CSV, 12,146 scenes | `{data.data8t}/actworld/paddock-runs/navsim/actworld/20261130T185045-7fb9fa/scores.csv` | 998,244 | `ca8aa668a8eacbe168791868b4d09273e942a846bd1796efd2d01bd0b80d7467` |
| H21.r3, actworld's pick log (momentum_fed per plan) | `{data.data8t}/actworld/r3/picks_streamed_full.jsonl` | 9,754,078 | `49c73a4c9947a3aa8476518e8332ff6e1b3f060c50e26b524826c912d2759ff4` |
| H21.r3, paddock run log | `{data.data8t}/actworld/r3/paddock_actworld_streamed_full.log` | 479 | `e38c8f3f3346f4fe68bbd3f5d487a9aee07c91b43b86c115ee4a6e2e94918302` |
| Momentum-on parity, actworld's pick log (streamed navtest + neuroNCAP) | `{data.data8t}/actworld/momentum_parity/picks_actworld_off.jsonl` | 322,584 | `b919b869f7a6dc2eb133cd0fb53e2f3671a3b68dffa082c8b0c663aeaf7a3a26` |
| Draft `[models.actworld]` entry for the queue's site config (not applied) | `{data.data8t}/actworld/queue_site_actworld.toml` | 2,026 | `8290a8ba4b847b505427982d615cd2491809f9789e64c315ac6afe03ec5b5f18` |

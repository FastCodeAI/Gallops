# Pointers — what H22 uses or produced that is not in the repository

Nothing below is committed: weights by rule (`.gitignore`, `docs/checkpoints.md`), the rest for size. Locations are
templates: `{weights}`, `{runs}` and `{data.NAME}` come from `gallops.toml`. At the training site the files sit
where the last column says; the template location is where a copy belongs.

## Weights

The authors' release (Hugging Face `shengkaizhang/ActWorld-JEPA`), downloaded 2026-11-26 and checked with upstream's
`tools/verify_main_artifacts.py --benchmark navtest-v2` (every file passed). Nothing here was trained by H22.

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
| H22.r1, paddock run 20261125T211525-7c6b83: run.json (valid: false, momentum override) | `{data.data8t}/actworld/check5/results/20261125T211525-7c6b83/run.json` | 2,837 | `393b433429187d1ac4f1d33d2c331821cf7b08dd6012bda5781043cd9c0ba4b5` |
| H22.r1, paddock run: metrics.json | `{data.data8t}/actworld/check5/results/20261125T211525-7c6b83/metrics.json` | 4,028 | `b487fba2c81353307a0ff7481e122790dbafed67a1d7a2e1960a2efbd55d2c46` |
| H22.r1, paddock run: merged scorer CSV, 12,146 scenes | `{data.data8t}/actworld/paddock-runs/navsim/actworld/20261125T211525-7c6b83/scores.csv` | 989,892 | `9d18f16ca76bf8de1832d2959d8e40b45a39123e4f40adc381bc437cdfa7a18d` |
| H22.r1, paddock run: per-sample records | `{data.data8t}/actworld/paddock-runs/navsim/actworld/20261125T211525-7c6b83/samples.jsonl` | 5,479,743 | `ae2acefff829b05ff5a467e1737b1586d62c2e1b3f5cb7149445931c78a39ea3` |
| H22.r1, the node's pick log, 12,146 plans | `{data.data8t}/actworld/check5/picks_rerank_on_full.jsonl` | 9,765,887 | `bf1e55825b3f0990ba560a2b0d28ef59652eea0258e236cbd50ae4684cd71e73` |
| H22.r1, upstream run_navtest.sh: CSV | `{data.data8t}/actworld/navsim-exp/actworld_navtest_release/2026.11.26.07.27.52/2026.11.26.08.57.16.csv` | 991,457 | `eebe53976067ba13618f15fd3f8dc739c1fbfb6f698ac2f79547e9c29d7fb9cd` |
| H22.r1, upstream run_navtest.sh: log | `{data.data8t}/actworld/upstream_navtest/run_navtest.log` | 7,096,287 | `138ce7e5845ed9c0c02e83314cd7d403a759b4cfe55264c44faa5a7e5d113fa2` |
| H22.r1, upstream's plans, dumped by the wrapper | `{data.data8t}/actworld/upstream_navtest/plans/trajectories.jsonl` | 4,459,456 | `53d4700ff15edb0eb5e4301a5809bc2461cc1bb29272fb59c1a46361d6f49e8a` |
| H22.r1, upstream's plans scored by paddock's scorer: CSV | `{data.data8t}/actworld/check5/replay_upstream_plans/2026.11.26.09.34.21.csv` | 993,872 | `c8cef5921321185fff9b85311a3bea2eaa08ea45d94fa7db3f56a756f124cb5f` |
| H22.r1, the comparison (scripts/check5_compare.py) | `{data.data8t}/actworld/checks/check5_compare.json` | 4,215 | `ed796f01158745586b2914a33f4eb315afbdff3892320b9491f86fd702d817a4` |
| The wrapper as run for H22.r1 (scripts/upstream_wrapper/sitecustomize.py at gallops commit 61eed32; edited 30 Nov to read H21_ACTWORLD_VARIANT, default unchanged; the edited copy was never run) | `{data.data8t}/actworld/upstream_wrapper/sitecustomize.py` (now the edited copy) | 3,376 | `b865b032adbe70828f2d1be2f8f43ba431154a421fa8c8ca5c9389d5256d15ee` |
| H22.r2, paddock verify with the legacy critic (fails: the gain selector needs F2's residual logits) | `{data.data8t}/actworld/r2/verify_legacy.log` | 460 | `609a44bd12bc04e865265e6b5827516babc6718a01bfb467bfb2ce0927306b0c` |
| Momentum-on parity, the comparison (scripts/momentum_parity.py) | `{data.data8t}/actworld/momentum_parity/momentum_parity.json` | 989 | `5383db64b732fe5b5c75d1776297f660f7e49b2427aeabf3a318b7f881152e20` |
| Test 1 (comfort lead), per-term counterfactuals on H22.r1's upstream CSV (scripts/comfort_lead.py) | `{data.data8t}/actworld/comfort_lead.json` | 2,726 | `d06764a15a759f3a06467fa74021d9a56a94aa203756db67dc5089ec45f2b3fe` |
| H22.r3, paddock streamed navtest: merged scorer CSV, 12,146 scenes | `{data.data8t}/actworld/paddock-runs/navsim/actworld/20261130T185045-7fb9fa/scores.csv` | 998,244 | `ca8aa668a8eacbe168791868b4d09273e942a846bd1796efd2d01bd0b80d7467` |
| H22.r3, actworld's pick log (momentum_fed per plan) | `{data.data8t}/actworld/r3/picks_streamed_full.jsonl` | 9,754,078 | `49c73a4c9947a3aa8476518e8332ff6e1b3f060c50e26b524826c912d2759ff4` |
| H22.r3, paddock run log | `{data.data8t}/actworld/r3/paddock_actworld_streamed_full.log` | 479 | `e38c8f3f3346f4fe68bbd3f5d487a9aee07c91b43b86c115ee4a6e2e94918302` |
| Momentum-on parity, actworld's pick log (streamed navtest + neuroNCAP) | `{data.data8t}/actworld/momentum_parity/picks_actworld_off.jsonl` | 322,584 | `b919b869f7a6dc2eb133cd0fb53e2f3671a3b68dffa082c8b0c663aeaf7a3a26` |
| Draft `[models.actworld]` entry for the queue's site config (not applied) | `{data.data8t}/actworld/queue_site_actworld.toml` | 2,026 | `8290a8ba4b847b505427982d615cd2491809f9789e64c315ac6afe03ec5b5f18` |

The check 4 runs' per-sample records and plan dumps are under `{data.data8t}/actworld/paddock-runs/navsim/` by run id;
their tracked run.json and metrics.json (valid: false, site overrides) are kept beside them, not in paddock's results.

## Step 1: the four-way gate (H22.step1)

The queue's job folders are under `{paddock_site}/queue/jobs/<job>/`; each run's records are in the results store of
the queue checkout at 9ace6b50 (gate.toml names them). The cross-model check and the interaction were run from that
checkout and written to the step-1 folder.

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| D+m job's verdict (drivejepa --baseline, 20261130T202918-siddesh-b4f0) | `{paddock_site}/queue/jobs/20261130T202918-siddesh-b4f0/verdict.json` | 1,317 | `8607ea84d5411b5337cf31518d05715dfce74937bc9d2a2a6142f1096dc80fa7` |
| D job's verdict against D+m (20261130T202921-siddesh-c6b6) | `{paddock_site}/queue/jobs/20261130T202921-siddesh-c6b6/verdict.json` | 31,592 | `e08ac729e0836be00ce616b268d65bace95b0a22869f4f8526ddcaa08853ae1b` |
| A+m job's verdict (actworld --baseline, 20261130T232252-siddesh-9f42) | `{paddock_site}/queue/jobs/20261130T232252-siddesh-9f42/verdict.json` | 1,317 | `56cbd32d3063df1e3cf67b6d0c81ef78bfe03fb900dbf1afb9b7edc811e5df07` |
| A job's verdict against A+m, HOLD (20261130T232254-siddesh-4ea5) | `{paddock_site}/queue/jobs/20261130T232254-siddesh-4ea5/verdict.json` | 43,580 | `a9e3c36b71ab4ab051d28b3dea77ed0380d1ff5029fcc6a3fa4f0430ecb88a09` |
| D's AlpaSim rerun (20261206T051223-siddesh-55ac) | `{paddock_site}/queue/jobs/20261206T051223-siddesh-55ac/verdict.json` | 4,852 | `c40a77583af6117ef628444c25dbf43dd3bff611cb5b01a214f1614c98dc95cc` |
| tools.gate check on gate.toml, text (overall HOLD) | `{data.data8t}/actworld/step1/gate_check.txt` | 55,597 | `aa7a2b4f462c0d56102ba3f1be20c4a86694e91a25ade11bc1a6a34c59052b9b` |
| tools.gate check on gate.toml, JSON | `{data.data8t}/actworld/step1/gate_check.json` | 151,319 | `41a632ffaa0391ca0e2681724d744ba71a4a93f352a20aea3b57bfd9520d933e` |
| AlpaSim's gate pair (D+m to A+m) re-paired with `--allow-config driver_profile`: NEUTRAL | `{data.data8t}/actworld/step1/alpasim_allow_driver_profile.txt` | 3,342 | `87129f068d066517a3013cc5bb2c94db395923c23b50ee36782dea8122d8f146` |
| D against D+m for the subsets the queue could not pair, text | `{data.data8t}/actworld/step1/d_vs_dm.txt` | 6,071 | `4ba6ab65eb795a7fa45966c4c145162ee7458f1c9564e4e7bb2d23350ce98325` |
| D against D+m, JSON | `{data.data8t}/actworld/step1/d_vs_dm.json` | 21,431 | `27b0ba2c643d33df0ebf3723a08fbdca9bd721f0d8eef5388872ff3d77347a9e` |
| Interaction, KITScenes | `{data.data8t}/actworld/step1/interaction_kitscenes.json` | 480 | `23baa6bf69c15e9252e77a3c9141226e5764e9093fa18eaf3487b291b296efd7` |
| Interaction, nuScenes | `{data.data8t}/actworld/step1/interaction_nuscenes.json` | 484 | `91f4fcdcc8b5e78f08ceeb54bb34a28add8f0b60e9ce8c598247980618ded8cc` |
| Interaction, NAVSIM | `{data.data8t}/actworld/step1/interaction_navsim.json` | 469 | `013c36fc95d13a48ab45f2e0875c8b8e1d7bed7c9e94bfd97e9a8b8087c1c688` |
| Interaction, neuroNCAP | `{data.data8t}/actworld/step1/interaction_neuroncap.json` | 534 | `04ca42e0ec0eaf3dc056387ca0c62f861901d4a659a664c5d0b59028cc8ef58f` |
| Interaction, AlpaSim | `{data.data8t}/actworld/step1/interaction_alpasim.json` | 530 | `a579396e097570e4937023d577faed76ae9b104b0c48ac4e9ccabbed32686789` |
| Interaction, Bench2Drive | `{data.data8t}/actworld/step1/interaction_bench2drive.json` | 527 | `2a0e8a29c97af9185366e5434c0a2f09917dd6086f3f01b3436a09980974efcb` |
| The watcher's log (scripts/step1/b2d_watcher.sh) | `{data.data8t}/actworld/step1/b2d_watcher.log` | 4,473 | `1aacba95093cbd3716b832c252aa3ea6d6231060309a9a383cec6a4feef55178` |
| The watcher's status | `{data.data8t}/actworld/step1/b2d_watcher.status` | 2,081 | `f53a1339c4f4a5da3f09436d7278a1855362bec01b3443c35c074861e7cbaa39` |
| The watcher as it ran before 1 Dec, the first version (scripts/step1/b2d_watcher.sh is the last version, run from 6 Dec 05:13Z) | `{data.data8t}/actworld/step1/b2d_watcher.sh.bak-20261201` | 9,425 | `9cfc44a5a26547df9950a0e84d49ed609cdc27e8548280f8b398fed3db886868` |
| The watcher as it ran before 4 Dec 10:18, before the renderer-port hash guards (scripts/step1/b2d_watcher.sh is the last version, run from 6 Dec 05:13Z) | `{data.data8t}/actworld/step1/b2d_watcher.sh.bak-20261204-port` | 10,189 | `a3470ed8d3dd81913efd54842950bb5d1d0389f4994c93b10d32c66146fde335` |
| The watcher as it ran before 4 Dec 11:55, before D+m's retry (scripts/step1/b2d_watcher.sh is the last version, run from 6 Dec 05:13Z) | `{data.data8t}/actworld/step1/b2d_watcher.sh.bak-20261204-dretry` | 11,005 | `920b97361cedfa16ea12696270c5e62836448ca8213910d34e5e201913c44f57` |
| The watcher as it ran before 4 Dec 18:40, before D's AlpaSim came from its own job (scripts/step1/b2d_watcher.sh is the last version, run from 6 Dec 05:13Z) | `{data.data8t}/actworld/step1/b2d_watcher.sh.bak-20261206-dalp` | 11,256 | `70eeadf04f12d6ead068f900e99bcdaecf012d2f6fa38b884344f5910b5e97fd` |

## Step 2: AlpaSim 30 scenes (H22.r4, H22.r5)

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| Results, with the correction of 7 Dec appended (scripts/step2/run_step2.sh, analyze.py) | `{data.data8t}/actworld/step2/results.md` | 4,237 | `528a6bf128fd3baf3fef98d8c98be9daa0a49e62f969e49f781e8d0768273623` |
| Driver state | `{data.data8t}/actworld/step2/state.json` | 209 | `dc795931704ae8a899c7e5ffc954c3387d865f1f0d2a0ef7c19267913ea86b6d` |
| Driver log | `{data.data8t}/actworld/step2/driver.log` | 2,611 | `105f99d2cdc023574d555844154815ad79cb32893980d76a33219d2bfc89a4f9` |
| tools.gate compare, text | `{data.data8t}/actworld/step2/logs/compare_alpasim.txt` | 3,589 | `a576a2592269dbbd591b50c1930dab6be0d9c3d1b7f6fc2e3858ebea959646fa` |
| tools.gate compare, JSON | `{data.data8t}/actworld/step2/logs/compare_alpasim.json` | 7,213 | `a4506540a59da4e1dc2c6c644105cf8477c8dcd443f9272eb06128f6e7e0258e` |
| tools.gate compare re-paired with `--allow-config driver_profile`: NEUTRAL | `{data.data8t}/actworld/step2/logs/compare_alpasim_allow_driver_profile.txt` | 3,387 | `d4b74e9f0c1a313b911d8a77a962f24a29edb76681f738eaf4e6bf8a56022146` |
| Analysis (per-scene differences, pick rate, rule) | `{data.data8t}/actworld/step2/logs/analysis_alpasim.md` | 3,231 | `3801d827b0d0197bd1ff4a592e197a322e9a06cc9b58508a1ebd505323f09759` |
| actworld's pick log, 1,170 plans | `{data.data8t}/actworld/step2/picks/actworld_alpasim.jsonl` | 961,150 | `7e1b3ba1c437509f393e6d9543a889a7846c9cceb1b8efeb06ed65aa7955fd83` |
| H22.r4, per-scene records (run 20261206T180744-538ed6) | `{data.data8t}/actworld/step2/runs/alpasim/drivejepa/20261206T180744-538ed6/samples.jsonl` | 18,854 | `9367805e66d5f42896620be611aca3c37873e0ba2d8007bc53da19abf2f69075` |
| H22.r5, per-scene records (run 20261206T235045-d81010) | `{data.data8t}/actworld/step2/runs/alpasim/actworld/20261206T235045-d81010/samples.jsonl` | 19,309 | `dd4e8ca2b3c53d6c26aa054f97cbfa1473e174aa3cc44b15fff180a74397e73c` |

## Step 3: neuroNCAP official set (H22.r6, H22.r7)

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| Results (scripts/step3/run_step3.sh, analyze3.py) | `{data.data8t}/actworld/step3/results.md` | 5,047 | `4c541a0c53df4bdd705ec7340a92a1cd08d995f8f8abd9ec87917b3beeb2dc31` |
| Driver state | `{data.data8t}/actworld/step3/state.json` | 388 | `d0d95dbbe5d8f53637bff42a1c45bdbe79ce7b27fa945b9b00e9d1cee00e368e` |
| Driver log | `{data.data8t}/actworld/step3/driver.log` | 899 | `fbeb4406711083043eb7bf58b4ece1757a65480c8c256e0be46d5f8b68126cb0` |
| tools.gate compare, text | `{data.data8t}/actworld/step3/logs/compare_neuroncap.txt` | 2,907 | `c3f01bf409d1e5b6cce01bc7512d2877fe5ba9f6f828c7b51485309b93574664` |
| tools.gate compare, JSON | `{data.data8t}/actworld/step3/logs/compare_neuroncap.json` | 2,913 | `8e2690aa91baa9d77c568a02cba3eaa6bf1871e16a70617dc8b8882b8df27c78` |
| Analysis (both clusterings, collisions, per type, sorted differences, pick rate, rule) | `{data.data8t}/actworld/step3/logs/analysis_neuroncap.md` | 4,572 | `8e954792b0746af9d892b8f8322a194a4927e225bbaa605edf8950ab6f81af9b` |
| Analysis, JSON | `{data.data8t}/actworld/step3/logs/analysis_neuroncap.json` | 1,324 | `e0cd3f68b2fc95fdc57c69766961da8ca6ebad42ded4c4ae35c2f8c3dc690db7` |
| actworld's pick log, 15,214 plans | `{data.data8t}/actworld/step3/picks/actworld_neuroncap.jsonl` | 12,581,132 | `1a4da2f8bb713133b112974ef13aaf5e3459642968d5d7bc09896c984cc616b9` |
| H22.r6, per-sample records (run 20261207T064622-a9117d) | `{data.data8t}/actworld/step3/runs/neuroncap/drivejepa/20261207T064622-a9117d/samples.jsonl` | 50,954 | `575464f93388b98cd6004474c92da1b80fe5da8e21fe452f6db5a08d44ecfe39` |
| H22.r7, per-sample records (run 20261207T122458-b5cf2f) | `{data.data8t}/actworld/step3/runs/neuroncap/actworld/20261207T122458-b5cf2f/samples.jsonl` | 50,978 | `62252a8d8d5ef083d30d7e6f4df43ef92285243d4f947738bb90b4b438cf1d80` |

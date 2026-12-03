# Pointers — what H21 produced that is not in the repository

Nothing below is committed: checkpoints by rule (`.gitignore`, `docs/checkpoints.md`), the rest for size. Locations are
templates: `{weights}`, `{runs}` and `{data.NAME}` come from `gallops.toml`. At the training site these have not been
moved into the template layout; the "where it sits" column says where each one is.

## Weights

| Item | Template location | Where it sits at the training site | Bytes | sha256 |
|---|---|---|---:|---|
| The reach-look model, step 23,506 of 23,506 (`H21.reach-look`): the trainable tensors only (LoRA A/B of the 24 blocks, neck, agent decoder, planner, looks, fact heads), no sidecar | `{weights}/run3c/run3c_v33_main_mb32_opt_from20148/step_000023506/weights_step23506.pt` | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from20148/weights_step23506.pt` | 84,660,077 | `5b44d9b08cb89815cb9177b9e17359f641322d8306b65027a2d37c63d28198c0` |
| WA-JEPA's released encoder, the frozen base the checkpoint above adds to (H01's, H18's; the run and the adapters load it by path) | `{weights}/WA-JEPA/model_state_dict.pt` | `{data.paddock_dump}/weights/WA-JEPA/model_state_dict.pt` | 1,575,763,741 | `e1d3be013de7dbaa5a6c30925a0d2f91e6ce1a6b17a75ca73fe01a1abe6d6408` (H18's POINTERS) |

The run's other checkpoints (steps 0, 2,000 and the end of passes 1 to 6) sit in the three run folders below, not hashed:
none was evaluated beyond the held-out reports. `resume_step23506.pt` beside the last one holds the optimizer state:
`{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from20148/resume_step23506.pt`, 158,768,250 bytes, sha256 `fe78e8e13ebd932bf470354d2d8b596e85344c32b932a0bbc18a607b559b80d9`.

## Training record

The run trained in three segments, each a new folder that never overwrote the one before (see the run's notes in
experiment.toml): `run3c_v33_main_mb32_26nov` (steps 0 to 18,068, when the box froze), `..._opt_from16790` (from that
folder's step-16,790 checkpoint to step 20,161, when the process was killed) and `..._opt_from20148` (from step 20,148 to 23,506).

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| `run3c_v33_main_mb32_26nov`: arguments | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_26nov/args.json` | 610 | `81e46dbe6c115c75cefdc39bea8fb03f5a6cc52b1abd6ca208d7b515fc9d6b8c` |
| `run3c_v33_main_mb32_26nov`: loss weights, offsets, pick defaults, trainable counts | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_26nov/setup.json` | 1,731 | `c5920b803dcf310ae0e1a157b8168eafb6bf50e9519d0341abbdcb46e9eee5d7` |
| `run3c_v33_main_mb32_26nov`: per-step losses and timings | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_26nov/train_log.jsonl` | 98,943,062 | `44d8e82232e20fb96843831586f30cb496165790005d3da4c6e61d24d5dcdcc8` |
| `run3c_v33_main_mb32_opt_from16790`: arguments | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from16790/args.json` | 756 | `5819f47293b8d23a7b5ebc43a759d44cd4024db639d19b2f51b648094a738b95` |
| `run3c_v33_main_mb32_opt_from16790`: loss weights, offsets, pick defaults, trainable counts | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from16790/setup.json` | 2,140 | `fe437127b1b4d2d30e8bce84785a478eb930ff70338ccf04759da789c0f3094d` |
| `run3c_v33_main_mb32_opt_from16790`: per-step losses and timings | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from16790/train_log.jsonl` | 18,464,993 | `f374503551a0f4016aa956b289ea1c49841d485a147c93f1c8076f4690a53c02` |
| `run3c_v33_main_mb32_opt_from20148`: arguments | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from20148/args.json` | 764 | `9fb0c0ab767614b681d0053364b7c52655583f589285db4ab77c9fb971dd481e` |
| `run3c_v33_main_mb32_opt_from20148`: loss weights, offsets, pick defaults, trainable counts | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from20148/setup.json` | 2,156 | `14d3d0bdfe9afecc3cc4cbea257da2ea5117a24fb9a4f0713f5679ebd4e38a45` |
| `run3c_v33_main_mb32_opt_from20148`: per-step losses and timings | `{data.paddock_data}/run3c/runs/run3c_v33_main_mb32_opt_from20148/train_log.jsonl` | 18,391,041 | `47056004b95e9db9192e0159ef2874cc9f1191aa83965293909dc9d013f9c003` |

## Held-out reports (Part 5a: 1,008 NAVSIM + 1,008 LEAD held-out samples, the same draw each time)

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| step 0 (the step-0 baseline every report compares with) | `{data.paddock_data}/run3c/part5a/run3c_v33_main_26nov/step00000/results.json` | 236,852 | `42332d3b0ceee8ee375f064c2cb4dad28e018f4af7be1b1e1f88376d753abdbb` |
| step 2,000 (clean re-run, labeller cap 5 GB) | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_26nov/step02000_lab5b/results.json` | 251,488 | `54d4812b7928bc032e464934f3512a83133bdb6cd9de1fc249dbde2ff0797f18` |
| step 2,000 (first attempt: 56 NAVSIM labeller OOMs; kept) | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_26nov/step02000/results.json` | 253,382 | `2fb04a2b36b15f0b8ec5bf750ba615c3bd884276a54d4ac49f7a01c6f168bfad` |
| pass 1, step 3,358 | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_26nov/step03358/results.json` | 253,136 | `56e4847a984776bed6c36a59604be1f35ce22f5e49c112762e679a568f7b4140` |
| pass 2, step 6,716 | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_26nov/step06716/results.json` | 254,332 | `7b3219a3cfeca8f1cc5aa34f7e3d44482eb1e4a3cfdb9b6c0115daa7899354a0` |
| pass 3, step 10,074 | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_26nov/step10074/results.json` | 254,420 | `dbf6204ea4e0e4a9ad257f063f2a683791e795174ab75168ea4742ebbbc2754f` |
| pass 4, step 13,432 | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_26nov/step13432/results.json` | 254,750 | `e70fb1d4141ec39984040759545799ccbeccff6f249127b42806485616efd469` |
| pass 5, step 16,790 (88 label errors: 928 NAVSIM + 1,000 LEAD labelled) | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_26nov/step16790/results.json` | 255,753 | `102a6291c1380ad2962efa66197aa283224c72039e8a02250067a88faf6d07ed` |
| pass 6, step 20,148 | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_opt_from16790/step20148_b/results.json` | 255,071 | `c86438a2079d08ab6485935fe79584ff758f37e0be7c7e3eb09cee61e9471514` |
| pass 7, step 23,506 (the gated checkpoint) | `{data.paddock_data}/run3c/part5a/run3c_v33_main_mb32_opt_from20148/step23506/results.json` | 255,022 | `442bc0d5b8933cc66cc8649ee77507dee6b9ec257a4499acec73aa569d60b060` |
| pass 7 report page (the published copy is linked from README.md) | `{runs}/run3c/part5a/report/run3c_v33_main_mb32_opt_from20148_step23506.html` | 261,317 | `f46f4db0fefb3f9200b074065584c0bfee5998576870bbf79fb9e6bf6cd85e4c` |

## The regression gate, 2–3 Dec

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| Gate verdict: KITScenes, nuScenes, neuroNCAP quick and closed (CONFIG DIFFERS on the camera keys, as printed) | `{runs}/gate-run3c/verdict_run3c.json` | 30,390 | `1df608f2fc3a78509ffa94b71ea19249d5556deb4cfa28ecad8fbc324ce3ceac` |
| Gate verdict: NAVSIM (model run3c_nav) | `{runs}/gate-run3c/verdict_run3c_nav.json` | 9,099 | `294ae1e18e8cde7095fa0dda17a5cca2c028803a0b84b3894788c33097250b4d` |
| Gate verdict: AlpaSim quick and closed (CONFIG DIFFERS, as printed) | `{runs}/gate-run3c/verdict_run3c_alpasim.json` | 13,373 | `7d8ff82d4cf08a8d8d401bf0e55292eadc412e0979d2c0ad802e31c95b62a19a` |
| Gate verdict: Bench2Drive quick and closed (CONFIG DIFFERS, as printed) | `{runs}/gate-run3c/verdict_run3c_b2d.json` | 12,242 | `2fad81addd5b3af32a93d97b87e8b5fd92d6dfe899b25f0ca8d5cd628ac906f7` |
| The gate's run3c manifest with allow_config added (cameras; KITScenes also cameras_supplied) | `{runs}/gate-run3c/manifest_run3c_allowed.toml` | 1,231 | `203e87823cfd11e26d9da2f8a939f1e71e69aebb2b28f76ff838bed743b0ab43` |
| Re-pair by `tools.gate check`: KITScenes, nuScenes, neuroNCAP quick and 15 pairs (the record's numbers) | `{runs}/gate-run3c/check_run3c_allowed.json` | 28,645 | `5ec6c94aae8a6dcc4222f123a7e3dcf8bf8b9e0702449ed316999b37e03a612e` |
| Re-check by `tools.gate check` of the gate's run3c_nav manifest: NAVSIM (nothing to allow) | `{runs}/gate-run3c/check_run3c_nav.json` | 8,930 | `b4de5a787afd8c2083522e2f4554edb847876bf72321477e27ee664f89837439` |
| The gate's Bench2Drive manifest with cameras allowed | `{runs}/gate-run3c/manifest_b2d_allowed.toml` | 710 | `649dac7e08d3e8c5e3e1a9886493e7146da77a6eef5bd59dc46561e7d21fd015` |
| Re-pair by `tools.gate check`: Bench2Drive route 3717 and 7 routes | `{runs}/gate-run3c/check_b2d_allowed.json` | 11,436 | `71beb9fad03c1ccd2a9125aa6f3b4eee7aaba937bec7c1f05514519c5e13dbc8` |
| The gate's AlpaSim manifest with cameras, bridge_args, driver_config, driver_profile allowed | `{runs}/gate-run3c/manifest_alpasim_allowed.toml` | 781 | `fb65a2c8e7723b42be996311ed9ecb3823f1424a30981f1e0225eaaabbb75d44` |
| Re-pair by `tools.gate check` from gate-oct27-alp: AlpaSim clip 04749bb9 and 10 scenes | `{runs}/gate-run3c/check_alpasim_allowed_alpwt.json` | 12,127 | `dd23777e0a6d2ab429c251659aa1f68ef49ad3c9f914a3111951c1be3475b5c0` |
| Gate manifest, model run3c | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c/manifest.toml` | 1,042 | `e8c9d3ccea05df4b8248f4a997cc617d5c0e34744d9dfd4c090bb2d02eb52d3c` |
| Gate manifest, model run3c_nav | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c_nav/manifest.toml` | 306 | `ca146174932d647ff1c95f9e15b55136ce1ea4409dfb3a1e2d09c558c993c6b9` |
| Gate manifest, AlpaSim | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c-alpasim/manifest.toml` | 566 | `64588c7f42311c40e558cddfb6e63d33d630c129c9adcb88a5ed1382c3d1cee5` |
| Gate manifest, Bench2Drive | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c-b2d/manifest.toml` | 595 | `01576601ea58a51e5224f28bfc373803e7035664af5e46b02f3df03f7825c398` |

A first re-pair by `tools.gate compare --allow-config` (the `compare_*_allowed.json` files beside these, kept) gave the same
numbers everywhere except KITScenes: `compare` takes no subset, so it counted the 37 `overlap_train_val` keyframes the gate
leaves out (2.5212 -> 2.4414 over 140 scenes). The `check_*.json` files above replace them.

Gate runs (paddock run ids): kitscenes `run3c:20261202T170841-14040c`, nuscenes `run3c:20261202T170814-1cac2f`, navsim
`run3c_nav:20261202T174205-e425cd`, neuroncap quick `run3c:20261202T170805-ce2a05`, neuroncap `run3c:20261202T171945-3e0596`,
bench2drive quick `run3c:20261202T183452-72504b`, bench2drive `run3c:20261202T184307-bde7fd`, alpasim quick
`run3c:20261202T174905-4ac2a5`, alpasim `run3c:20261202T175505-10159a`. Baselines: the queue's stored Drive-JEPA runs named in
paddock's `baselines_queue_drivejepa.toml` (the same runs H18's gate paired with).

## Built data it trained on

The NAVSIM and LEAD inputs, fact labels and pool pack are H18's (its POINTERS), read and never written. What this run built
is pinned by two sha256 manifests written on 3 Dec (`sha256sum` lines, sorted by path). Hashing them after the run still
pins what it read: no file in them is newer than the run's start (26 Nov 20:10). The index's newest file is from 26 Nov
16:34, the teachers' 16:35, the LEAD target's 25 Nov 20:00, and 0 of the 268,018 image copies are newer.

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| Manifest of the run-built inputs, 35 files: `run3c/index/` (matched pairs, rule pairs, calibration, stored EPDMS, expert-clean flags; `scripts/run3c/data/build_index.py`, the expert-clean flags by `scripts/run3c/part3c_checks/checks.py`), `run3c/part3_v33/teachers/` (`.../part3_v33/teachers/rebuild_v33.py`), `run3c/part0b/lead_target/` (`.../part0b/lead_target/build_target.py`). The record's `manifest_sha256` | `{data.paddock_data}/run3c/manifests/run3c_built_inputs_sha256.txt` | 3,548 | `aba6b129905cdf4d4953f19154302c9eedddabdadb0644075c9184216a430623` |
| Manifest of the NAVSIM L1 and R1 copies, 268,018 JPEGs, 15 GB at `{data.paddock_data}/navsim-l1r1/navsim/` (`scripts/run3c/part0b/navsim_lr/copy_l1r1.py`) | `{data.paddock_data}/run3c/manifests/navsim_l1r1_sha256.txt` | 40,738,736 | `11a567f5960ef8c901914d23e5f2909cf24afb40b3f2c941fc46af52c320abf7` |
| The copy's report: 103,288 samples; all 8 L1/R1 frames present for 84,802, none for 10,247; 0 errors | `{data.paddock_data}/run3c/part0b/navsim_lr/copy_result.json` | 7,760 | `26003e13aa2389705db792c05c522b4042aad85492845399c41e4db4122dc7f1` |

Files the run did **not** read sit beside these: `index/expert_clean_v33_*.npz` (6 gates; the run reads the 5-gate
`expert_clean_{ds}.npz`) and `part0b/teachers/` (ranked by T4; the run reads `part3_v33/teachers/{ds}_dmin1.0.npz`).
The adapter's docstring (`paddock/gate-oct27/run3c/policy.py:13-14`, as it ran) says L1 / R1 were present in 20 % of
training samples; the copy's report above is the measured share.

## Adapter checks

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| Golden check, re-run 3 Dec on the hashed files: 50 held-out NAVSIM samples through five feeds (README, How it is fed) | `{data.paddock_data}/run3c/infer_golden/golden_n50_03dec_rerun_b/golden.json` | 17,051 | `7d708fa2318f1aa3abf151867210fdbe423466f08f64a67107f713f5544d9115` |
| Geometry check per benchmark, re-run 3 Dec (identical to the 2 Dec file) | `{data.paddock_data}/run3c/infer_golden/geometry_03dec_rerun/geometry.json` | 14,605 | `b9cdbecd58fa9944dcca95165e315583f6af64cad4ca6e4a7d2f475a66bf01af` |
| sha256 of `run3c_infer.py`, `golden_nav.py`, `geometry_check.py` and both adapters' `policy.py` at the re-run (equal to AS_RUN_SHA256.txt) | `{data.paddock_data}/run3c/infer_golden/rerun_03dec_inputs_sha256.txt` | 563 | `c48956231c98d4db67ccd5c982825db87c1651a3382f839d62c1f50a71554bb1` |

The first runs of these checks, 2 Dec (`infer_golden/golden_n50_02dec_b/`, `geometry_02dec/`), predate the last edits of
`run3c_infer.py`, `golden_nav.py` (22:36) and the adapters (22:30); the re-run gives the same numbers, timings aside.

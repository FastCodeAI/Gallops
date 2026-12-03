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
| KITScenes, re-paired with cameras and cameras_supplied allowed | `{runs}/gate-run3c/compare_kitscenes_cameras_allowed.json` | 4,531 | `654c0b024604f6ebb337e628025a87b588d4fe809cd177dd59a824fce1d5da88` |
| nuScenes, re-paired with cameras allowed | `{runs}/gate-run3c/compare_nuscenes_cameras_allowed.json` | 5,857 | `5b152eed85942c7fba6bc47e508c6868835aa11bd3bdc93263cdd911549ecbd2` |
| neuroNCAP quick, re-paired with cameras allowed | `{runs}/gate-run3c/compare_neuroncap_quick_cameras_allowed.json` | 8,785 | `caf312724ef172554fbd551c74bcd28dfeb4b44a28616adf0ea61c4ad95e091c` |
| neuroNCAP 15 pairs, re-paired with cameras allowed | `{runs}/gate-run3c/compare_neuroncap_cameras_allowed.json` | 9,432 | `b588b567c3fc45a8d736e3472cc8708bbf767f3d73d20f4ec05ba995244effb5` |
| Bench2Drive route 3717, re-paired with cameras allowed | `{runs}/gate-run3c/compare_bench2drive_quick_cameras_allowed.json` | 5,760 | `1139223a947c52adcdd612ed7726f4ece0fb04bcc81c9137ada7a4e45243494a` |
| Bench2Drive 7 routes, re-paired with cameras allowed | `{runs}/gate-run3c/compare_bench2drive_closed_cameras_allowed.json` | 5,715 | `a54d4205322459bfc121447fd9b8aa536b3cadc804a2c5c4ec8da69cefaf7a27` |
| AlpaSim clip 04749bb9, re-paired with cameras, bridge_args, driver_config, driver_profile allowed | `{runs}/gate-run3c/compare_alpasim_quick_config_allowed.json` | 6,183 | `b2e45b1666d2afc9c0bd7020558cc6bc686fe26a6d3a27d71614f74c8eb8b514` |
| AlpaSim 10 scenes, re-paired as above | `{runs}/gate-run3c/compare_alpasim_closed_config_allowed.json` | 5,984 | `63aa92f2c2b6ded3a4a8ce79b951f80dbbdd19808ff33ce67b2c9388153e0056` |
| Gate manifest, model run3c | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c/manifest.toml` | 1,042 | `e8c9d3ccea05df4b8248f4a997cc617d5c0e34744d9dfd4c090bb2d02eb52d3c` |
| Gate manifest, model run3c_nav | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c_nav/manifest.toml` | 306 | `ca146174932d647ff1c95f9e15b55136ce1ea4409dfb3a1e2d09c558c993c6b9` |
| Gate manifest, AlpaSim | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c-alpasim/manifest.toml` | 566 | `64588c7f42311c40e558cddfb6e63d33d630c129c9adcb88a5ed1382c3d1cee5` |
| Gate manifest, Bench2Drive | `{data.p3_renesas}/paddock-runs/gate-oct27/gate/smoke/run3c-b2d/manifest.toml` | 595 | `01576601ea58a51e5224f28bfc373803e7035664af5e46b02f3df03f7825c398` |

Gate runs (paddock run ids): kitscenes `run3c:20261202T170841-14040c`, nuscenes `run3c:20261202T170814-1cac2f`, navsim
`run3c_nav:20261202T174205-e425cd`, neuroncap quick `run3c:20261202T170805-ce2a05`, neuroncap `run3c:20261202T171945-3e0596`,
bench2drive quick `run3c:20261202T183452-72504b`, bench2drive `run3c:20261202T184307-bde7fd`, alpasim quick
`run3c:20261202T174905-4ac2a5`, alpasim `run3c:20261202T175505-10159a`. Baselines: the queue's stored Drive-JEPA runs named in
paddock's `baselines_queue_drivejepa.toml` (the same runs H18's gate paired with).

## Built data it trained on

| Item | Where it sits at the training site | Note |
|---|---|---|
| NAVSIM and LEAD inputs, fact labels, pool pack | as H18 (its POINTERS): Phase 1's NAVSIM copies, `lead_inputs_v2`, `{data.paddock_data}/run3b/pack_v2/` | read, never written |
| NAVSIM L1 and R1 images (the two extra views), local copy | `{data.paddock_data}/navsim-l1r1/` | copied by `scripts/run3c/part0b/navsim_lr/copy_l1r1.py` |
| Index: matched pairs, rule pairs, expert-clean flags | `{data.paddock_data}/run3c/index/` | built by `scripts/run3c/data/build_index.py` |
| Teachers re-ranked by the default pick on true facts (d_min 1.0 m), calibration offsets | `{data.paddock_data}/run3c/part3_v33/` | `scripts/run3c/part3_v33/teachers/rebuild_v33.py`, `.../offsets/offsets_haz.py`; the offsets are also in each `setup.json` |


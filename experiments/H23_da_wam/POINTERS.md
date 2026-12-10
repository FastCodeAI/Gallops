# Pointers — what H23 uses or produced that is not in the repository

Nothing below is committed: weights by rule (`.gitignore`, `docs/checkpoints.md`), the rest for size. Locations are
templates. `{weights}` and `{runs}` are paddock's roots at the training site (its `[roots]`). `{data.dawam}` is H23's
work folder, and `{data.dawam_nas}` is the folder on the shared NAS that holds r2's cache. `{data.navsim.exp}` is
the NAVSIM experiment root that paddock's `drivejepa` model reads.

## Weights

The authors' release, downloaded 2026-12-07 by `{data.dawam}/downloads/fetch.sh` (640 bytes, sha256
`67028dc73cabc7f67acaea041a4fe7dac74dfafb1deb318ba2ad5222dcf24972`). `navsim_final.ckpt` came from the DA-WAM
Hugging Face release (`Ruiguo1/DA-WAM`) that upstream's README (LeapWM/da-wam at 2a97caf) points to.
`vjepa2_1_vitl.pt` came from the same release, under `checkpoints/`. Nothing here was trained by H23.

| Item | Template location | Bytes | sha256 |
|---|---|---:|---|
| Released DA-WAM, NAVSIM final checkpoint (paddock's `DAWAM_CHECKPOINT`) | `{weights}/DA-WAM/navsim_final.ckpt` | 2,589,226,131 | `7aa1d473c2a60a041c55bd4445a9c63726d53ef92afa20a9eb07f4ccd6a92de1` |
| V-JEPA 2.1 ViT-L, the encoder DA-WAM loads (paddock's `DAWAM_PRETRAIN`) | `{weights}/DA-WAM/vjepa2_1_vitl.pt` | 5,151,198,524 | `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6` |
| Released Drive-JEPA, the baseline and r2's frozen base | `{data.navsim.exp}/Drive-JEPA-cache/drive_jepa_perception_based_agent_vitl_v2.ckpt` | 3,735,352,913 | `740335c800e248598949c2f3c70700da79fe52f5fdc282b887d08fe112d30d05` (H22's POINTERS) |
| H23.r1's small model, A3 (the safety round), last epoch | `{data.dawam}/exp/ke/h22_small_a3/12.07_23.34/checkpoints/last.ckpt` | 2,589,226,528 | `b50b71b73499b8627a3dae13706242555765282afe7eb739b3d041c366a54e6e` |

r1's run folders are named `h22_small_*` because the experiment was registered as H22 before the clash with
Siddesh's ActWorld record (see README). A2's checkpoint, which A3 started from, is
`{data.dawam}/exp/ke/h22_small_a2/12.07_20.38/checkpoints/last.ckpt` (not hashed, not evaluated).

## Gate and benchmark records

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| The gate's manifest for the released weights (`gate.toml` here is this file with the queue's root as a template) | `{runs}/gate/smoke/dawam-released-fix/manifest.toml` | 2,307 | `1c7bf2c9f297d7f2fbd107d17053d4fed46b3e530af16c19852fab0cf2a11502` |
| `tools.gate check` on it, as JSON (overall FAIL) | `{data.dawam}/bench/released_all_fix.json` | 41,674 | `04eb772f9ea5d2ad89619abc01ce9664af7764cb0e01118958d33111cc41bbb8` |
| The gate's AlpaSim 10, re-paired with `--allow-config driver_profile` (NEUTRAL) | `{data.dawam}/bench/alpasim10_allow_driver_profile.json` | 4,762 | `15d4276d3e49123c8fd7cf1fb35aea2363437880e67c18312829effbd70fe3f5` |
| AlpaSim 30, paired against H22's Drive-JEPA run (`tools.gate compare`) | `{data.dawam}/bench/alpasim30_compare.json` | 4,908 | `60bf089bf01032c1dbbf11121ea0f4e8c305368b2fbbb47a61ef8587b1bf4f41` |
| AlpaSim 30, released DA-WAM's per-scene records (run 20261208T081016-5fcf43) | `{runs}/alpasim/dawam/20261208T081016-5fcf43/samples.jsonl` | 18,828 | `3f56b3aec8f43a5013278e02c1f45185b271e292ec9d708075cbae218b81220c` |
| AlpaSim 30 summary, as printed | `{data.dawam}/bench/SUMMARY.txt` | 2,759 | `c26234430dd4389dba625bb9cf7dd9ded05567faa49b12920edd37dda099c3af` |
| r1 (A3) against Drive-JEPA, NAVSIM gate set | `{data.dawam}/bench/ours_navsim_fix.json` | 9,206 | `1e96c53a6cf9a8d7bac84999b0c45d8a8142665d1c1ee887a705475fd5fb2358` |
| r1 (A3) against Drive-JEPA, KITScenes | `{data.dawam}/bench/ours_kitscenes.json` | 4,288 | `22248e711b631f09eeda25e844f33ea30af304a960d7619cf73a56bcd0bbe63b` |
| r1 (A3) against Drive-JEPA, nuScenes | `{data.dawam}/bench/ours_nuscenes.json` | 5,707 | `d31b0963aa14e43e224c5ee38fc55296b056873a49378870e351e2b6ebd6e0ab` |

The candidate runs' `run.json` and `metrics.json` are in the paddock checkout's `results/` (branch mitish/dawam,
untracked there). Per-sample records are under `{runs}/<bench>/dawam/<run id>/`.

## Bench2Drive beyond the gate's 7 routes

| Item | Where it sits at the training site | Bytes | sha256 |
|---|---|---:|---|
| Released DA-WAM, the gate's 7 routes (run 20261208T061654-4f375c) | `{runs}/bench2drive/dawam/20261208T061654-4f375c/samples.jsonl` | 2,156 | `6e9e7114a3129e48aecb92603743bc94f67a7eb9fb717d83ddaf38db34e2fde1` |
| Released Drive-JEPA, the gate's 7 routes (the queue's run 20261204T050331-0ebf38) | `{runs}/bench2drive/drivejepa/20261204T050331-0ebf38/samples.jsonl` | 2,160 | `ecd27ef0546a201620e1cd167e1b0a068f7582d4be216443391e12cc46267e09` |
| Released DA-WAM, 13 more routes (run 20261208T145351-1cffbd; scripts/b2d20.sh) | `{runs}/bench2drive/dawam/20261208T145351-1cffbd/samples.jsonl` | 4,001 | `1a67803b49e4e38df7e2e229b7fd0bbe36bbc93e84dc1f437de954bd835a980f` |
| Released Drive-JEPA, the same 13 (run 20261208T165947-6d979e; scripts/b2d13_dj.sh) | `{runs}/bench2drive/drivejepa/20261208T165947-6d979e/samples.jsonl` | 3,988 | `8ed1a6a7d2525c706a56ad35b561ef0b964bb7b68d2827ee00dc3fbb351798da` |

The 30-route run that P9 judges (scripts/b2d30.sh) is added here when it ends.

## H23.r2 (frozen base)

| Item | Where it sits at the training site | Notes |
|---|---|---|
| The training cache: features and 0.5 s future targets for navtrain | `{data.dawam_nas}/cache_full/` | 79,572 scenes, each `da_wam_feature.gz` + `da_wam_target.gz`. The builder kept 77 % of navtrain's 103,288 (r1's 10 % cache kept 83 %), with no errors logged. Built 2026-12-08/09 by scripts/cache_full.sh under scripts/cache_guard.sh. Not hashed: a directory tree |
| DA-WAM's anchor scores (the authors' release) | `{data.dawam}/da_wam_cache/anchors_scores_v1_full_fp16/` | 1,194 logs |
| The 1-epoch pipeline test on r1's 10 % cache (val score 0.868; not a result) | `{data.dawam}/frozen_test.log` | killed after its epoch ended, with the rest of that night's jobs |

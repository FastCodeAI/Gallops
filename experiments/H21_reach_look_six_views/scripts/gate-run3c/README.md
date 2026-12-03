# Run 3C regression gate — adapter and launchers (02 Dec 2026)

Checkpoint: `run3c_v33_main_mb32_opt_from20148/weights_step23506.pt` (sha256 5b44d9b0…). Pick: v3.3 default formula on round 4.

## Files
| What | Where |
|---|---|
| Inference + preprocessing + comfort | `{runs}/run3c/infer/run3c_infer.py` |
| Golden check (50 held-out NAVSIM) | `run3c/infer/golden_nav.py` → `{data.paddock_data}/run3c/infer_golden/golden_n50_02dec_b/` |
| Geometry check | `run3c/infer/geometry_check.py` → `{data.paddock_data}/run3c/infer_golden/geometry_02dec/geometry.json` |
| Adapters (uncommitted) | `worktrees/gate-oct27{,-alp}/src/paddock/adapters/models/run3c{,_nav}/` |
| AlpaSim profile | `worktrees/gate-oct27-alp/.../benchmarks/alpasim/harness.py` `DRIVER_PROFILES["run3c"]` |
| Launchers | `run_gate.sh`, `b2d_run3c.sh`, `alp_run3c.sh` (this dir); smoke: `smoke.sh` |

## Knobs (model.yaml env; `--env` overrides)
| Knob | Default | Bench2Drive launch |
|---|---|---|
| RUN3C_SCORE_DOMAIN | navsim (NAVSIM history comfort per path) | lead (comfort = 1) |
| RUN3C_JPEG_Q | 95 (Phase 1's re-encode) | 0 (LEAD views not re-encoded) |
| RUN3C_FOLLOW | unknown | straight |
| RUN3C_EGO_X_OFFSET | 0 | 1.3886 (actor origin → rear axle) |
| RUN3C_DISTORTION | none (run3c_nav: navsim mean D) | none |
| RUN3C_CAMERAS | all six (run3c_nav: F0 L0 R0 B0) | all six |

## Subsets → model
kitscenes, nuscenes, neuroncap_quick, neuroncap: `run3c` (run_gate.sh). navsim: `run3c_nav` (run_gate.sh).
bench2drive_quick, bench2drive: `run3c` + B2D env (b2d_run3c.sh). alpasim_quick, alpasim: `run3c` in gate-oct27-alp (alp_run3c.sh, `sg docker`).

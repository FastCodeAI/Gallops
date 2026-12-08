# H22 — ActWorld-JEPA's plan-conditioned reranker on released Drive-JEPA

**Owner:** Siddesh · **Started:** 2026-11-26 · **Status:** done, verdict inconclusive, closed 8 Dec 2026 (D26)

The facts — runs, data, checkpoints, results, gate verdicts — live in
[experiment.toml](experiment.toml) and are rendered into the repository README. This page is the
account: why, what was done, what it showed, and what was decided. Off-repo files are listed with
bytes and sha256 in [POINTERS.md](POINTERS.md).

Registered as H21 on its branch; renumbered H22 before main, where H21 is the reach-look record (#42).
The scripts keep the names they ran with (`H21_ACTWORLD_*` variables, `h21_step*_boot.sh`).

## Why

ActWorld-JEPA (arXiv 2611.16579, code adept-thu/ActWorld-JEPA, Apache-2.0) is built on the same
released Drive-JEPA checkpoint paddock already runs. It freezes the whole base (encoder, 32
proposals, scorer) and adds a small world model under `_actworld_planner` that predicts how each
proposal's future unfolds and corrects the base's score by a bounded amount. Three frozen
selectors then decide whether to accept that correction, which candidate and which trajectory
variant. The authors report NAVSIM v2 navtest EPDMS 0.916. If the gain held on the gate's other
benchmarks it would be a change of pick alone, on weights the team already trusts.

## What was done

Nothing was trained. Every run uses the authors' release on released Drive-JEPA, pinned by sha256.

- **Step 0, the adapter** (paddock model `actworld`, branch `actworld-adapter`, pushed, no PR).
  Check 1: the base inside ActWorld's file is released Drive-JEPA bit for bit. Check 3: the release
  does not load as published (two fields its own restore checks are missing); they are supplied in
  memory, no tensor changed. Check 4 and the momentum-on parity check: with the reranker off,
  `actworld` drives `drivejepa`'s exact plans, momentum off and on.
- **Score-gap runs, H22.r1–r3.** r1: full navtest with the released settings, through paddock and
  through the authors' own `run_navtest.sh`. r2: the legacy critic. r3: r1's model in paddock's
  streamed mode, where momentum is fed.
- **Step 1, the four-way gate** (H22.step1). D+m, D, A+m and A (Drive-JEPA or ActWorld, momentum on
  or off), one queue job each at `--tier all`, paddock 9ace6b50. The queue pairs each model with
  itself; the cross-model pairs are [gate.toml](gate.toml), and the interaction
  (A+m − D+m) − (A − D) is [scripts/interaction.py](scripts/interaction.py). No predictions were set.
- **Step 2, AlpaSim 30 scenes** (H22.r4 D+m, H22.r5 A+m), under a rule committed first (03b9a1f):
  mean A+m − D+m ≥ +0.03, t ≥ 1.0, no scene below −0.3.
- **Step 3, neuroNCAP's official set** (H22.r6 D+m, H22.r7 A+m): 20 scenario-scene pairs × 10
  runs, 200 samples, under a rule committed first (33400ab): mean ≥ +0.15 on the 0–5 score and
  t ≥ 1.5, clustered both on pairs and on scenes.

Steps 2 and 3 ran unattended from paddock's own clone at 9ace6b50
([scripts/step2/](scripts/step2/), [scripts/step3/](scripts/step3/)), and applied their rules
automatically. Each rule's commit is dated before its first run (03b9a1f 17:41Z, r4 18:07Z on 6 Dec;
33400ab 06:41Z, r6 06:46Z on 7 Dec), but both were local commits until the branch was first pushed
on 8 Dec, so that order rests on the commit dates alone (argued, not proof).

## What it showed

- **The published 91.6 is mostly momentum.** The authors' `run_navtest.sh` scores 88.05 here and
  paddock 87.92 (released Drive-JEPA 87.78). The two devkits score the same plans identically under
  one EPDMS definition. Fed momentum (r3), the same model scores 90.72; extended comfort rises
  .489 → .792. ActWorld's script scores without momentum, so it cannot produce its own figure. The
  remaining 0.87 is unexplained; the authors publish no per-term means. The note to them,
  [ISSUE_DRAFT.md](ISSUE_DRAFT.md), is not sent.
- **Open loop, the path improves by about 3 %** (step 1, gate GAIN in both pairs): KITScenes ADE
  2.517 → 2.443 m (t 2.15), nuScenes L2 2.431 → 2.352 m (t 4.56). NAVSIM's EPDMS is unchanged.
- **Closed loop, no gain.**

  | Test | D+m | A+m | A+m − D+m | t | Rule |
  |---|---:|---:|---:|---:|---|
  | Gate subsets (step 1): neuroNCAP 15, Bench2Drive 7, AlpaSim 10 | | | +0.07, +20.8, +0.032 | 0.23, 1.68, 1.13 | none; gate HOLD |
  | AlpaSim, 30 scenes (step 2) | 0.5707 | 0.5624 | −0.008 | −0.24 | FAIL |
  | neuroNCAP, 200 samples (step 3) | 4.064 | 3.998 | −0.065 | −0.93 (pairs), −0.99 (scenes) | FAIL |

- **Side crashes are where it loses** on neuroNCAP: −0.33 (t −1.79), collisions 0.24 → 0.30;
  side-0108 falls from 5.0 to 4.0. Frontal −0.01, stationary +0.04. The final pick differs from the
  base pick on 8.1 % of plans (6.6 % on AlpaSim).
- **No interaction between momentum and the reranker was detected** on any benchmark (step 1); the
  closed-loop subsets are small (MDE 0.22 of AlpaSim's scene score, 96 of Bench2Drive's driving score).

## Decision

Closed, verdict inconclusive: D26 in `experiments/decisions.toml` (8 Dec 2026). The reranker is not
adopted. The gate ended HOLD, not FAIL, and with AlpaSim re-paired (Limits) it is the closed-tier HOLD, so by
[docs/experiments.md](../../docs/experiments.md#deciding) the record closes as inconclusive, though
both closed-loop rules failed. Why the reranker loses on
side crashes is a possible follow-up, not a next step.

## Limits

- AlpaSim's 30 scenes detect a true difference of about 0.10 of the scene score, neuroNCAP's 200
  samples about 0.21 of its 0–5 score (MDE). Smaller effects are not ruled out.
- One release, one setting; the selectors were calibrated by the authors on navtest, so every NAVSIM
  number is `adapted` and `selected-on-report`.
- Every cross-model AlpaSim pair prints CONFIG DIFFERS on one key, `driver_profile` (`drivejepa`
  against `actworld`). ActWorld's `alpasim.yaml` holds Drive-JEPA's settings unchanged, so both AlpaSim
  pairs were re-paired with that key allowed (`tools.gate compare --allow-config driver_profile`): the
  gate's ten NEUTRAL (+0.032, t 1.13), the 30 scenes NEUTRAL (−0.008, t −0.24). That makes the gate's
  HOLD the closed-tier one: every pair decided, nothing regressed, no closed-loop gain.
- neuroNCAP's PDM terms were not computed in step 3 (no drivable-area rasters under its runs root);
  the rule does not use them.
- NAVSIM's per-sample records do not carry the pick, so navtest picks come from the node's own log
  (`ACTWORLD_PICK_LOG`), joined to tokens by trajectory.

# H21 — ActWorld-JEPA's plan-conditioned reranker on released Drive-JEPA

**Owner:** Siddesh · **Started:** 2026-11-26 · **Status:** running (step 0)

The facts — runs, data, checkpoints, results, gate verdicts — live in
[experiment.toml](experiment.toml) and are rendered into the repository README. This page is the
account: why, what was done, what it showed, and what was decided.

## Why

ActWorld-JEPA (arXiv 2611.16579, code adept-thu/ActWorld-JEPA, Apache-2.0) is built on the same
released Drive-JEPA checkpoint paddock already runs. It freezes the whole base (encoder, 32
proposals, scorer) and adds a small world model under `_actworld_planner` that predicts how each
proposal's future unfolds and corrects the base's score by a bounded amount. Three frozen
selectors then decide whether to accept that correction (the gain selector), which candidate
(the candidate selector) and which trajectory variant (the variant selector). The authors report
NAVSIM v2 navtest EPDMS 0.916. If the gain holds on the gate's other benchmarks it is a change of
pick alone, on weights the team already trusts.

## What was done

Step 0 only: register the experiment, build the paddock adapter (`actworld`, paddock branch
`actworld-adapter`), and prove it is wired correctly. No gate jobs and no closed-loop runs.

- **Check 1, the base.** Every tensor of `actworld_navsim_v2.ckpt` outside `_actworld_planner`
  compared with released Drive-JEPA ([scripts/check1_base_identity.py](scripts/check1_base_identity.py)).
- **Check 2, the code.** ActWorld's copy of Drive-JEPA (`navsim_v2/navsim/agents/drive_jepa_perception_based/`)
  diffed against the Drive-JEPA commit paddock pins (`e21f474`).
- **Check 4, parity.** `actworld` with the reranker off against `drivejepa`, momentum off for
  both, on the same 50 navtest tokens.
- **Run H21.r1, reproduction.** Full navtest with the reranker on and the authors' settings,
  through paddock and through the authors' own `run_navtest.sh`.

## What it showed

Filled in as the checks finish; the numbers are in [experiment.toml](experiment.toml).

## Decision

None yet. Step 1, the four arms through the gate, waits on Siddesh.

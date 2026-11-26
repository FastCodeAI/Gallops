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

Step 0, 26 Nov (numbers and strengths in [experiment.toml](experiment.toml)):

- **The base is ours, bit for bit** (check 1), and ActWorld's copy of Drive-JEPA changes no plan at the
  released settings; its comfort weight is Drive-JEPA's 2 (check 2).
- **The release does not load as published** (check 3): the checkpoint lacks two fields upstream's own
  restore checks. Supplied in memory (no tensor changed), the adapter passes paddock's verify.
- **Wired correctly** (check 4): with the reranker off, actworld drives drivejepa's exact plans
  (50 of 50, 0.0 m). With it on, the A arms differ from D by reranking and refinement: on all of
  navtest the pick changes on 13.4 % of scenes and the refinement moves every plan (median 3.3 mm).
- **The published 91.6 does not reproduce** (H21.r1): the authors' own run_navtest.sh on this machine
  scores EPDMS 88.05, and paddock 87.92, against 87.78 for released Drive-JEPA through paddock. Paddock
  and upstream agree to 0.13 (under the 0.5 tolerance). Under one EPDMS definition the two devkits score
  the same plans identically; ActWorld's devkit reports the human-filtered figure in its score column and
  paddock's does not, which is the whole of the 3.3-point gap between their score columns. Paddock's plans
  are not the authors' plans (mean per-scene gap 0.43 m): its input path is not upstream's dataloader.

Stopped here (Siddesh's rule: far from 0.916, report before trying the legacy variant). Not run: the
momentum-on parity (streamed navtest, one neuroNCAP episode); nothing pushed.

## Queue plan for step 1 (not submitted)

Siddesh's plan of 26 Nov. Each arm is one queue job at `--tier all`, all at the same paddock commit
(the pushed `actworld-adapter` head, `--ref`); every run's sha256-pinned weights are the release's.

| Arm | Job | What it runs |
|---|---|---|
| D+m | drivejepa's existing queue baseline | released Drive-JEPA, momentum on |
| D | `submit --model drivejepa --env DRIVEJEPA_MOMENTUM=off` | released Drive-JEPA, momentum off |
| A+m | `submit --model actworld --baseline` | ActWorld, released settings, momentum on |
| A | `submit --model actworld --env DRIVEJEPA_MOMENTUM=off` | ActWorld, momentum off |

The queue scores D->D+m and A->A+m itself (each against its own model's baselines; the sign is then
flipped to read them as momentum's effect). The cross-model pairs, D+m->A+m and D->A, are a `tools.gate
check` manifest, [gate.toml](gate.toml), one pair per subset. The interaction (A+m - D+m) - (A - D) is
[scripts/interaction.py](scripts/interaction.py): paired per sample across all four runs and clustered on
each benchmark's independent unit exactly as the gate clusters a pair (scene, scenario pair, route,
NAVSIM log), using the gate's own loaders, units and t table.

Before submitting:

- **D+m's age.** The queue's drivejepa baselines ran at paddock commits of 23-27 Oct; the A arms will
  run at the adapter's commit. If drivejepa's settings changed on main in between, the cross-model pairs
  mix that change in (the gate reports it as a config or code note). A fresh `drivejepa --baseline` at
  the same commit removes the doubt; it is Siddesh's call.
- **The queue's site.** The worker's `paddock.toml` needs `[models.actworld] venv` (Drive-JEPA's
  environment), and `{weights}/actworld/` at the queue's weights root must hold the four files of
  POINTERS.md. That root is on the NAS, read-only since 16 Nov: Naren or an admin places them.
- **The momentum-on parity** (reranker off against drivejepa, momentum on, one neuroNCAP episode and the
  streamed navtest mode on three logs) must pass first.

## What paddock cannot record yet

NAVSIM's per-sample records do not carry the pick (`base_pick`, `reranked_pick`, `final_pick`,
`gain_accepted`): paddock's navtest proxy writes only the trajectory to its plan dump, and adding the
extras would change paddock's core (`adapters/benchmarks/navsim/agent.py`). Left as it is by Siddesh's
decision of 26 Nov. On navtest the picks come from the node's own log (`ACTWORLD_PICK_LOG`), joined to
tokens by trajectory, as check 4 and H21.r1 do. KITScenes, nuScenes and the closed-loop benchmarks keep
them per sample.

## Decision

None yet. Step 1, the four arms through the gate, waits on Siddesh.

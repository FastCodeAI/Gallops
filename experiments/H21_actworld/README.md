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

Stopped there on 26 Nov (Siddesh's rule: far from 0.916, report before trying the legacy variant).

30 Nov, H21.r2 and after:

- **The legacy critic cannot run with the release's selectors** (H21.r2). The checkpoint loads under
  `legacy`, but the gain selector reads the F2 critic's residual logits, and upstream's own forward
  fails on the first sample (`KeyError: gain selector missing predictions: ['actworld_residual_logits']`).
  No full run was started, and f2 stays the variant to gate (Siddesh's rule).
- **"Legacy" in the authors' docs is the aggregation, not the critic.** Their predictions score 88.18
  under the old human-filter aggregation and 91.59 after the #151 correction. r1's upstream run
  already applies the correction, so 88.05 is the corrected figure. Our plans sit about 3.5 points under
  theirs under both definitions, so aggregation does not explain the gap.
- **Extended comfort is the weak sub-score.** EC is 0 on half the scenes where it is defined (mean
  .487, released Drive-JEPA .478). The authors publish no sub-scores to compare with. An issue for the
  authors is drafted, not posted: [ISSUE_DRAFT.md](ISSUE_DRAFT.md).
- **Momentum-on parity passes.** With the reranker off and momentum on, actworld drives drivejepa's
  exact plans where momentum is actually fed: streamed navtest on three logs, 370 of 370 plans
  (momentum fed on 315), and one neuroNCAP episode, 41 of 41 plans and ego poses (ncap_score 2.101 both).
  The paddock branch is pushed (no PR). Gallops is not.

## Queue plan for step 1 (not submitted)

Siddesh's plan of 26 Nov, amended 30 Nov. Each arm is one queue job at `--tier all`, all five jobs at
the same paddock commit (the pushed `actworld-adapter` head, `--ref`); every run's sha256-pinned weights
are the release's. Nothing is submitted yet.

| Arm | Job | What it runs |
|---|---|---|
| D+m | `submit --model drivejepa --baseline`, fresh, at the same commit (30 Nov) | released Drive-JEPA, momentum on |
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

- **D+m is a fresh baseline.** The queue's drivejepa baselines ran at paddock commits of 23-27 Oct.
  Siddesh decided on 30 Nov to run a fresh `drivejepa --baseline` at the A arms' commit, so the
  cross-model pairs cannot mix in a change made on main in between. That job replaces
  `baselines/drivejepa.toml` when it ends (the old one moves to `baselines/replaced/`), so it also
  becomes the baseline for D->D+m. gate.toml's D+m run ids are placeholders until then.
  **Why it is needed** (paddock diffed 30 Nov, the baselines' commits against the actworld branch;
  Drive-JEPA's pin and patches unchanged, the gate subsets' sample lists unchanged):
  - **KITScenes: the baseline would not reproduce.** Paddock 45008a0f (6 Nov) feeds Drive-JEPA the
    slope of speed over 0.5 s as its acceleration when a source never fills that channel, where it
    used to feed 0. KITScenes sends 0 (checked in the code), so every keyframe's ego state changes.
  - **AlpaSim: probably would not reproduce.** The same rule applies during the 3 s warm-up, when
    the simulator reports zero motion. Through momentum it then reaches the first replan after
    handover. Not checked in a log.
  - **neuroNCAP (quick and full): uncertain.** Same rule; it matters only if neuro-ncap's
    acceleration channel is ever exactly 0. Also 45008a0f sets `PYTHONNOUSERSITE=1` for the node.
  - **NAVSIM, nuScenes, Bench2Drive: expected to reproduce.** These sources fill the acceleration
    channel. The momentum default (681dc268, 26 Oct, after the 23 Oct NAVSIM/nuScenes/KITScenes
    baselines, which ran with momentum off) changes no plan in their standard modes: each sample
    resets the node, so momentum is never fed (verified in the code; the streamed modes are opt-in and
    the gate does not set them). The other ~80 commits change no plan and no score, e.g. Bench2Drive's
    agent rewrite gives Drive-JEPA the same cameras and the same six points.
- **The queue's site cannot run these jobs yet** (checked 30 Nov; nothing shared was changed).
  The NAS mount is now a read-only overlay of a backup, 98 % full. In the worker's config
  (`/srv/paddock/paddock.toml`) these paths are on it:
  - `[roots] runs` = the NAS `paddock/runs`. Every run writes its run folder there (samples, plans,
    chunks), so **every job fails**, baselines included. It needs a writable root, for example under
    the data8t disk ({data.data8t}). The gate still reads the old baselines' per-sample records from there, which works
    while the mount stays readable.
  - `[queue] store` = the NAS `paddock/checkpoints`. `submit` writes there only when an `--env` value
    names a file. The five jobs above pass none, so they do not touch it. A candidate checkpoint
    submitted by path would fail.
  - `[roots] weights` = the NAS `naren/weights`: read-only. `{weights}/actworld/` does not exist
    there and cannot be created.
  - Read-only inputs on the NAS, still readable: nuScenes, KITScenes' third tier, the neuroNCAP NeuRAD
    checkpoints and outputs.
  - Local, unaffected: the queue root `/srv/paddock/queue` (jobs, checkouts and their `results/`,
    baselines, lock, repo.git), `stage` on the local SSD, the worker's venv.
- **The actworld entry for the queue's config** is drafted, not applied:
  `{data.data8t}/actworld/queue_site_actworld.toml`. It sets `[models.actworld] venv` to the drivejepa
  queue env (sklearn 1.2.2, joblib 1.5.3) and points `ACTWORLD_CHECKPOINT` and the three selectors at
  their real path under `{data.data8t}/actworld/weights/`. The `paddock` account reads all four there
  (tested as `paddock`, 30 Nov). With the weights root on the NAS, that path override marks every
  actworld run `valid: false`: paddock accepts a site path only when the file model.yaml declares
  exists with the same bytes, and `{weights}/actworld/` is absent there. Fix by putting the files at
  `{weights}/actworld` on the queue site, or by moving its weights root.

## What paddock cannot record yet

NAVSIM's per-sample records do not carry the pick (`base_pick`, `reranked_pick`, `final_pick`,
`gain_accepted`): paddock's navtest proxy writes only the trajectory to its plan dump, and adding the
extras would change paddock's core (`adapters/benchmarks/navsim/agent.py`). Left as it is by Siddesh's
decision of 26 Nov. On navtest the picks come from the node's own log (`ACTWORLD_PICK_LOG`), joined to
tokens by trajectory, as check 4 and H21.r1 do. KITScenes, nuScenes and the closed-loop benchmarks keep
them per sample.

## Predictions

None for H21 (Siddesh, 30 Nov). PREDICTIONS.md keeps the 2x2 design with its values left TODO and is not
filled in; step 1's results are reported as measured, without a prior claim to test.

## Decision

None yet. Step 1, the four arms through the gate, waits on Siddesh.

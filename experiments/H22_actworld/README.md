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

1 Dec, test 1 and H21.r3:

- **The authors' v2 predictions are not published**, so test 1 could not compare them with ours term by
  term. On our side, only extended comfort (EC) can close the gap on its own: it would need 0.842 where
  r1 has 0.487 (check "Test 1").
- **Sequential evaluation closes most of the gap** (H21.r3). The same model in paddock's streamed mode,
  momentum fed on 10,040 of 12,146 frames, scores **90.72** against r1's 87.92 and the published 91.59.
  EC rises from .489 to .792 (+3.02 points), EP falls .890 to .883 (-0.35). 0.87 points remain
  unexplained. ActWorld's `run_navtest.sh` scores without momentum, so it cannot produce the published
  figure on these plans; the issue draft now says so.

## Queue plan for step 1 (all four submitted 1 Dec)

Siddesh's plan of 26 Nov, amended 30 Nov. Each arm is one queue job at `--tier all`, all five jobs at
the same paddock commit (the pushed `actworld-adapter` head, `--ref`); every run's sha256-pinned weights
are the release's. All four are queued (below).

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
- **The queue's site is moved and can run jobs** (1 Dec): its runs, weights and checkpoint-store roots
  moved off the read-only NAS to the data8t disk, the seven drivejepa baseline run folders were copied
  with them, and the `[models.actworld]` entry is applied, with the four ActWorld files at
  `{weights}/actworld/` (same bytes, so actworld runs are stored `valid: true`). The move note:
  `{data.data8t}/../paddock/QUEUE_MOVE.md`.
- **All four arms queued 1 Dec at 9ace6b50, `--tier all`, in this order:** D+m (`drivejepa --baseline`,
  20261130T202918-siddesh-b4f0), D (`--env DRIVEJEPA_MOMENTUM=off`, 20261130T202921-siddesh-c6b6), A+m
  (`actworld --baseline`, 20261130T232252-siddesh-9f42), A (`--env DRIVEJEPA_MOMENTUM=off`,
  20261130T232254-siddesh-4ea5). Each candidate runs after its own baseline. The ActWorld-JEPA clone in
  the queue's repos folder is at the pin with the patch, identical to step 0's; `paddock verify --model
  actworld` as `paddock`: 9 of 9.
- **Bench2Drive is missing from every arm:** at 9ace6b50 paddock refuses to run it, because the queue's
  Bench2Drive clone lacks `patches/Bench2Drive/0003-actorflow-remove-far-flow-cars-before-dormancy.patch`
  (D+m's `bench2drive_quick` exited 1, no run). It affects all four arms the same way, so the four jobs
  run on without it (Siddesh, 1 Dec). Until the step below is done, step 1's results have no
  Bench2Drive: no D->D+m or A->A+m pair there, no cross-model pair, and no Bench2Drive term in the
  interaction.
- **Planned: Bench2Drive for all four arms, once Naren applies patch 0003** to the queue's Bench2Drive
  clone. The same commit (9ace6b50) for every arm. A `retry` resumes a job and keeps each benchmark it
  already finished, so only `bench2drive_quick` and `bench2drive` run again. Start after all four jobs
  have finished, in this order, baselines first:
  1. `retry` D+m (20261130T202918-siddesh-b4f0) and A+m (20261130T232252-siddesh-9f42). When each
     ends, its finished Bench2Drive runs are added to the queue's `baselines/<model>.toml`.
  2. By hand, copy the new `[baseline.bench2drive_quick]` and `[baseline.bench2drive]` entries from
     `baselines/drivejepa.toml` into D's own `jobs/20261130T202921-siddesh-c6b6/baseline.toml`, and from
     `baselines/actworld.toml` into A's `jobs/20261130T232254-siddesh-4ea5/baseline.toml`. A candidate
     copies the baselines once, when it first starts, and `retry` keeps that copy. Without this step,
     D's and A's Bench2Drive runs have nothing to pair with.
  3. `retry` D and A.
  4. Add the eight Bench2Drive run ids to gate.toml's cross-model pairs, and rerun
     `scripts/interaction.py`.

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

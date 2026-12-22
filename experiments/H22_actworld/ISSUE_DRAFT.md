# Draft issue for adept-thu/ActWorld-JEPA (not posted)

Drafted 30 Nov 2026 for Siddesh, rewritten 1 Dec after H22.r3 (Siddesh's item 4: if the streamed run
explains the gap, the issue becomes "your run script doesn't use sequential evaluation"). Not posted:
opening it is Siddesh's call. Every number was measured in H22 (step 0, H22.r1-r3) and is copied from
experiment.toml and README.md.

---

**Title:** NAVSIM v2 navtest: run_navtest.sh scores without sequential evaluation (EPDMS 88.05; 90.72
with it; README 91.6), and the released checkpoint lacks variant/stage fields

Thanks for releasing the code, weights and selectors. We tried to reproduce the NAVSIM v2 NAVTEST result
with the released files. Main point first, then two smaller ones.

**1. `run_navtest.sh` calls `run_pdm_score.py`, not `run_pdm_score_sequential.py`.**

`navsim_v2/run_navtest.sh` (line 11) runs `navsim/planning/script/run_pdm_score.py`, which plans each
scene on its own and never passes the previous plan (`past_ego_simulated_states`). The repository also
has `run_pdm_score_sequential.py`, which does. Two-frame extended comfort (EC) compares a plan with the
plan from 0.5 s earlier, so it depends on which script is used.

Without it (run_navtest.sh as shipped, details in 3): **0.8805**, EC 0.4875 on its 10,040 defined scenes.

With it (same model, same released files, scored sequentially in our own harness: each log's frames in
time order, the previous plan fed on 10,040 of 12,146 frames): **0.9072** EPDMS with the #151 correction.
The same harness scoring each scene on its own, as run_pdm_score.py does, gives 0.8792 (EC 0.489), close
to run_navtest.sh's 0.8805. Between those two harness runs, EC rises to 0.792. On the same scenes, EC goes from 0 to 1 on 3,155 and from 1 to 0 on 117. EP falls from
0.890 to 0.883. Taking one term at a time from the non-sequential run's values to the sequential run's,
EC accounts for +3.02 points and EP for -0.35; the other terms move by less than 0.2.
Per-metric averages: NC .987, DAC .983, DDC .991, TLC .998, EP .883, TTC .981, LK .976, HC .980, EC .792.

That leaves 0.87 points to 91.59. We score all 12,146 scenarios as valid, not 11,989, and our sequential
run used our harness's scorer (Drive-JEPA's devkit with the #151 recombination applied afterwards), not
`run_pdm_score_sequential.py` itself. On identical plans the two devkits agree on every per-metric column.

Questions: was 91.59 scored with `run_pdm_score_sequential.py` (or another script that feeds the previous
plan)? If so, could `run_navtest.sh` use it? Which 157 scenarios are excluded, and could you share the
per-metric averages behind 91.59, EC in particular? The per-scene CSVs are excluded from the release
(RELEASE_VERIFICATION.md), and we could not find the saved predictions in the release.

**2. `actworld_navsim_v2.ckpt` does not load under `run_navtest.sh`.**

The file (1,257,389,971 bytes, sha256 `10f8652dde2e7b1d8b3899a63d7a4dfb0d96c5dc5afa9cd2a5face3dc065d319`,
which `tools/verify_main_artifacts.py --benchmark navtest-v2` accepts) holds only `state_dict`. It has no
`actworld_critic_variant` or `actworld_training_stage` field. `run_navtest.sh` passes
`agent.config.actworld_critic_variant=f2_base_residual agent.config.actworld_training_stage=actor`, and
`_validate_checkpoint_variant` (actworld_agent.py) reads a missing variant as `legacy`:

```
ValueError: ActWorld checkpoint '.../actworld_navsim_v2.ckpt' critic variant mismatch:
checkpoint='legacy', configured='f2_base_residual'
```

Supplying the two fields in memory with run_navtest.sh's own values (`f2_base_residual`, `actor`), with no
tensor and no file changed, lets it load and run. Could you confirm these are the right values for the
released file, or publish a checkpoint that carries them?

**3. The non-sequential run in 1, in detail.** With the two fields supplied, run_navtest.sh gives 0.8805:

```
export ACTWORLD_WEIGHTS=<the four released files, all verified by verify_main_artifacts.py>
export OPENSCENE_DATA_ROOT=... NAVSIM_EXP_ROOT=... NUPLAN_MAPS_ROOT=... NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export METRIC_CACHE_PATH=<NAVSIM v2 navtest metric cache, 12,146 scenarios>
cd navsim_v2
bash run_navtest.sh worker=single_machine_thread_pool worker.max_workers=2 worker.use_process_pool=true
```

```
Number of successful scenarios: 12146.
Number of failed scenarios: 0.
Final average score of valid results: 0.880507841470162.
```

Per-metric averages over all 12,146 scenarios: NC .9864, DAC .9862, DDC .9911, TLC .9984, EP .8917,
TTC .9813, LK .9767, HC .9782, EC (two-frame) .4875. EC is undefined on 2,106 scenarios, and on the
other 10,040 it is 0 on 5,146 and 1 on 4,894.

Your EVALUATION_PROTOCOLS.md gives 88.1771 under the old human-filter aggregation and 91.59 after the
#151 correction, over 11,989 valid scenes. The scorer in this repository already applies the correction
(evaluate/pdm_score.py), and our CSV's per-scene scores reproduce from its columns to 2e-16. So we read
0.8805 as the corrected figure. On a single scorer, our plans score about 3.5 points below yours under
both aggregations (84.74 old, 88.05 corrected). We also score all 12,146 scenarios as valid, not 11,989.
Point 1 above is what we think explains most of the difference.

**4. `legacy` critic.** With `actworld_critic_variant=legacy` (stage `actor`) and the released selectors,
the checkpoint loads, but `ActWorldJEPAAgent.forward` fails on the first sample (we called it from our
own harness; we did not run run_navtest.sh with this override):

```
KeyError: "gain selector missing predictions: ['actworld_residual_logits']"
```

So we took "legacy" in the docs to mean the aggregation, not the critic. Is that right?

**What we changed, in case it matters:**

- **Deformable attention.** The GPU is an RTX PRO 6000 Blackwell (sm_120). mmcv-full's compiled
  multi-scale deformable attention has no kernel for it, so the run used mmcv's
  `multi_scale_deformable_attn_pytorch` (a fallback gated on compute capability, in the vendored Drive-JEPA
  agent files). Released Drive-JEPA through the same fallback scores navtest EPDMS 87.78 in our
  harness.
- **Worker.** The worker was passed through run_navtest.sh's `"$@"` (above), instead of the default Ray
  worker.
- **Environment.** torch 2.7.1+cu128, scikit-learn 1.2.2, numpy 1.24.0, Python 3.9, with
  `scripts/release_environment.sh` as sourced by run_navtest.sh. Checkout `19616302`.

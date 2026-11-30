# Draft issue for adept-thu/ActWorld-JEPA (not posted)

Drafted 30 Nov 2026 for Siddesh. Not posted: opening it is Siddesh's call. Everything below was measured
in H21 (step 0 and H21.r1/r2); numbers are copied from experiment.toml and README.md.

---

**Title:** NAVSIM v2 navtest: released checkpoint lacks variant/stage fields, and run_navtest.sh scores
EPDMS 88.05 (README: 91.6)

Thanks for releasing the code, weights and selectors. We tried to reproduce the NAVSIM v2 NAVTEST result
with the released files and hit two things.

**1. `actworld_navsim_v2.ckpt` does not load under `run_navtest.sh`.**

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

**2. With that, run_navtest.sh gives 0.8805, not 0.916.**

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
Which scenarios are excluded, and could you share the per-metric averages behind 91.59 (EC in
particular)?

**3. `legacy` critic.** With `actworld_critic_variant=legacy` (stage `actor`) and the released selectors,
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

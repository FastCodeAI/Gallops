<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H21 · ActWorld-JEPA's plan-conditioned reranker on released Drive-JEPA

**Siddesh** · NAVSIM, KITScenes, nuScenes, neuroNCAP, Bench2Drive, AlpaSim · ⏳ running · 26 Nov 2026 · hypothesis

[← all experiments](../../README.md#hypothesis-experiments) · [the account](README.md) · [experiment.toml](experiment.toml)

## Question

Does ActWorld's plan-conditioned future prediction and bounded score correction (R3) improve released Drive-JEPA's pick, with and without momentum, open and closed loop? ActWorld-JEPA (arXiv 2611.16579) keeps Drive-JEPA's encoder, 32 proposals and scorer frozen and adds a small world model that predicts each proposal's future and corrects its score by a bounded amount, followed by three frozen selectors. Its authors report NAVSIM v2 navtest EPDMS 0.916. If the correction is real it is a change of pick only, with no retraining of the base, so it is cheap to ship.

## Hypothesis

On the released Drive-JEPA base, ActWorld's reranker with its three selectors (arm A) picks better than the base's own score (arm D), and keeps that gain when momentum-aware selection is on (A+m against D+m, the queue's existing baselines). The sizes, and what would refute it, are in PREDICTIONS.md; step 0 only proves the adapter is wired correctly.

## Predictions

[PREDICTIONS.md](PREDICTIONS.md), written before the run.

## Evidence outside this repo

- The weights are not trained here: actworld_navsim_v2.ckpt and the three navtest selectors (factor005.pkl, strict_variant_selector.pkl, multicomponent_gate_selector.pkl) are the authors' release on Hugging Face (shengkaizhang/ActWorld-JEPA); POINTERS.md lists them with bytes and sha256. Nothing in step 0 trains.
- The selectors were calibrated on navtest by the authors (their files say they were fitted on navtrain, but the settings were chosen against navtest), so every NAVSIM number in this record carries paddock's A mark, recorded here as the flags adapted and selected-on-report.
- The paddock adapter is on paddock branch actworld-adapter (model actworld); upstream code is ActWorld-JEPA (adept-thu/ActWorld-JEPA) at 19616302, its navsim_v2/ tree.
- The checks' reports and the runs' outputs sit off-repo at the training site; POINTERS.md lists them with bytes and sha256.

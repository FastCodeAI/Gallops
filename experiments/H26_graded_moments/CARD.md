<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H26 · How many training moments per dataset carry what a rule-check grade needs: a map and the other road users

**Siddesh, Navvrat** · offline · 📝 planned · 16 Dec 2026 · enabler

[← all experiments](../README.md#enablers) · [the account](README.md) · [experiment.toml](experiment.toml)

**Builds on:** [GC05](../GC05_physicalai_retrain/CARD.md), [H04](../H04_subscore_scorer_navsim/CARD.md)

## Question

How many moments per dataset can be graded on the rule checks a scorer would learn (collision, drivable area, lane, time to collision, progress, comfort)? A grade needs a map and the other road users' boxes; the plan names only NAVSIM, Bench2Drive and the Physical AI AV simulator subset (about 1,600 clips) as having both. The count decides H28's data: if few moments outside NAVSIM can be graded, the scorer trains on NAVSIM and Bench2Drive alone.

## Hypothesis

Not a claim: an enabler. It gives a table per dataset and split of moments with a usable map, moments with other road users' boxes, and moments with both, read from the files the trainers would read (recorded as scene lists), with each dataset's overlap with H24's report split shown as zero.

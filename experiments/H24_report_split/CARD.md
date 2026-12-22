<!-- Rendered from experiment.toml by `gallops experiments render --write`.
     Edit that file, not this one: make check fails when the two differ. -->

# H24 · A report split per benchmark, drawn before the consolidation ladder and opened once, on its final model

**Naren** · KITScenes, nuScenes, NAVSIM, AlpaSim, Bench2Drive, neuroNCAP · 📝 planned · 16 Dec 2026 · enabler

[← all experiments](../README.md#enablers) · [the account](README.md) · [experiment.toml](experiment.toml)

**Builds on:** [H02](../H02_smallest_valid_gate/CARD.md)

## Question

Which scenes, per benchmark, stay unread until the consolidated model is final? Every rung of the ladder (H25, H27, H28) chooses on the gate's subsets, so after a few rungs the final number on those subsets is a maximum over choices and reads high; that cannot be corrected afterwards. The 30 AlpaSim trial scenes have already chosen GC05 (Physical AI AV retrain) over two later, unregistered retrains and H05 (camera memory), and H17 has spent the 20 scenes it called never used, so the report split has to be drawn fresh, recorded as a scene list, and opened once.

## Hypothesis

Not a claim: an enabler. It gives, per benchmark, a committed scene list disjoint from every gate subset, from GC05's and H17's AlpaSim scenes and from every training set the ladder reads, drawn at random within paddock's strata (turns, speeds, places), with its size chosen so that the gain the ladder predicts clears that list's MDE. Done when each list is committed and no rung's record reads it.

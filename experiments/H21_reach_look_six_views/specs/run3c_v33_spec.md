# CLAUDE.md: Run 3C (v3.3, 26 Nov) — start training today — one planner that proposes and judges, reach look, 6 views × 4 frames (NAVSIM + LEAD)

**v3.3 (26 Nov afternoon), Navvrat's decisions:**
- **The score is no longer trained.** The network predicts facts only; the pick combines them with a fixed formula whose shape is the benchmarks' own: **gates multiply, quality averages** (Part 1, Score and pick). Its numbers are fitted **after** training on held-out true scores (Part 5b), then locked. Why: in the second smoke run loss B's learned prices moved toward progress (w_p 1.22, hazard prices 0.70–0.89), the direction that buys metres with crash risk.
- **Removed:** loss B and the score parameters; the metres-gained fact head; the expert's-metres scene head. Progress is computed from the paths themselves (no prediction of how far an expert would go). Comfort is computed, as before.
- **Off road and wrong way** become hazards ("has it happened by t"), like hit, red light, stop sign and left the route. Their calibration offsets are recomputed in that form.
- **Run settings:** S_4s = 32, 7 pillar heights, length ≈ 7 passes (Run 3B's ≈ 7; ≈ 23,500 steps, ≈ 2.8 days at 10.3 s/step on a quiet GPU).
- **Teachers re-ranked by our own pick score on the true facts** instead of T4, so imitation and the pick use one yardstick on both datasets.
- **Start today:** after the v3.3 checks and a short smoke run, start Part 4 directly if the conditions in Part 3 hold. Otherwise stop and report.

**v3.2 (after the smoke run, https://claude.ai/artifact/S9ESYtheyW2yvxq57A83p9, and its loss-B diagnosis):**
- **Progress capped.** Loss B rose 4.5 → 24.9 (64 points) and 4.5 → 13.6 by step 122 (32 points). Cause, measured: prog_t = metres ÷ expert's metres reached 140–2,000 where the expert barely moves (93% of scenes with expert < 1 m in 4 s had loss B > 10; 76% of high-loss scenes LEAD); the whole score range was the progress part. Now prog_t = min(1, metres_t ÷ expert_t) where the expert moves ≥ the floor in step t, and 1 for every path where it doesn't (progress then ranks nobody and the facts decide), as NAVSIM's progress score and our LEAD target do. Reference `progress_ratio`, tests R13.
- **Score weights get their own learning rate.** After 200 steps every softplus weight was still 0.998–1.001: at the heads' 1e-4 they can't move. Score weights and Q shapes: lr KNOB, start 1e-2, same warm-up and cosine.

**v3.1 (after the Parts 1–3 report, https://claude.ai/artifact/VYpAaJnRWrMnkqUYewn9vr), Navvrat's decisions:**
- **Pillar heights 0.5, 1.5, 3, 5.5, 8, 11, 14 m** (was up to 5.5 m; 7 of 400 light heads sat 6.5–13.7 m above the ego on uphill junctions).
- **V14 lights are counted over heads that at least one camera sees at time t.** Heads no camera sees (4 of 400, overhead) are reported separately: no pillar can reach them. This is Navvrat's change to the test's definition, not a change to make it pass.
- **Loss C replaced** by the teacher swap (Part 2). The old form had no gradient: R came from the detached live labeller. Its safeguards are in the reference (R12) and the wiring tests V20–V22.
- **Expert in imitation only where it is clean.** The expert's min-L1 term is kept only in scenes where the expert passes every gate (same "clean" as the teachers: all gates pass under the scene's stored labels). Where it fails, that term is dropped and the teachers' weight goes from 0.5 to 1. The expert stays a loss-B candidate and the progress scale either way.
- Everything else in the report is accepted as built: `--micro` gradient accumulation, the eval attention fast path disabled, the four test-loader fixes.

**v3 (after Part 0b, https://claude.ai/artifact/HTsFbubM4LJp5pHQ8rUD8b):** Navvrat's picks are in: reach disc r0 = 3 m, v_max = 18 m/s, 64 points at 4 s; teacher spacing d_min = 1.0 m. **Rule pairs added** to the matched-pair sampler, because Part 0b item 1 showed loss A gets almost no light or stop-sign signal (2–4% of anchor pairs, ~80% of scene pairs none).

**v2 replaced v1 (25 Nov morning).** What changed, from Part 0's report (https://claude.ai/artifact/8jevA1ysufLEJJnsFQ7yt5) and Navvrat's decisions:
- **No blind scorer.** Part 0 item 9: f_b is weaker than the blind probe on hit (0.832 vs 0.874 NAVSIM, 0.757 vs 0.801 LEAD). Shape is removed by **loss A** (double difference on matched scene pairs) and **no pose input** to the car and off-road fact heads. `f_b.pt` stays on disk, unused.
- **Teachers rebuilt** on both datasets: ranked by our formula on true facts, best 4 that are apart (Part 0 item 5: LEAD near-copies, NAVSIM random draws from an unordered list).
- Reach-disc size chosen from a coverage-vs-gap chart (Part 0b); sample points grow with the radius; pillars reach traffic-light height.
- Calibration offset: one per fact, pooled over steps.
- Matched pairs: speed within 0.5 m/s, other log or route only.
- Loss B: pool + expert only, stored targets; LEAD target built offline from its records.
- Missing-frame training; true rays from `enc6v`; Run 3B's absolute pose decode kept; pool tokens' facts in the last round only.
- Road facts get the same shape gates as the car facts; light-swap test added.

**Pages:** architecture https://claude.ai/artifact/16zBW2hEZKWgfWMdLpqCcT · code checks https://claude.ai/artifact/CmyjV4r9pwuwKe9GGfJBNP · hypothesis https://claude.ai/artifact/BExfixL1AaFcvu7k4P4YDt. Reference maths: `claude/run3c-reference.py` in the project (59 tests).

**Hypothesis being tested:** Run 3B fails closed-loop because, in ordinary states where a clean path still exists, its facts and proposals work from path shape and ego motion, not from the scene: the other cars (which follow their logged futures) and the road rules (lanes, kerbs, stop lines, lights, signs). The model has to work out what to do around them.

No pass marks. Every number next to Run 3B's. Navvrat decides.

**Order (v3.3):** v3.3 changes → checks → short smoke run → **Part 4 starts directly if Part 3's v3.3 conditions hold** → Part 5. (Earlier: Part 0b — done → Navvrat's picks — done → Parts 1–3 (build, verification, smoke run) → report → **stop for the go** → Part 4 (run) → Part 5 (evaluation).

---

## Decided

| Item | Decision |
|---|---|
| Views | 6. NAVSIM F0, L0, R0, L1, R1, B0 through `project()` with distortion. LEAD all 6. Bench2Drive: LEAD's 6 cameras mounted exactly. HUGSIM: nuScenes and PandaSet 6; KITTI-360 and Waymo 3, rest masked (never black) |
| LEAD image shape | **Squash the full 384 × 384 tile to 512 × 256** (keeps the whole field of view: near agents and overhead traffic lights). Confirmed by Navvrat |
| Frames | 4: t−1.5, t−1, t−0.5, t → 2 tubelets, Phase 1's layout (`phase1/model/encoder.py:35-47`). LEAD f−6, f−4, f−2, f |
| Encoder | WA-JEPA ViT-L, base frozen, fresh LoRA rank 32, alpha 32, Q and V of all 24 blocks, B zero-initialised, LoRA lr = 0.1 × heads' lr |
| Position code | **True rays** through the distortion, from `enc6v_check/enc6v.py:82-91, 282-299`, + time-step embedding. (Run 3B's planner had only a learned per-camera embedding, `model2.py:166, 178`) |
| Agent decoder | Auxiliary loss only (detection + velocity). Never read by the planner. Not run at test. No agent look, no teacher forcing |
| Facts | Run 3B's set and labels. Comfort computed with NAVSIM's rules, not predicted; **fixed at 1 on LEAD** (Part 0 item 8: LEAD's expert fails 90%) |
| Shape gates | Gate 1: no pose input to hit, closeness, cut-in braking, off road. Gate 2: loss A on every scene fact. Gate 3: look-alike hard negatives |
| Pose decode | Run 3B's: every round an MLP decodes the 256 tokens into absolute poses (`M2:180-181`) |
| Teachers | **v3.3: ranked by our own pick score on the true facts** (Navvrat): among clean pool paths (all 6 gates pass, true labels), score each with `pick_scores` using the true facts and the default numbers (gates = 1; progress by ruler A over the scene's clean pool paths, metres from the poses; TTC ok and lane ok from the true labels with NAVSIM's thresholds; comfort computed, 1 on LEAD; w = 5, 5, 2, 2). Same formula on NAVSIM and LEAD. Best first, then the next best ≥ **d_min = 1.0 m** from every chosen one, up to 4; ties by distance to the expert. Matched one to one (Hungarian). Scenes with fewer than 4 keep what they have. New files next to the T4 ones, never over them |
| Reach disc | **r0 = 3 m, v_max = 18 m/s, S_4s = 32** (v3.3; smoke run: 10.3 s/step against 13.3 s at 64) |
| Matched pairs | Same dataset, same command, speed within 0.5 m/s, yaw rate within 0.05 rad/s, **different log (NAVSIM) or route (LEAD)** |
| **Rule pairs** | A share of each batch's matched pairs (KNOB, start 4 of 16 per dataset: 2 light, 2 stop sign) are **rule pairs**: ordinary matched pairs that also have **at least one shared anchor with Δy ≠ 0 on red light** (colour known in both scenes) or **on stop sign**. Same matching rules, nothing relaxed. Light-rule facts on rule-pair samples get an importance weight so the learned rate stays true (see Part 1, Data) |
| Score fit (v3.3, after training) | Held-out true scores: NAVSIM stored EPDMS for the pool and the NAVSIM scorer for planner paths; LEAD target (Part 0b item 4) for any path. Part 5b |
| ~~Loss-B candidates~~ (retired v3.3) | Pool + expert only. NAVSIM target: stored EPDMS (`run3a-facts/navtrain`, `facts.today` last column). LEAD target: built offline (Part 0b item 4) |
| Calibration offset | Per fact, pooled over steps (Part 0b item 5) |
| Missing frames | Trained: in a share of samples (KNOB, start 5%) mask the 1–3 oldest frames |

---

## Part 0b: data jobs, no training (CPU), then stop

Read-only on Run 3B's data, labels, packs and code. New code in `run3c/part0b`.

1. **Shared anchors for loss A.** For each training sample and up to 20 matched partners (seed 20261125): the number of pool anchors (global index into the 8,192 + 1,024) labelled in both scenes; and per fact, the share of shared-anchor *pairs* whose double difference Δy ≠ 0 at any step. p10 / p50 / p90 per dataset and command. This decides whether loss A has enough signal.
2. **Reach-disc chart.** From Part 0 item 7's saved hit records. For a grid of r0 ∈ {0, 2, 3, 5} m, v_max ∈ {10, 12, 15, 18, 20, 22} m/s, and points S ∈ {16, 32, 64} at 4 s (S scales with the radius: S(t) = max(8, round(S_4s · r(t) / r(4 s)))): per step, the share of hit agents whose box centre at time 0 lies inside r(t); and the mean nearest-neighbour gap between the starting sample points at 4 s. One chart, coverage against gap, per dataset, all hits and movers. **No pick: Navvrat picks.**
3. **Teacher rebuild.** On both datasets, for every training scene:
   - Score every clean pool path (all gates pass) with **T4 on its true facts** (packs: `a − 0.108 b`).
   - Take the best; then repeatedly the next best whose distance to every chosen teacher (mean xy L2 over 8 waypoints) is ≥ d_min; stop at 4.
   - Report for d_min ∈ {0, 0.5, 1.0, 1.5, 2.0} m: teacher count (4 / 1–3 / 0), closest teacher pair, nearest teacher → expert, and the mean T4 score of the 4 against the best — p10 / p50 / p90, per dataset. **Navvrat picks d_min.** Write teacher files for each d_min next to the packs, never over them.
4. **LEAD loss-B target, offline.** For every LEAD pool row and expert: progress share (metres gained ÷ expert's metres over 4 s, capped at 1) × Π of the leaderboard multipliers from Part 0 item 6 for each event on the path: pedestrian contact 0.5, vehicle or bicycle contact 0.6, static contact 0.65, red light 0.7, stop sign 0.8, and × (1 − share of waypoints outside route lanes, `offroad_b2d`). Contacts counted the leaderboard's way (every contact in the records, same object once). Scenario timeout and emergency-vehicle yield are not path facts: left out. Report the distribution next to NAVSIM's stored EPDMS (Part 0: pool p50 0.387, 47.8% exactly 0).
5. **Calibration offsets, per fact pooled over steps.** From Part 0 item 3's counts: π_draw and π_test summed over steps 1–8 per fact and dataset (red light where the colour is known), offset = logit(π_draw) − logit(π_test). Comfort excluded (computed).
6. **NAVSIM L1, R1 images.** Copy the navtrain L1 and R1 JPEGs from the NAS to local disk (≈16 GB, `/` has 55 GB free). Report the count and any missing files. Don't touch the existing 4-camera copy.

**Report:** one page with items 1–6 and the teacher and disc charts. Give Navvrat the link and stop.

---

## Part 1: architecture (after Navvrat's picks)

New code in `run3c`. Import Run 3B's modules, don't edit them.

### Encoder and inputs

| Module | Spec |
|---|---|
| Cameras | 6 views × 4 frames, 512 × 256 (LEAD squashed) |
| Encoder | Each camera alone; 2 tubelets → per camera 2 × 16 × 32 tokens × 1024 |
| Neck | Linear 1024 → 256 + layer norm, + true ray code per token, + time-slice embedding. Missing views and frames masked. Kept as per-camera maps (6 × 2 × 16 × 32 × 256) for sampling |
| Ego and command | Run 3B's ego-status projection (11 numbers → 256), added to every planner query |
| Auxiliary decoder | Run 3B's agent decoder (300 slots, 3 layers) + velocity output. Training only |

### Planner tokens

- 256 learned queries (32 paths × 8 steps) + the ego projection, as Run 3B (`M2:167-168`).
- **Training only:** pool paths (cap 128, KNOB) and the expert as extra path tokens with **fixed poses**. The pool draw per sample: half **look-alikes** (Run 3B's rule: per fact, failing paths and the passing paths closest to them), half **anchors shared with the matched partner** (for loss A), preferring pairs with Δy ≠ 0 (KNOB: half of those). In a rule pair, the Δy ≠ 0 anchors on the pair's rule (red light or stop sign) are taken first.
- One shared block for all 4 rounds.

### Data: rule pairs

- **Why:** Part 0b item 1: for red light and stop sign only 2–4% of shared-anchor pairs have Δy ≠ 0, and ~80% of scene pairs have none. Loss A would barely teach the rules.
- **Index (CPU, once):** for every training scene, its matched partners (existing rules) that share ≥ 1 anchor with Δy ≠ 0 on red light (colour known in both) → light partners; on stop sign → stop partners. Stored next to the pair index, never over it.
- **Draw:** per dataset per batch, 2 light pairs + 2 stop pairs (KNOB) from those lists, uniformly over scenes that have a partner; the other 12 pairs as before.
- **Keeping the learned rate true:** the rule draw makes light and stop scenes more common than in the data. For the **red-light and stop-sign fact losses only**, every sample gets weight q / (f·r + (1 − f)·q), where q = the ordinary sampler's probability of that scene, r = the rule sampler's, f = rule share (4/16). Other facts and losses unweighted. Loss A and loss C are not weighted: they learn the scene × path part, not a rate.
- Run 3B's stop-sign ×2 and VRU ×4 on LEAD stay in q.

### One round r = 1…4

1. **Decode** the 256 tokens into absolute poses P_r (Run 3B's MLP). Pose code: MLP of (x/64, y/64, cos ψ, sin ψ) from the detached pose + step embedding.
2. **Looks, per waypoint, no mixing between waypoints:**
   - Footprint look: Run 3B's (box corners × 4 heights), through `project()` on all 6 views and both time slices.
   - **Reach look:** M heads × S(t) points, S(t) = max(8, round(S_4s · r(t)/r(4 s))), r(t) = r0 + v_max · t (picked in Part 0b). Points start on fixed rings covering the disc; learned offsets from the token, bounded with tanh. Each point is a pillar at heights spanning the ground to traffic-light height (KNOB: 0.5, 1.5, 3, 5.5, 8, 11, 14 m), so light heads are sampled, including on uphill approaches. Each 3D point through `project()` into every camera; valid if depth > 0.1 m and inside the crop. Both time slices sampled bilinearly with their time embedding. Weights from the token, softmax over valid triples. Output projection zero-initialised.
3. **Facts branch, causal along the path, nothing across paths. Two streams:**
   - **Gate-1 stream** (hit, closeness, cut-in braking, off road): input = footprint and reach outputs + step embedding only. **No pose code.**
   - **Other stream** (wrong way, lane offset, metres gained, left the route, red light, stop sign): the full token.
   - Forms (v3.3): **hit, off road, wrong way, red light, stop sign, left the route** as hazards h_t with P(by t) = 1 − Π_{τ≤t}(1 − h_τ); labels "has it happened by step t". Lane offset, closeness (cap 4 s), cut-in braking (cap 8 m/s²): values per step. **No metres head, no scene head** (v3.3).
4. **Pose-update branch, planner paths only:** the token + a projection of this round's predicted facts (detached) → self-attention along the 8 waypoints, both ways → attention across the 32 paths at the same step (pool and expert masked out) → feed-forward → tokens for round r+1. (Replaces Run 3B's location-indexed deformable mixing, `D/bevformer/bev_refiner.py:45-92`.)

**Rounds and the pick.** Each round's poses P_r get facts F_r and are labelled live. The pick uses **P_4 and F_4** (as Run 3B scored the poses decoded at the start of round 4). Round 4's update feeds only the auxiliary heads.

**Pool and expert tokens** have fixed poses, so their looks and facts are computed **once, in round 4**, through the same weights.

**Masks are the same in training and at test.** Pool and expert tokens never appear in any attention the planner's paths read.

### Score and pick

**v3.3: computed at pick time from the facts. Nothing in it is trained.** Reference: `pick_scores`, `pick`, tests R14.

score_k = G_k × (w_p · prog_k + w_t · ttcok_k + w_l · laneok_k + w_c · comfort_k) / Σw

- **G_k = Π_f (1 − (1 − m_f) · P_f,k)** over the 6 gates (hit, off road, wrong way, red light, stop sign, left the route). P_f,k = round 4's P(by 4 s). m_f ∈ [0, 1] = what that failure leaves of the score.
- **prog_k**, ruler A ("best safe option now"): metres_k ÷ max_j(metres_j · G_j), capped at 1; if that max is below d_min, every path gets 1. Ruler B: metres_k ÷ d_ref, capped at 1. metres_k = arc length of path k's poses (`path_metres`). No expert, no head.
- **ttcok_k** = 1 if the predicted closeness stays at or above NAVSIM's TTC threshold at every step, else 0; **laneok_k** = 1 if the predicted lane offset stays within NAVSIM's lane-keeping threshold at every step. Thresholds read from the NAVSIM scorer code that made the labels; state them.
- **comfort_k** = NAVSIM's history comfort computed on the poses; 1 on LEAD (as before).
- **Defaults** (used for every pick until Part 5b; from the rulebooks): m = 0 for hit, off road, wrong way, red light, left the route; m = 0.8 for stop sign (Bench2Drive's multiplier; NAVSIM has none); w = (5, 5, 2, 2) (NAVSIM's EP, TTC, LK, HC weights); ruler A with d_min = 5 m (NAVSIM's progress floor); no veto.
- **Pick** = `pick(scores, p_hit_early, tau)`: highest score; optional veto drops paths whose P(hit by 2 s) > τ, falling back to the lowest P(hit by 2 s) if none is left. τ is set in Part 5b (default: no veto).

**Retired (v3.2 form, kept for the record):** S_k = Σ_t γ^t [ Surv_t · w_p · prog_t · Q_t − Σ_f w_f · P_first,f(t) − w_off · P(off road at t) ]

- γ = 0.9. **prog_t = progress_ratio(metres_t, expert_t, floor)** (v3.2): min(1, metres gained in step t ÷ expert's metres in step t) where the expert moves ≥ floor (KNOB, the built 0.25 m per step) in step t; 1 for every path where it moves less. Expert's metres: the scene head at test, true in training; the floor test uses the same. Bounded: the progress part of S is at most w_p · Σγ^t.
- Surv_t = joint: Π over the hazard facts and steps ≤ t of (1 − h). Used **only** for the progress credit.
- P_first,f(t) = h_{f,t} · Π_{τ<t}(1 − h_{f,τ}): each fact with its **own** survival (reference R2b, R4).
- Q_t = product of learned monotone shapes of wrong way, lane offset, closeness, cut-in braking, computed comfort (1 on LEAD).
- All w ≥ 0 through softplus. **Pick:** highest S_k among the 32. Nothing else runs at test.

---

## Part 2: losses

| Loss | On | Notes |
|---|---|---|
| Imitation, every round | Poses | **Expert clean in this scene** (all gates pass, stored labels): Run 3B's min-L1 to the expert + 0.5 × the rebuilt teachers, matched one to one. **Expert fails a gate:** no expert term; 1.0 × the teachers. No teachers and expert fails: no imitation for that sample (count it). Clean flag from the stored expert facts, computed once in the index |
| **A: double difference** | Fact predictions, planner round 4 tokens of shared anchors (pool tokens) | For each matched pair (s1, s2) and shared anchors k1, k2: Δ = v(s1,k1) − v(s1,k2) − v(s2,k1) + v(s2,k2). L_A = mean (Δp − Δy)² over sets, steps and facts: hit, closeness, cut-in braking, off road, wrong way, lane offset, left the route, red light, stop sign. On P(by t) for hazards, the probability for states, the value for numbers (scaled to [0, 1] by their caps). Red light only where the colour is known in both scenes. λ_A KNOB |
| **C: teacher swap** (v3.1) | Last round's poses, **only the k proposals the imitation loss matched to the teachers** | Per scene s of a matched pair, per matched slot j: own_j = L1(slot_j, T_j); cross_j = min over **bad** of L1(slot_j, b); margin_j = α · min over bad of L1(T_j, b). L_C = mean_j max(0, margin_j + own_j − cross_j), summed over both scenes. **bad** = the partner's teachers that **fail a gate in s** under s's stored labels (anchors unlabelled in s are left out; a partner teacher that is clean in s is never pushed away from). No bad paths → 0 for that scene. L1 = imitation's (mean over waypoints and x, y). **α = 0.5 (KNOB, must stay ≤ 1:** with α ≤ 1 the teachers themselves pay 0, so C never pulls against imitation, R12). Matching from the imitation loss, detached. λ_C KNOB, start 0.1 × the imitation weight. Reference: `loss_c_teacher` |
| Facts, every round | Fact heads | BCE in hazard form for the 6 gates (v3.3), smooth L1 for the numbers (lane offset, closeness, cut-in braking). Planner paths every round; pool and expert in round 4. **Pool only:** + the per-fact calibration offset on the logit; never at test. Masks as Run 3B |
| ~~B: ranking~~ (**removed v3.3**) | Score from round 4 | −Σ_i p_i^true log softmax_i(S(s, τ_i)), p^true = softmax(y^true / T) (KNOB T) over pool + expert. **Facts detached:** B trains only the w's and Q shapes |
| Auxiliary decoder | Tokens | Run 3B's detection loss + velocity, both datasets |
| ~~Expert's metres~~ (**removed v3.3**) | — | — |
| Run 3B's other auxiliary heads | — | Keep where they read the tokens; drop any that read the agent look |

- Poses go into the live labeller **detached**.
- Loss weights: Run 3B's where they exist, 1 for new ones (KNOBS). Log every loss and its share from step 0.

---

## Part 3: verification, then the smoke run, then stop

**v3.3 resume (start today):**
0. **Teachers (on the GPU, vectorised over scenes and pool paths; before the smoke run):** rebuild with the v3.3 ranking (our pick score on true facts, Decided table). Report next to the T4 (d_min 1.0) set: teachers per scene (4 / 1–3 / 0), closest teacher pair, mean true score of the 4 against the best, and the share of scenes whose teacher set changed. Then rerun V16 and V17 on the new files.
   **LEAD recovery frames (confirm, no change):** the shifted-position (perturbed) LEAD frames stay in training as in Run 3B, with the shifted images, shifted ego pose, and labels, expert path and teachers in that pose. Report their share of LEAD training samples, that all 6 views load for them, and their count among matched pairs, rule pairs and the new teachers.
1. Change only: remove loss B, the score parameters, the metres head and the expert's-metres head (and their inputs to the pose update); off road and wrong way to hazard form, with their offsets recomputed (CPU, Part 0b item 5's method, report the two numbers); the pick-time score as in Part 1. S_4s = 32, 7 heights.
2. Rerun: R (59/59), M1–M14, V1 (shapes: 9 facts, no scene head), V2–V11, V17, V20–V23.
3. Short smoke run: 200 steps. Report as before: step time, memory, every loss and its share, any NaN, and the default pick's stop share on the batch.
4. **Start Part 4 directly** if: every check passes; no NaN; no label errors; and no loss's last-10-step mean is more than 5% above its first-10-step mean (the smoke report's own flag). If any of these fails, stop and report.

**v3.2 resume (from the smoke run):** change only the progress ratio and the score parameters' learning rate. Rerun R (47/47), M3, M4, M13, V8 (loss B trains only the score). Then a **second smoke run: 300 steps at S_4s = 32, 7 heights**. Report next to the first smoke run: loss B per 10 steps; the score range and its progress / hazard / off-road parts; the prog_t distribution (must stay in [0, 1]); the softplus weights over time; loss B by expert 4 s metres (the same bins as the diagnosis); every other loss and its share; step time. Then stop for the go.

**v3.1 resume (from the Parts 1–3 report):** change only the pillar heights, loss C and the expert gating in imitation; touch nothing else. Then rerun: R (41/41), M1–M12, V1, V2, V5, V6, V8–V11, V14, V17, V20–V23, and the loss C coverage count. Then the smoke run. Report the reach look's share of step time at 7 heights next to 4. If anything fails, stop and report.

Checks page: https://claude.ai/artifact/CmyjV4r9pwuwKe9GGfJBNP. Tests in `run3c/tests`. **If a test fails, stop and report. Don't change a test to make it pass.**

### 3a. Reference maths (CPU)

1. Copy `claude/run3c-reference.py` to `run3c/tests/run3c_reference.py`; `python -I` must print `59/59 passed`.
2. `run3c/tests/test_against_reference.py`: same inputs to our functions and the reference, float64, atol 1e-5:

| ID | Our function | Reference |
|---|---|---|
| M1 | hazard → P(by t) | `cumulative_from_hazard` |
| M2 | joint survival; per-fact first occurrence | `survival`, `p_first` |
| M3 | path score and step values | `path_score` (2.235, 2.563, 5.126, 0) |
| M4 | score monotone, 1,000 random cases | R4 |
| M5 | loss B, p_true | `loss_b` |
| M6 | best-k regret, old loss C (retired, kept as a check of the reference) | `mean_regret_best_k`, `loss_c` |
| M13 | progress ratio v3.2, 500 random metres and expert metres, and the path score built on it | `progress_ratio`, `path_score` |
| M14 | v3.3 pick-time score and pick, 500 random sets (facts, metres, m ∈ [0,1], w ≥ 0, both rulers, veto on and off) | `path_metres`, `gate_product`, `progress_best_safe`, `progress_fixed`, `pick_scores`, `pick` |
| M12 | loss C v3.1, 500 random sets of slots, teachers and bad paths, α in [0, 1] | `loss_c_teacher` |
| M7 | calibration offset | `calibration_offset` |
| M8 | teacher matching | `match_teachers` |
| M9 | reach sample points | `reach_points` |
| M10 | validity mask | `pinhole_valid`; NAVSIM through `project()` |
| M11 | double difference and loss A, per step | `double_difference`, `loss_a` |

### 3b. Wiring tests (tiny random weights, batch 2, deterministic ops)

| ID | Test | Expected |
|---|---|---|
| V1 | Shapes | tokens 6 × 2 × 16 × 32 × 256; 32 × 8 poses per round; 9 facts per waypoint (6 hazards + lane offset, closeness, cut-in braking); no scene head (v3.3) |
| V2 | Reach look at zero init | output exactly 0; planner identical with the block present-at-zero and removed |
| V3 | Facts causal within a round | change waypoint 6's pose and token at a round's input: that round's facts at steps 1–5 unchanged, bitwise |
| V4 | Pose update both ways | same change: waypoint 2's next-round token changes |
| V5 | Pool invisible to the planner | change pool poses or count: the 32 planner paths' poses and facts unchanged, bitwise |
| V6 | Gate 1 | change only the pose code with the looks held fixed by a hook: hit, closeness, cut-in, off road unchanged |
| V7 | Loss A sees only scene × path | build a prediction that is any scene-part + path-part: loss A's gradient with respect to it is the same as for a constant prediction (Δp = 0); and loss A is computed only on anchors labelled in both scenes |
| V8 | (v3.3) No score parameters | the model has no score weights or Q shapes; the score at pick time has no gradient path into the model; the removed heads are gone from the parameter list and the pose-update input |
| V9 | Labeller detached | labeller inputs and labels have no gradient |
| V10 | Calibration offset | only on pool tokens, only in training |
| V11 | Same masks in train and eval | dropout off: identical planner outputs |
| V12 | Frames | tagged frames land in tubelet 1 = (t−1.5, t−1), tubelet 2 = (t−0.5, t); a dropped frame is masked, never black; the drop happens in the configured share of samples |
| V13 | Projection | ground-truth boxes through `project()` into all 6 views, 20 frames per source, images saved; LEAD squashed |
| V14 | Reach look on real calibration | for agents within r(4 s) of a 4 s waypoint, valid cameras include the one whose crop contains the agent; for a frame with a governing light within the disc **whose head at least one camera sees at time t**, at least one pillar point lands on the light head's box. Report heads seen by no camera separately |
| V15 | Computed comfort | equals NAVSIM's comfort function on 500 expert paths (1e-6) |
| V16 | Teachers on real batches | 4 distinct proposals where 4 teachers exist; teacher spacing ≥ d_min |
| V17 | Imitation loss | where the expert is clean: equals Run 3B's on the same inputs, apart from the teacher files and one-to-one match |
| V23 | Expert gating | on real batches: samples whose expert fails a gate get no gradient from the expert term and a teacher weight of 1.0; clean-expert samples keep both terms at 1 and 0.5; the flag matches the stored expert facts on 1,000 samples |
| V18 | Matched pairs in the batch | every sample has its partner in the batch; partners never share a log or route |
| V20 | Loss C reaches the planner, and only the teacher slots | (v3.1 setup, Navvrat: each bad path sits **0.1 m on the far side of its matched slot from the teacher** — bad, slot, teacher in that order — so every matched slot's hinge is active and moving toward the teacher also moves away from the bad path.) Loss C alone: non-zero gradient on round-4 poses of **every** matched slot, pointing toward its teacher; exactly 0 on the other proposals, on pool and expert tokens, and on rounds 1–3. Two more cases with **expected gradient exactly 0**: a matched slot moved far from its bad path (hinge off), and a slot with the bad path **between it and its teacher** (L1: any move toward the teacher is an equal move toward the bad path, so loss C is neutral there by design and imitation does the pulling) |
| V21 | Loss C never fights imitation | set the matched slots to the teachers: loss C = 0 and its gradient = 0, on real batches |
| V22 | Bad paths | every path in a scene's bad set is a partner teacher that fails at least one gate under that scene's stored labels; partner teachers unlabelled or clean in that scene are never in it |
| V19 | Rule pairs | the configured number per batch; each has ≥ 1 shared anchor with Δy ≠ 0 on its rule, and those anchors are in the pool draw; importance weight applied only to red-light and stop-sign fact losses on rule-pair samples |

### 3c. Smoke run

Before the run, on CPU: **expert check** — per dataset and command, the share of training scenes whose expert fails at least one gate, broken down by gate (hit, closeness, off road, wrong way, red light, stop sign, left the route, comfort on NAVSIM), and the share where the expert fails and there are no teachers. **Loss C coverage** — per dataset, the share of matched pairs (ordinary and rule) where at least one partner teacher fails in the scene (loss C active), the bad-set size p10/p50/p90, and the teacher-to-nearest-bad distance p10/p50/p90. **Rule-pair count** — per dataset, the number of training scenes that have at least one rule partner (light, stop sign), the partners per scene p10/p50/p90, and the share of shared-anchor pairs with Δy ≠ 0 on red light and stop sign in rule pairs next to Part 0b's 2–4%. If a dataset has too few to fill its rule slots, report it and fill the slots with ordinary pairs; don't relax the matching.

200 steps, S_4s = 64, then 50 steps at 32. Report s/step for both, GPU memory, every loss and its share, the live labeller's share, any NaN. Then stop for Navvrat's go.

---

## Part 4: the run (after the go)

| | |
|---|---|
| Data | Run 3B's: NAVSIM navtrain minus the 51 held-out logs; LEAD training side minus the 416 held-out routes |
| Batch | 64 = 32 NAVSIM + 32 LEAD, as 16 + 16 matched pairs, of which 4 + 4 are rule pairs (KNOB) |
| Sampling, augmentation | Run 3B's (stop-sign ×2, VRU-in-path ×4 on LEAD, camera jitter, a whole camera dropped in 10% of samples) + missing-frame drop |
| Length | **≈ 7 passes** (v3.3): 7 × the steps per pass, schedule set to that; at 10.3 s/step ≈ 2.8 days on a quiet GPU. Report the expected end time at step 2,000 |
| Checkpoints | Every pass, trainable weights only, new path each time |
| Start | v3.3: directly after the short smoke run if Part 3's v3.3 conditions hold. Report at step 2,000 without stopping. Stop only on NaN, a loss not falling, a stalled loader or label errors |

---

## Part 5: checking what is good

### 5a. During the run (held-out NAVSIM and LEAD, step 2,000 and every pass)

1. Step time and every loss with its share.
2. **Facts:** within-scene pairwise accuracy per fact, per round. Reliability per fact and step on the planner's proposals and on the pool.
3. **The pick (default formula, v3.3):** true score vs best of 32; share where it is a true top; share of picks that stop while the expert moves.
4. **Refinement reacting:** share of round-1 predicted hits gone by round 4, and of those, the share whose true hit is also gone.
5. **Proposals:** nearest-proposal distance to the expert; spread of the 32.
6. Auxiliary decoder recall by range and direction.
7. **Loss C watch (does it backfire?):** loss C's share of the total; the share of scenes where it is active and above 0; next to step 0 and to Run 3B at the same step where it exists: nearest-proposal distance to the expert, spread of the 32, and the share of the 32 that are clean under the live labeller. Report; Navvrat decides.

### 5b. On the chosen checkpoint, offline

| Comparison | Tells you |
|---|---|
| NAVSIM ladder: default formula, fitted formula (5b), T4, with predicted and with true facts | Facts gap or formula gap |
| **Shape vs scene, per fact:** pairwise accuracy of the planner's heads against the blind probe's (hit 0.874 / 0.801, off road 0.653 / 0.819, red light 0.853 / 0.752, stop sign 0.777 / 0.534) | Whether each fact uses the scene |
| Loss A on held-out matched pairs, against a constant prediction | How much of the scene × path part is learned |
| Scene swap: the 32 final paths with another matched scene's tokens, mean pose change, next to Run 3B | Whether proposals depend on the scene |
| **Light swap:** LEAD consecutive frames at the same approach where the governing light changes red ↔ green and the ego moves < 1 m: red-light facts on line-crossing paths, and whether the pick changes between stop and go | Whether the model reads the light itself |
| Pick after rounds 1, 2, 3, 4 | Whether refinement improves the pick |
| The fitted numbers next to the defaults; true score of the pick on NAVSIM and on LEAD separately | What the union rulebook settles on; the cost of one score |

**Checkpoint choice:** every pass's held-out pick (NAVSIM and LEAD) side by side. Navvrat picks.

### 5b-fit. Fit the score (v3.3), after training, before 5c

On the chosen checkpoint, with its saved facts for the 32 planner paths on the held-out NAVSIM logs and LEAD routes. **Split each by log / route into halves A and B; fit on A, report on B.**
- **Search:** m_f ∈ [0, 1] for the 6 gates; w = (w_p, w_t, w_l, w_c) ≥ 0; ruler A (d_min ∈ {0, 2.5, 5, 10} m) or ruler B (d_ref ∈ {30, 45, 60} m); veto τ ∈ {none, 0.1, 0.2, 0.3, 0.5}. Grid or random search (≥ 2,000 settings), seed 20261126.
- **Objective:** mean true score of the picked path over NAVSIM and LEAD held-out, the two weighted equally (NAVSIM: EPDMS from the NAVSIM scorer; LEAD: the Part 0b item 4 target on the picked path).
- **Report** for the defaults, the best setting and the top 10: the objective on A and B; NAVSIM EPDMS and LEAD target separately; share of picks that truly fail a gate; share that stop while the expert moves (pick < 3 m over 4 s, expert ≥ 5 m); best of 32 for reference. **Navvrat picks the setting.** It is then locked for every benchmark in 5c.

### 5c. Benchmarks, next to Run 3B and released Drive-JEPA

- NAVSIM navtest: EPDMS both forms, sub-scores, the code version stated.
- Bench2Drive 220: the 6-camera agent with the 1.5 s buffer, 2 Hz. Driving score, success, infractions by type, scenario types.
- HUGSIM: HD-Score per dataset, scenarios completed.
- **The hypothesis:** Bench2Drive failures with a clean path among the 32 at the failure, and how far before clean paths run out the pick goes bad, next to Run 3B's 49 of 100 and 1.5 s.

---

## Rules

- Never: navtest, navhard, Bench2Drive's 220 evaluation routes, the 380 overlap routes, HUGSIM scenes, except in Part 5c.
- Don't change Run 3B, its labels, packs, caches, checkpoints or results. New code in `run3c`. Never overwrite a run, cache or result.
- No thresholds or verdicts beyond what's written here. KNOBS are reported with the value used.
- Stop where this file says stop.
- Log in `agent_memory/<date>.md`.

---
## Run notes (mine)
- 25 Nov ~19:30 v2 received; Part 0b started. Item 6 (L1/R1): Phase 1's exact rule (crop 28 rows, 512 x 256 INTER_LINEAR, JPEG q95)
  applied to the NAS originals -> {data.paddock_data}/navsim-l1r1/navsim (byte copies of the 1920 x 1080 originals would be
  ~56 GB and do not fit; ~16 GB is the re-encoded size). One NAS job, 6 workers, log part0b/navsim_lr/logs/copy_l1r1.log.
- tests/run3c_reference.py saved from the pasted text (Part 3a copies it here).
- 25 Nov ~20:30 Part 0b done, report https://claude.ai/artifact/HTsFbubM4LJp5pHQ8rUD8b (local part0b/report). L1/R1 images:
  {data.paddock_data}/navsim-l1r1/navsim (268,018, 15.19 GB; 36,972 missing everywhere). Teacher files:
  paddock-data/run3c/part0b/teachers/; LEAD target: paddock-data/run3c/part0b/lead_target/targets.npz. STOPPED for Navvrat's picks.
- 25 Nov ~20:40 v3 received (picks r0 3, v_max 18, S_4s 64; d_min 1.0; rule pairs). Parts 1-3 started. BUILD_LOCK.md written because a
  second live session of this conversation exists (two `claude --resume` processes).
- 25 Nov ~21:50 Parts 1-3 report https://claude.ai/artifact/VYpAaJnRWrMnkqUYewn9vr; waiting on V14 pillar heights + loss C form before the smoke run.

- 25 Nov ~22:00 v3.1 received; builder = session PID 404466. Gates (expert clean, bad set) = Run 3B's T4 penalty facts r3b/score.py PEN
  (hit, offroad, red == 1, stop, left_route) = the teacher clean rule. Missing: the 41-test reference (R12, loss_c_teacher).
- 25 Nov ~22:40 Navvrat pasted the 41-test reference (saved as tests/run3c_reference.py; the 33-test one kept as
  run3c_reference_33tests_v3.py) and the V20 setup fix above (bad paths next to the matched slots + a hinge-off slot).
- 25 Nov ~22:55 Navvrat's V20 setup v3: bad path 0.1 m on the far side of each matched slot (bad, slot, teacher), gradient toward
  the teacher, + two exactly-0 cases (hinge off; bad between slot and teacher: neutral by design under L1).- 25 Nov ~23:57 smoke run stopped by me at step ~25 (pgid 4151969) to remove host syncs + profile; baseline 18-41 s/step.
- 26 Nov 11:40 smoke report https://claude.ai/artifact/S9ESYtheyW2yvxq57A83p9; STOPPED for the go.
- 26 Nov ~12:50 v3.2 received (progress capped: reference progress_ratio, R13; score weights + Q shapes own lr 1e-2). 47-test
  reference saved as tests/run3c_reference.py (41-test one kept as run3c_reference_41tests_v31.py); v3.1 spec kept as CLAUDE_v31_26nov.md;
  code before v3.2 in before_v32/.
- 26 Nov 12:48 Navvrat: stop the processes. Killed pgid 70036 (run_lossb_diag.sh + train.py lossb_diag_s32_26nov, at step 178 of 200);
  v3.2 edits not started (spec + 47-test reference installed only, R 47/47).
- 26 Nov 14:25 v3.2 built: R 47/47, M1-M13 13/13, model wiring 13/13 (V8 pass). Smoke run 2 started: run3c_smoke2_s32_v32_26nov
  (300 steps S32, 7 heights, micro 16, --diag-loss-b 1, --lr-score 1e-2; smoke/run_smoke3.sh).
- 26 Nov 15:50 offset check tests/test_lossb_no_offset.py PASS (loss B scores == eval-mode scores bitwise; offset only in the pool
  fact loss). heldout_hit_vs_clean.py written (dry run on step 0, 1 batch: 62 scenes, 32% above); chained after smoke2b
  (smoke/run_heldout_after.sh, steps 0,300, 32 held-out batches). Weights by name, stopped run, step 212: w_p 1.208, hit 0.842,
  left_route 0.790, red 0.872, stop 0.679, off 0.864.
- 26 Nov 15:35 Navvrat asked for weights by name, offset check, held-out hit-above-best-clean at step 0 vs 300. train.py saved no
  weights -> stopped run3c_smoke2_s32_v32_26nov at 213 steps (log kept), added --save-steps (weights_step#####.pt, open 'xb'),
  restarted as run3c_smoke2b_s32_v32_26nov --save-steps 0,300.
- 26 Nov 16:25 v3.3 received (score not trained; 59-test reference). Stopped run3c_smoke2b_s32_v32_26nov at 84 steps and the chained held-out
  check (both test the retired learned score; GPU needed for v3.3). Removed a stray repo-root CLAUDE.md my 15:32 log line created.
- 26 Nov 16:30 v3.3 spec installed; 59-test reference = tests/run3c_reference.py (59/59; 47-test kept as run3c_reference_47tests_v32.py);
  v3.2 spec kept as CLAUDE_v32_26nov.md; code before v3.3 in before_v33/.
- 26 Nov 16:40 v3.3 build: offsets haz (NAVSIM offroad 2.830 ww 1.701; LEAD offroad 2.666 ww 1.797; state form recomputed = Part 0b);
  R 59/59, M 14/14, model wiring 11/12 (V8 name-filter false positive, asked), V20-V23 4/4 after reverting my 6-gate expert-clean change.
  Teachers v3.3 rebuild running in a fork. Smoke run waits for Navvrat on V8.
- 26 Nov 16:56 all v3.3 checks pass (R 59/59, M 14/14, model 14/14, data 6/6, V20-V23 4/4, lane test); smoke run_smoke_v33 started
  (run3c_smoke_v33_26nov, 200 steps S32, saves 0 and 200). Wrong-way-only check in a fork; Part 4 waits on it.
- 26 Nov ~17:40 wrong-way-only check (fork): blocker in NAVSIM 310/722 (43%), LEAD 2,628/4,087 (64%) -> NOT every case -> Part 4 WAITS
  for Navvrat (rule). Report https://claude.ai/artifact/MJvuJVYpbt8hvwjdwgA8tS (local part3_v33/wrongway/report). Gate rule unchanged.
- 26 Nov 18:32 v3.3 smoke done: 200 steps, 30.1 s/step (GPU 100% others), 15.8 GB, no NaN, 0 label errors, total 75.9 -> 31.3;
  aux_key_l1 5.58 -> 6.92 (+24%) = start condition FAILS (it rises ~5.7 -> ~7 after step ~100 in every smoke run, v3.1/v3.2 too);
  default pick stop 48% -> 0%, pick metres 2.9 -> 10.7 m. Part 4 NOT started (also waits on the wrong-way decision).
  Report smoke/report/smoke_v33.html, artifact link in the reply.
- 26 Nov 19:50 Navvrat: start Part 4 despite aux_key_l1 (target moves with the proposals, rose in every smoke run); wrong-way gate
  rule kept (5 gates expert clean / bad set, 6 teachers); reasons in HISTORY.md. Part 4 STARTED 19:50: run3c_v33_main_26nov,
  PGID 3615298, log run4/logs/run3c_v33_main_26nov.log; first steps 26-27 s (GPU shared). Step-2,000 and every-pass report adds:
  aux_key_l1 against the expert path's key agents (fixed target) next to the current one; pick stop share where the expert
  stops vs moves; step time and projected finish date at the current load. Read-only DDC check on the 722 NAVSIM experts +
  wrong-way vs DDC disagreement on the pool paths (for the next run, not blocking).
- 26 Nov 20:10 Navvrat: micro 32 x 2 (batch 64 unchanged). run3c_v33_main_26nov stopped at step 32 (kept). Part 4 now
  run3c_v33_main_mb32_26nov, run4/run_part4_mb32.sh, PGID 3806258, log run4/logs/run3c_v33_main_mb32_26nov.log.
- 26 Nov 20:15 DDC check (fork, read only, for the next run): 722 wrong-way-only NAVSIM experts, NAVSIM's own DDC (v2.0.0, pdm_scorer.py:540-589;
  stored nv_multi = official on 722/722 and on 233,127/233,127 pool rows): 1 / 0.5 / 0 = 114 / 343 / 265 raw, 378 / 343 / 1 with NAVSIM's
  human penalty filter (logged human DDC 0 in 264). Pool rows, training scenes (32.6 M): ww vs DDC<1 disagree 18.9%; of our ww rows
  DDC<1 93.7%; of DDC<1 rows our ww 23.9% (rest: 97.7% off road and/or left route). DDC = progress with the centre in no ROUTE lane
  polygon, heading-blind. Code part3_v33/ddc, out paddock-data/run3c/part3_v33/ddc, https://claude.ai/artifact/TiW1KZAjSiuZcUc53aFp88
- 26 Nov 20:15 Part 5a eval built (fork): part5a/eval_5a.py RUN STEP -> paddock-data/run3c/part5a/RUN/stepSSSSS/ (results.json +
  per_sample.npz), items 1-9 (5a 1-7 + aux_key_l1 current vs expert-path key agents, stop share expert stops/moves, finish time);
  1008 NAVSIM + 1008 LEAD held-out (Run 3B's linspace rule; NAVSIM agents n_true 18,205 = Run 3B's, same samples), ~8 min,
  peak 6.3 GB (cap 16 GB) + labeller 3 GB. Step 0 done on run3c_v33_main_26nov (part5a/run3c_v33_main_26nov/step00000);
  run3c_v33_main_mb32_26nov's step-0 tensors are identical (part5a/same_weights.py; sha256 differs only by stored args).
  Watcher part5a/watch.sh (default RUN run3c_v33_main_mb32_26nov, baseline step 0 from run3c_v33_main_26nov) NOT started.
- 26 Nov 20:20 Part 5a watcher STARTED (part5a/watch.sh, PGID 3974920, log part5a/logs/watch.log) for run3c_v33_main_mb32_26nov;
  step-0 baseline = run3c_v33_main_26nov step 0 (425 tensors bit-identical). DDC check done: https://claude.ai/artifact/TiW1KZAjSiuZcUc53aFp88
  DISK: / (paddock-data) 1.5 GB free, falling 0.3-3 MB/s (system journal/syslog, lhos logs, netdata; not ours); the run must
  still write ~2.1 GB (weights, resume files, log). Asked Navvrat about moving old outputs to {data.hdd}.
  Fixed-target aux_key_l1 nearly empty: the labeller's key agents exist only when a path hits / sets TTC; expert has none in all
  1,008 NAVSIM and 93% of LEAD held-out samples. Smoke log: valid cells/sample 1802 -> 633 (steps 50-74) -> ~1800-2000 as
  pick metres 2.7 -> 10.6, aux_key_l1 5.5 -> 7.1 with it.
- 26 Nov 23:55 Loss A diagnosis (Navvrat's 5 questions; diag_loss_a/diag_a.py = train.run_chunk on fixed weights, loss A recomputed
  to 3.6e-8). v3.3 smoke weights step 0 / 200 (main run has none before 2,000), 256 training samples, 128 pairs: loss A / baseline
  mean(dy^2) 0.97-1.31 at step 200 (1.00 at step 0); std dp 0.004-0.06 vs std dy 0.06-0.55; corr(dp, dy | dy != 0) -0.23..+0.23
  (lane offset +0.15 / +0.20); loss A on probabilities (no offset), hazard p(1-p) 0.02-0.05, h(1-h) 0.005-0.014; reach look norm
  0 -> 4.9 vs footprint 7.8 -> 13.8; grad loss A vs fact BCE: reach 0.087 vs 1.58, LoRA 0.0015 vs 0.017; lambda_a 1.0, 32 pairs/step,
  42 anchors/pair. Report https://claude.ai/artifact/Xq5NrP8CT6xgMs2stmNoLx (local diag_loss_a/report/loss_a_diag.html).
- 27 Nov 11:55 Step 2,000 reached 11:28 (0 train label errors, 0 NaN). Part 5a eval: watcher's step02000 had 56 NAVSIM labeller OOMs
  at the 3 GB cap (GPU full; kept); re-run _lab5 (cap 5 GB) died on CUDA OOM when another user's 15.6 GB job started (empty dir kept);
  _lab5b (cap 5 GB, eval micro 8) clean: 0 label errors, 1,008 + 1,008, 8.9 min, peak 3.7 GB. Report part5a/report/build.py RUN STEP TAG
  -> https://claude.ai/artifact/1FhroLrTSxv4AD5KFRrxPu . Pick stop share expert stops / moves: NAVSIM 45.9% / 0.9%, LEAD 42.9% / 11.2%.
  Projected finish Thu 3 Dec ~01:00-03:00 IST at 22.1 s/step. Watcher's later passes still use lab cap 3 GB (not changed).
- 29 Nov 12:45 Pass 1 (3,358) and pass 2 (6,716) evals ran via the watcher, 0 label errors, 1,008 + 1,008 each. Reports
  https://claude.ai/artifact/TkmhFwxSRund9DU9fsPAHb (pass 1), https://claude.ai/artifact/5KaNirnWnVpZcoooK3hZQJ (pass 2).
  DISK: / 5.0 GB free (falling ~3 GB/day, mostly not ours; /var/log 2.3 GB), {data.hdd} 0 free. b2d_diag (5.6 GB, 70,170 files)
  moved to {data.nas}/navrant/paddock-runs/bench2drive-diagnostics/b2d_diag (rsync -c 0 diffs, counts + bytes equal), local
  replaced by a symlink; / now 11 GB free. Navvrat had said delete it; moved instead to keep Run 3B results.
- 29 Nov 13:40 Step-6,716 analysis (Navvrat's list; analysis only): part5a/extra_6716 (dump.py held-out + train split, nav_epdms.py,
  analyze.py, build_page.py) -> https://claude.ai/artifact/CEqQiPk7zfhAGpMfv15C9r ; data part5a/RUN/step06716_dump_b, _dump_train (first held-out
  attempt step06716_dump empty: labeller timed out while the GPU was full). NAVSIM EPDMS ladder (1,008): default 0.858, search best
  (half B) 0.853, default on true 0.912, best of 32 0.959 (Run 3B 0.868 / 0.879 / 0.904 / 0.959). Expert stops, pick moves: LEAD 90
  (red-light reason 47: pick runs red 17; stopped car 17: hits stopped 3; stop sign 16: runs it 11), NAVSIM 31 (1 red run).
  LEAD search objective uses the LEAD true score (Part 0b target needs contacts / offroad_b2d not in live labels). Loss A diag
  main_mb32_step6716: ratio 0.64-0.83 most facts, corr +0.38..+0.71, cut-in ~1.0 / ~0.
- 30 Nov 09:35 Pass 3 (10,074) eval via the watcher, 0 label errors, 1,008 + 1,008 (8.2 min). Report
  https://claude.ai/artifact/239TFS91FqmeMMsvv5PTiA . True score of pick NAVSIM 0.724 (6,716: 0.716), LEAD 0.711 (0.675). LEAD expert
  stops (< 3 m, n 133): pick moves 127 (6,716: 90). Pick stop while expert moves LEAD 3.0% (11.2%). Training step 11,289, 17-18 s/step.
- 01 Dec 11:20 Pass 4 (13,432; 0 label errors) https://claude.ai/artifact/GKfUMXciDRQ7bHxEvPyPaE ; pass 5 (16,790; 88 label errors =
  cusolverDnCreate INTERNAL_ERROR in the labeller, GPU full; 928 NAVSIM + 1,000 LEAD labelled; not re-run) https://claude.ai/artifact/2WxskSKTUWJhKTX2NpvFA8 .
  True score of pick NAVSIM 0.712 / 0.734, LEAD 0.726 / 0.729; LEAD pick moves while expert stops 127/133, 126/131. Step 17,430, 17.4 s/step.
- 01 Dec 15:20 BOX CRASH: training log ends 14:07:15 at step 18,068 (last line normal, 0 NaN, 0 label errors); previous boot's journal
  ends 14:07:00 with nothing unusual (hard freeze); system boot 14:52. Trainer and watcher gone. Last resume point = step 16,790
  (weights_step16790.pt + resume_step16790.pt). train.py has no load path yet; PairBatchSampler is deterministic in (seed, step) with
  start=; aug generator state not saved. / now 103 GB free (device shows as nvme0n1p2). Asked Navvrat for a go to resume.
- 01 Dec 15:55 RESUMED from step 16,790 with Navvrat's optimized trainer (train_opt.py, model/run3c_model_opt.py, model/aug3c_opt.py;
  launcher run4/run_part4_mb32_opt_resume.sh 16790, wrapper log run4/logs/part4_opt_wrapper.log, PGID 634221). New run
  run3c_v33_main_mb32_opt_from16790 (log run4/logs/run3c_v33_main_mb32_opt_from16790.log). Code read before launch: same sampler
  batches (start=16790; rules equal), same LR (1.959e-5 / 1.959e-6 at 16,790), FastFootprintLook coords detached in both (plan()
  detaches poses), labeller sends 128 rows (rows 128-159 were never read), aug FP32 10-iter undistort, fused Adam, compiled heads;
  aug generator seeded seed+1+start (aug draws differ from the lost steps). First 10 steps vs crashed run's same steps: total mean
  8.146 vs 8.256 (corr 0.84), loss_a corr 0.99, fact_hit 0.995. Step time 7.5-8.4 s on a quiet GPU (was 14-25 s).
  Watcher part5a/watch_resume.sh (PGID 750790, log part5a/logs/watch_resume.log) evals 20,148 and 23,506, step-0 baseline run3c_v33_main_26nov.
- 02 Dec 10:15 The 16,790 resume (PGID 634221) and the pass-6 eval were both killed at 10:15:05 (no CAP line: not our watchdog;
  Navvrat asked why our processes took 60 GB RAM; box 123 GB RAM, load avg ~150 at the time; step 20,161 had taken 4,558 s).
  Pass 6 weights/resume saved 05:21 (step 20,148); steps 20,149-20,161 lost. Restarted 10:16 from 20,148:
  run3c_v33_main_mb32_opt_from20148 via run4/run_part4_mb32_opt_resume_lowmem.sh (same as Navvrat's launcher + --workers 4
  [was 8; data rngs seeded per pair id so batches unchanged] + TORCHINDUCTOR_COMPILE_THREADS=1), PGID 2986749. Measured PSS
  after start: 25.0 GB (trainer 11.5, 15 labeller procs ~11, 4 loader workers 1.2). Pass 6 eval re-run: eval_5a
  run3c_v33_main_mb32_opt_from16790 20148 --tag _b (first attempt dir step20148 empty, kept). Watcher watch_resume.sh for
  the new run (23,506), log part5a/logs/watch_resume_20148.log. RAM log every 5 min: run4/ram_log.sh -> run4/logs/ram_log.tsv.
- 02 Dec 10:35 Pass 6 (20,148) eval _b: 0 label errors, 1,008 + 1,008, done 10:28, eval PSS 9-13 GB (training 23-25 GB). Report
  (build.py now takes LOG_RUNS=a,b,c to join resumed runs' train logs; old copy build_before_logruns_02dec.py)
  https://claude.ai/artifact/Y1bk9V55duija23LDvtRx5 . True score of pick NAVSIM 0.724, LEAD 0.724; LEAD pick moves while expert stops 128/133.
- 02 Dec 22:10 Part 4 DONE: run3c_v33_main_mb32_opt_from20148 reached 23,506 at 21:14:55, EXIT 0, no NaN, 0 label errors
  (last-100 mean total 7.99, step 10.8 s). weights_step23506.pt + resume_step23506.pt in the run dir. Pass 7 eval (watcher) done 21:21,
  0 label errors, 1,008 + 1,008. True score of pick NAVSIM 0.725 (best of 32 0.857), LEAD 0.721 (0.895); LEAD stop while expert
  moves 1.2%; pick moves while expert stops NAVSIM 29/37, LEAD 128/133. Report https://claude.ai/artifact/WsnW2W2ULhHjXZ3Krqwoot
  (LOG_RUNS joined 26nov -> opt_from16790 -> opt_from20148). RAM logger stopped. Part 5a done for all 7 passes; 5b checkpoint choice: "Navvrat picks" (spec).

# Run 3C Part 3 test history (every failure, its cause and what changed; expected results never edited)

- 25 Nov ~21:05 test_against_reference.py first run: M10 FAIL -- the test's own loader read enc6v's nav_calib.pkl as a dict of
  frames; the frames are under ['frames'] (enc6v train6.py:48). Fixed the loader line only; the check and its expectation are the
  same. Re-run: 11/11 (M10: 0 of 120,000 (point, camera) flags differ, NAVSIM project_t vs geom.project + in_image).
- 25 Nov ~21:50 test_wiring_model.py first run: 11/13.
  - V11 FAIL (train vs eval planner outputs differ by ~1e-8): cause = PyTorch's eval-only fused attention 'fast path'
    (nn.MultiheadAttention / TransformerEncoderLayer), same masks, different kernel. Model change: run3c_model.py disables the
    fast path for the process (torch.backends.mha.set_fastpath_enabled(False)); with it off the difference is exactly 0.
  - V17 FAIL with 0 qualifying cases: the random inputs never met the test's own precondition (nearest teacher already one to
    one in all 4 rounds x 3 samples), so nothing was compared. Fixture change: half the trials place each teacher next to a
    different proposal. Expectation unchanged (equal to Run 3B's loss there). Re-run: 13/13, V17 25 cases, max |diff| 0.
- 25 Nov ~23:00 test_wiring_data.py first run: the V15 GPU labeller re-ran the module-level test in its spawned workers (no
  __main__ guard) and timed out; V15 moved to test_v15_comfort.py (guarded). Not a result change.
- 25 Nov ~23:20 test_wiring_data.py: 5/6. V12, V13, V16, V18, V19 PASS; test_v15_comfort.py: V15 PASS (4,000/4,000 flags, 500 paths).
  - V14 FAIL (not changed; stopped and reported): agents 1,312/1,312 PASS; lights 389/400. The 11 misses: 7 heads above the top
    pillar height 5.5 m (Town03 uphill intersections, head bottom 7.3-13.7 m above the ego; one Town15 pole 6.5 m) and 4 heads
    4-6 m away that no camera sees (overhead, above every view's FOV). All heads: bottom z p10/p50/p90 2.64/5.49/5.75 m, top
    3.47/6.41/6.64 m. Pillar heights are a KNOB (0.5, 1.5, 3, 5.5 m) -> Navvrat's call.
- 25 Nov ~22:15-22:45 v3.1 resume (session PID 404466). Changes: pillar heights (0.5 .. 14 m, 7), loss C teacher swap
  (maths.l1_xy / loss_c_teacher, losses3c.loss_c_teacher, loader bad sets), expert gating in imitation (index expert_clean_*.npz).
  v3 results kept in results_v3_before_v31/. V14's light count changed to Navvrat's v3.1 definition.
  - test_wiring_model.py 13/13 (7 heights); test_wiring_data.py --skip-v15 6/6 (V14 lights 396/396 seen + 4 unseen apart).
  - test_v31.py run 1: 3/4, V20 FAIL (fixture: bad paths next to slots 0 / 5, matching picked 5 / 27 / 28). A fixture edit + rerun
    was blocked (changing a test after a failure) and reverted; Navvrat then specified the V20 setup (bad paths next to the matched
    slots + one slot moved far, hinge off) in the v3.1 spec.
  - 41-test reference: 41/41. test_against_reference.py M1-M12: 12/12 (M12 max |diff| 3.6e-15, 88 of 500 sets with no bad paths).
  - test_v31.py run 2 (Navvrat's V20 setup): 3/4, V20 FAIL: 'non-zero on every matched slot' False although every hinge is active.
    Cause: L1's gradient is the sign of each coordinate difference; the setup puts each bad path at slot + 0.1 (same side as the
    teacher at slot + 3 m), so d own / d slot and d cross / d slot are equal and cancel exactly. The hinge-off check held (slot 28:
    hinge -1.45, gradient 0). Not edited; stopped and reported.
- 25 Nov ~22:55 Navvrat's V20 setup (spec v3.1, final): bad path 0.1 m on the far side of each matched slot from its teacher
  (bad, slot, teacher), descent toward the teacher; + two exactly-0 cases (hinge off; bad between slot and teacher). test_v31.py
  run 3: 4/4. V20: loss 8.93, non-zero on every matched slot, descent toward the teacher, 0 elsewhere; hinge-off slot 28 (hinge
  -1.54) grad 0; bad-between slot 5 (hinge +4.61, active) grad 0, as specified for L1. Rerun set now complete: R 41/41, M1-M12
  12/12, model wiring 13/13, data wiring 6/6, V20-V23 4/4.

## 26 Nov 14:25 v3.2 (progress capped, score lr 1e-2)
- Changed only: maths.progress_ratio (reference progress_ratio) used in Score.forward / Score.parts; train.py score.* parameters in
  their own Adam group, lr --lr-score 1e-2, same warm-up and cosine. Code before in run3c/before_v32/.
- R 47/47 (tests/run3c_reference.py = the 47-test reference; 41-test one kept as run3c_reference_41tests_v31.py).
- M1-M13 13/13 (M13 new: ratio 0.0 diff, score 1.8e-15 over 500 random, 950 waiting steps, 2853 capped).
- Model wiring 13/13 incl. V8 (loss B gradient only on 'score'); log tests/logs/test_wiring_model_v32.log.
- test_lossb_diag.py PASS (parts rebuild S to 7e-7; prog p50/p99/max 1.0/1.0/1.0 on the random case).

## 26 Nov 16:20-16:40 v3.3 (score not trained; 6 hazard gates; no metres / scene head)
- Changed: model (HAZ 6 gates incl. off road + wrong way as hazards, no metres head, no scene head, no Score / MonotoneQ, facts_code
  9 wide, o_head 5), losses3c (labels by step t via running max, |lane offset| target, loss_b removed), maths (path_metres,
  gate_product, progress_best_safe, progress_fixed, pick_scores, pick; TTC_OK_S 1.0, LANE_OK_M 0.5 from NAVSIM pdm_scorer.py:76,78),
  train.py (no loss B / score lr / metres loss; offsets for off road + wrong way from part3_v33/offsets/offsets_haz.json; default
  pick logged; --save-every). Code before: run3c/before_v33/.
- R 59/59 (59-test reference). M1-M14 14/14 (M14 new: pick functions 0 to 7e-15, pick equal 5000/5000).
- test_wiring_model.py: V1 and V8 rewritten to the v3.3 definitions (spec). First run 11/12: V8 FAILED -- its name filter '.q.' flags
  the agent decoder's attention query projections (agent_decoder.d.layers.*.sa.q / .ca.q, 12 names, Run 3B's decoder), not score Q
  shapes; every other V8 part passes. Test NOT changed; asked Navvrat. Log logs/test_wiring_model_v33.log.
- test_v31.py (V20-V23) first run 2/4: V22, V23 FAILED because I had moved expert clean + bad set to 6 gates (wrong way added), not in
  v3.3's change list (722 NAVSIM / 4,087 LEAD experts clean under 5 gates fail wrong way). Reverted MY change (data.py back to the
  v3.1 5-gate rule), tests untouched: rerun 4/4 (logs/test_v31_v33b.log). 6-gate files kept unused: index/expert_clean_v33_*.npz.

## 26 Nov 16:45-16:55 v3.3, Navvrat's answers applied
- V8 (Navvrat: narrow to the score's own names): filter = score.*, metres_head*, leaf names w_p / w_haz / w_off, Score / MonotoneQ
  modules. First V8 kept as tests/test_wiring_model_v33_first.py (+ logs/test_wiring_model_v33.log, FAIL). Positive control
  V8_control: a throwaway copy with a dummy trainable score.w_p -> V8 FAILS (as it must, names ['score.w_p']). Real model -> V8 PASSES.
  Name check V8_q_names: the old '.q.' pattern matches exactly 12 trainable names, all in agent_decoder (sa.q / ca.q):
    agent_decoder.d.layers.{0,1,2}.sa.q.weight, .sa.q.bias, .ca.q.weight, .ca.q.bias  (3 layers x 4 = 12), nothing else.
  test_wiring_model.py 14/14 (logs/test_wiring_model_v33b.log).
- Gates (Navvrat): expert clean flag and loss C's bad set KEEP the v3.1 5-gate rule (hit, offroad, red == 1, stop, left_route);
  teachers alone use 6 gates (+ wrong way). 722 NAVSIM / 4,087 LEAD training experts are clean under 5 gates and fail wrong way:
  wrong-way-only check (blocker / return / oncoming) running before Part 4; Part 4 starts only if every case has a blocker.
  Part 5b note: report the blocked-or-stopped share separately for scenes where the expert crosses into the oncoming lane.
- Lane offset BUG FIX (Navvrat: keep |offset|): Run 3C's lane head ends in softplus (>= 0) but was trained on signed labels (left +),
  so it learns roughly max(offset, 0): right-side offsets read as on-lane. The fact loss now targets |label| (losses3c.facts).
  Test tests/test_lane_abs.py PASS (left +d and right -d: same loss for the same prediction, 0 loss and 0 gradient at |d|, prediction
  0 not a minimum for -d; d = 0.3, 0.7, 1.5). Held-out labels (Run 3B pack_v2, every labelled cell, part3_v33/lane/neg_share.py ->
  paddock-data/run3c/part3_v33/lane_neg_share.json): negative (right-side) share NAVSIM 50.7% of 11,813,864 cells, LEAD 54.4% of
  13,738,688; of cells beyond NAVSIM's 0.5 m limit, right-side NAVSIM 53.9%, LEAD 62.9%; expert rows negative NAVSIM 48.4%, LEAD 44.7%.
  Readers of the lane-offset fact: pose update facts_code clamp(pred / 2, max 1) of the >= 0 prediction (run3c_model.py:312); loss A
  |x| on both (losses3c.py:140); default pick pred <= 0.5 (train.py:157); data.py:121 |x|; teacher rebuild |x|. None expects a sign.
  Run 3B (read only): plain linear number head (run3b/v2/model/model2.py:234 numbers = Linear) + smooth L1 on the signed label
  (r3b/losses.py:123-125): signed output, signed label, NO mismatch. The softplus came with Run 3C's build.
- Teachers v3.3 (fork): data.py TEACH -> paddock-data/run3c/part3_v33/teachers/{ds}_dmin1.0.npz (same keys + score_v33). V16 PASS on
  them (test_wiring_data.py 6/6: V12, V13, V14, V16, V18, V19; logs/test_wiring_data_v33.log). V20-V23 4/4 on them
  (logs/test_v31_v33c.log). V17 14/14 file (synthetic inputs).

## 26 Nov 19:50 Navvrat's decisions after the v3.3 smoke run; Part 4 started
- aux_key_l1 (start condition failed: 5.58 -> 6.92, +24% in the v3.3 smoke run). Navvrat: start anyway. Reason (Navvrat): it is Run 3B's
  auxiliary loss, weight 0.1, 2.2% of the total, on a target that moves with the proposals (key agents' corners along the
  round-4 proposals; the default pick went 2.9 -> 10.7 m over the same steps), and it rose the same way in every earlier smoke
  run (v3.1 at 64 points, v3.2 at 32 points). Start condition NOT changed; this is a recorded exception for run3c_v33_main_26nov.
  Added to the report at step 2,000 and every pass: aux_key_l1 measured against the expert path's key agents (a fixed
  target), next to the current one.
- Wrong way: gate rule KEPT as is -- expert clean flag and loss C's bad set on the v3.1 5 gates (hit, off road, red == 1, stop,
  left route); teachers on 6 (+ wrong way). Reason (Navvrat): LEAD's wrong-way-only experts all come from TwoWays obstacle
  scenarios (the 1,263 "no blocker" cases with a slow cyclist ahead count as blocked); NAVSIM's no-blocker cases are mostly
  brief corner-cuts in junction turns (human driving). Data: wrong-way-only check, part3_v33/wrongway (NAVSIM 722, blocker
  310; LEAD 4,087, blocker 2,628), https://claude.ai/artifact/MJvuJVYpbt8hvwjdwgA8tS
- Read only, for the next run, not blocking: NAVSIM's own DDC sub-score for the 722 NAVSIM experts, and how often our
  wrong-way label and DDC disagree on the pool paths.
- Added to the step-2,000 report: the pick's stop share (< 3 m in 4 s) where the expert itself stops, next to where the
  expert moves; step time; projected finish date at the current GPU load.
- Part 4 started 26 Nov 19:50: run3c_v33_main_26nov (run4/run_part4.sh, 23,506 steps, S_4s 32, micro 16 x 4, weights at 0,
  2,000 and every 3,358 steps). Code unchanged since the v3.3 smoke run (latest code edit 16:51, smoke started 16:56).
- 26 Nov 20:10 Navvrat: micro-batch 32 x 2 accumulation instead of 16 x 4 (batch 64 unchanged). run3c_v33_main_26nov stopped at
  step 32 (log + step-0 weights kept). Restarted as run3c_v33_main_mb32_26nov (run4/run_part4_mb32.sh, --micro 32, all else the same).
  Earlier test (26 Nov, S_4s 64, 8 steps): micro 16 14.7 s/step 22.8 GB, micro 32 15.6 s/step 44.0 GB.

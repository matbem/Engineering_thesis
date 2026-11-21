# Plan: advisor's review points (2026-11-21)

Two points from the advisor's review of *Final results and experiments assessment*:

1. **x1, inference cold start:** the phase box plot (`Results_analysis/figures/24_x1_b1_cold_phases_box.png`)
   says **L2 (n=19)**, but the table and the ECDF on the same page say n = 20.
   **Goal: n = 20 in every x1 phase figure and table.**
2. **x7, resize controller vs fixed size** (the advisor called it "experiment 5", but he means the 3-vCPU point of
   the x7 comparison). The x7 conclusion depends on a **fixed 3-core Job (S3) that was only estimated**
   (`t10_x7_static_estimate.csv`: 364 s, 1067 core·s), never measured.
   **Goal: measure S3 and replace the estimate with data.**

Follow `docs/campaign-runbook.md` for every cluster session (dev-env, preflight, clean `git status`, `systemd-inhibit`).
Commit this plan before the first full run, because the gateway refuses a dirty tree.

---

## Part 1: x1, bring the L2 phase breakdown back to n = 20 (no new measurement)

### What happened (verified in the run data)

Run: `experiments/x1/results/x1-L2-L1-L3-b1-20261116-012515`

- `make_analysis.py` (`section_x1`, `OTHER_POD = -0.5`) drops every phase row whose `ready_to_response < -0.5 s`.
  Only **L2 rep 9** is dropped: `ready_to_response = -5.871`, `model_load_to_ready = 4.953`.
- `podevents.csv` shows that for this request Knative created **two pods of revision 00187, 78 ms apart**:
  - `...-nxdht`: created 1794789809.008. Its storage-initializer finished late (811.797) and it became Ready about 6 s after the response.
  - `...-tj9td`: created 1794789809.086, **Ready at 1794789811.831**.
- The request was received at `t_recv = 1794789811.892`, so **tj9td served it** (61 ms after it became Ready).
- `core.cold_pod()` picks the pod with the **earliest creation timestamp**, so it recorded `nxdht` in `samples.csv`.
  `phases.py serving_rows()` trusts the recorded pod (`if req.get("pod") in serving`), so the phases were computed
  for the wrong pod.

**Conclusion:** the measurement is valid. The 2.937 s latency is already one of the n = 20 points in the ECDF and
the table. Only the **pod attribution** is wrong. Fix the attribution and recompute; the cluster is not needed.

### Steps

1. **Fix `experiments/lib/phases.py` → `serving_rows()`.**
   - Check whether the recorded pod is plausible: it must have `ready <= t_recv + 0.5`.
   - If it is not, look at its **sibling pods** (same `owner` revision, `t_send - 1 <= created <= t_recv`, not in `used`).
     Choose the one with `ready <= t_recv + 0.5` and the **earliest `ready`**.
   - Print one line per reassignment (`reattributed L2 rep 9: nxdht -> tj9td (ready 0.061 s before response)`)
     and add a column `reattributed_from` to `phases.csv`.
   - Keep the existing shadow-pod (`role == candidate`) logic for x4 unchanged.
2. **Fix the source for future runs in `experiments/lib/core.py` → `cold_pod()`.**
   - Return the pod of the burst that was **Ready first**, by status condition / container `ready` time.
   - If none is Ready yet, fall back to the earliest created.
   - Update the docstring: the autoscaler can start 2 pods for one cold request, and the one Ready first serves it.
3. **Add a unit test in `tests/test_phases.py`**: two sibling pods, the recorded one Ready after `t_recv`, and the
   expected result is the sibling that was Ready first.
   Run `.venv/bin/pytest tests/test_phases.py`.
4. **Regenerate the phases:**
   `.venv/bin/python experiments/lib/phases.py experiments/x1/results/x1-L2-L1-L3-b1-20261116-012515`
   Check:
   - 20 `request` rows each for L1 and L2.
   - L2 rep 9: `pod = ...-tj9td`, `ready_to_response` about 0.06 s.
   - No row with `ready_to_response < -0.5`.
   - Also look at **L1 rep 0 (-0.237) and L1 rep 1 (-0.215)**. Check whether they have a sibling pod too, and report
     them either way. Small negative values can be event-timestamp jitter; a sibling pod is not.
5. **Update `Results_analysis/make_analysis.py`.**
   - Keep the `OTHER_POD` guard, but make it fail loudly instead of silently dropping rows: `raise` if any row is
     excluded, so an n < 20 can never reach a figure again.
   - Rerun `.venv/bin/python Results_analysis/make_analysis.py`.
   - Expect `t2_x1_b1_cold_phases_l2.csv` to show `n = 20` on all rows that are always resolved, and the
     `24_x1_b1_cold_phases_box.png` legend to show `L2 (n=20)`.
6. **Second issue to report, but don't fix silently.** Even at n = 20, some phases have fewer values because they
   are unresolved (`unresolved` column):
   - L2 `storage-initializer`: n = 15
   - L2 `model load → Ready`: n = 18

   In those rows `init_start == init_end` (same timestamp), so the phase time sits in the phase before it.
   The box plot legend shows the request count, not the count per box. Either:
   - (a) annotate the per-box n under the boxes, or
   - (b) add a figure caption saying that unresolved phases are merged into the preceding phase.

   Implement (a) in `phase_boxes()` and mention (b) in `results_analysis.template.md`.
7. **Update the text in `Results_analysis/results_analysis.template.md`** (x1 section) and regenerate.
   Add one sentence: *"In one L2 repetition the autoscaler started two pods for the same cold request; the request
   was served by the pod that became Ready first, and the phases are attributed to that pod."*
   This is a real platform behaviour worth one line in the thesis, not an error.
8. **Commit:** `git commit -m "x1: attribute cold request to the pod Ready first (L2 n=19 -> 20)"`.

### Acceptance

- [ ] `phases.csv`: 20 L1 + 20 L2 request rows, none excluded
- [ ] Box-plot legend `L1 (n=20)`, `L2 (n=20)`; per-box n shown where < 20
- [ ] L2 medians in `t2_x1_b1_cold_phases_l2.csv` change only slightly (one point added); report the before/after diff
- [ ] Table/ECDF numbers (`t1_x1_b1_latency.csv`) **unchanged** (they never excluded the point)
- [ ] tests pass

**Fallback (only if the reattribution turns out to be wrong):** run one replacement L2 repetition
(`experiments/x1/run.py --levels L2 --reps 1`) and merge it as rep 20, documented as a replacement.
This is weaker because it was measured in a different session.

---

## Part 2: x7, measure the fixed 3-core Job (S3)

### Current state

- Run: `experiments/x7/results/x7-20261116-022541`, conditions S2, Smax(4), C1, C2, 5 reps, interleaved per rep.
- Medians: S2 488 s / 958 core·s, Smax 301 s / 1168 core·s, C2 396 s / 1090 core·s.
- The S3 estimate (364 s, 1067 core·s) is computed in `section_x7` from the x5 throughput at 3 cores
  (12.12 img/s) plus the S2 overhead outside the training phase.
- x5 already measures 3 cores. Only the **end-to-end Job at fixed 3 cores** is missing.

### Design decision: rerun all five conditions in one session (recommended)

The new S3 numbers must be comparable with C2 and S2. Measuring S3 alone in a new session would mix two sessions
in one table, and the advisor would flag that. The full interleaved rerun takes about 2 h 50 min of Job time,
about 3 h 15 min with overhead. It produces a single, clean run directory.

| Option | Conditions | Job time | When |
|---|---|---|---|
| **A (recommended)** | `S2,S3,Smax,C1,C2` × 5, interleaved | ~3 h 15 min | default |
| B (short session) | `S2,S3,C2` × 5, interleaved; S2 and C2 are anchors | ~1 h 50 min | only if a 3 h slot is impossible |

For option B, accept the new run only if the anchor medians match the 2026-11-16 run:
S2 `job_s` within ±2 % of 488 s, and C2 within its old range of 390–410 s. In that case, add S3 to the old table
as "measured in a second session, anchored". Otherwise fall back to A.

### Steps

1. **`experiments/x7/run.py`**
   - `x7_conditions()`: add `"S3": (3, False)`.
   - Default `--conditions` becomes `S2,S3,Smax,C1,C2`.
   - Check that `set_cpu(3)` writes a valid request/limit (`3`, not `3.0`) and that the vresize label is `off` for S3.
   - Update the docstring.
2. **Dry run:** `.venv/bin/python experiments/x7/run.py --dry --conditions S3`.
   Check one row: `start_cores 3`, `resizes 0`, `final_cores 3`, `job_ok 1`, `cpu_timeline` shows `…s:3` only.
3. **Full run** (vresizer in `VRESIZE_MODE=step`, as before; the preflight and baseline handle the rest):
   `systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis .venv/bin/python experiments/x7/run.py`
   Look at `x7.csv` as it runs:
   - S3 rows have `resizes 0`.
   - C1/C2 rows have `resizes >= 1`.
   - Every row has `job_ok 1`.
4. **`Results_analysis/make_analysis.py`**
   - Point `RUN_X7` to the new run directory.
   - `section_x7`: condition order `S2, S3, Smax, C1, C2`.
   - Tests (Mann-Whitney U): add `("S3","S2")`, `("S3","C2")`, `("Smax","S3")`. Keep the existing pairs.
   - `t10_x7_static_estimate`: keep the estimate formula, but show it **next to** the measured S3
     (`S3 estimated` vs `S3 measured`, with % error). This checks whether the x5-based model predicts Job time,
     which is itself a result.
   - Resize-chain figures (`22_`, `23_`) are regenerated from the new run through `x7/resize_chain.py`.
     Check that the script accepts the new run directory and ignores S3 rows (no resizes).
5. **Update the text in `results_analysis.template.md`** (x7):
   - Replace the "My estimate is … I haven't measured it yet" paragraph with the measured comparison S3 vs C2
     (time and core·s, with p-values).
   - Rewrite the conclusion based on the measured outcome:
     - If S3 beats C2 on both time and core·s, the claim "a well-picked fixed size is at least as good" is supported.
     - If not, soften it. Example: S3 is cheaper but slower, so the controller is a reasonable choice when the
       right size is unknown.
6. **End of day:** `.venv/bin/python experiments/lib/capture.py --snapshot`.
   Commit: `results: x7 <run id>` (the gateway does this) + `analysis: x7 with measured S3`.

### Acceptance

- [ ] 25 rows in the new `x7.csv`, all `job_ok 1`; the S3 rows have `resizes 0`, `final_cores 3`
- [ ] Every condition has a spread under about 3 %, like the old run. Explain any outlier before using it.
- [ ] S2/Smax/C1/C2 medians within a few % of the 2026-11-16 run (report the diff; a larger shift means host drift)
- [ ] `t10_x7_conditions` has an S3 row; tests include S3 vs C2 and S3 vs S2
- [ ] Estimate vs measured S3 shown, with % error
- [ ] Text in the template no longer says "not measured"

---

## Report back

After each part, write a short summary into `thesis-logs/` (date-named) with:
- the numbers before and after
- the commits
- anything unexpected (other reattributed reps, drift in anchors)

# When should a robot buy one more observation?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show second-view` prints.

[Coumans, Heiden and Birchfield, Metamorphysics](https://arxiv.org/pdf/2612.29337#page=6) report that presenting an occluded grasp to a camera improved pose recovery in simulation. Here the robot can instead reserve a second calibrated depth view of the destination. We test whether a pre-motion decision predicts which trials benefit from the extra information.

This is a separate exploratory experiment specified on December 20, before any partial-depth or second-view rollouts. The primary [transfer study](PROTOCOL.md) had already started and the [real sensor check](../depth_audit/) was complete. Reuse the same eight tasks, RGB-only outcomes and first 32 iid27 layouts per task. No tuning from these trials.

## Conditions

For every eligible episode remove 80% of the visible destination depth in the main view, using the [partial loss procedure](PARTIAL.md). Use scattered removal for even indices and one-sided removal for odd indices, 16 of each per task. The patterns therefore have equal weight. They share layouts with the severity study. The seven eligible tasks give 224 trials. Keep the exempt basket's 32 trials as a separate control.

Run four planner arms with identical settings and the following placement estimates.

* **P** uses the original measured points.
* **C** uses the horizontal-plane projection in the partial loss study.
* **Q** augments the measurement once. Just after the first lift, render a parallel camera displaced 70 mm along the original camera's horizontal axis. Use identical intrinsics and the calibrated relative pose. Project this depth into the original image with a nearest-surface z-buffer, fill missing pixels only and reuse the RGB detector's destination mask. Do not change the collision model or the grip. Count actual acquisitions and time them.
* **S** follows Q, but also removes the same fraction of visible destination pixels from the additional camera, using the same pattern and side. Occlusion and discretization can still change which parts are visible.

Q is deliberately favorable. The second sensor can see through a failure of the first. S tests sensitivity to shared faults. Neither simulates a physical camera motion, time to move a sensor, calibration drift or all real material effects. Only the fault injector uses the true mask. Neither the controller nor the rule may use simulator poses, the corruption label, task ID or outcomes.

## Decision before motion

Use the first-frame checks from P. If the language plan or pregrasp fails, or no destination center is measured, select the RGB policy. Otherwise compute the distance between the raw horizontal destination estimate and the projected center in C using only first-view pixels from P. Reserve the additional view if the distance is at least 15 mm. Use zero displacement when projection is unavailable. The 15 mm operating point is fixed for this study. Charge one reserved observation even if the plan fails before the first lift. Retain all failures. No additional view may be used on a second move.

Replay the paired outcomes for the following policies. Keep the RGB fallback identical in every case.

1. Never reserve a view.
2. Always reserve a view for the remaining planner requests.
3. Reserve only above the fixed displacement threshold.
4. Assign the same number of reservations uniformly within each task, among the same planner requests. Compute the exact expectation using the within-task reservation fraction multiplied by the total paired gain of Q over P.
5. Use the same displacement rule but substitute the plane estimate C for the camera. This tests whether an extra view is worthwhile when a geometric correction is available.

Repeat the comparisons with S. Report the number of reserves, actual acquisitions, rescues and losses versus no look, expected gain versus random assignment, absolute successes, the difference from the geometric correction and the standalone outcomes. Give descriptive paired 95% intervals using 10,000 task-stratified layout resamples with seed zero. Recompute the matched random baseline inside each draw. The first-frame decision is evaluated by replaying independently executed arms on matched resets. This does not establish closed-loop hardware performance or the value of physically moving a gripped part.

## Sensitivity to shared faults

We added this exploratory calculation on December 21, after the shared-fault run and two partial-depth arms were available but before comparing Q, S, P and C together. The reservation threshold and decisions above stay fixed.

Imagine that exactly k of the R reserved episodes have the same kind of depth failure in both cameras. What can the extra view add beyond using the projected center on the reserved trials? For each reservation take the measured difference S minus Q. Start with the total gain of Q over C. Add the k smallest differences for the minimum possible gain, or the k largest for the maximum. Both extremes are attainable by assigning the shared fault to the corresponding trials. The uniform assignment mean instead adds k/R times the sum of the differences. Count reservations even when a failed pickup prevents acquisition. A run with zero reservations has zero incremental benefit.

Report the endpoints and the quarter, half and three-quarter allocations rounded to the nearest integer. This sensitivity calculation reuses paired execution outcomes. Its range describes which layouts might share a fault. It is neither a sampling interval nor a claim about what a real second camera will observe. Execution variation between arms also enters the differences.

## Reproduction

From a [pinned lab checkout](../../docs/yilab.md), use `python -m experiments.transfer.view_config --out "$base/views"`. Run each emitted configuration once with `RUNS_DIR="$base/views" scripts/gpu0.sh eval --config "$base/views/configs/$name.json"`. The raw control stores the distance between measured and projected centers in its pre-motion sensor features. The decision code uses the number of usable points instead of a simulator pose to decide if a center could be measured. At least five are needed by the localizer.

```bash
snapshot=$(python scripts/snapshot.py fetch iros27/views iros27/transfer/t5_vla) || exit 1
python -m experiments.transfer.views --raw "$snapshot/iros27"
python -m experiments.transfer.views --check
```

Acquisition time includes rendering, sensor corruption if applicable and depth reprojection. It excludes camera motion because the auxiliary camera has a fixed pose. A reservation without an acquisition remains part of the budget.

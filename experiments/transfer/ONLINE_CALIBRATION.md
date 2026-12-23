# Do eight earlier outcomes help during execution?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show online-calibration` prints.

We chose this follow-up on December 21 after inspecting the paired replay on iid27. The original eight-probe rule gained 14 successes over G on 256 noisy trials. Ten came from eggplant on plate. A fixed choice per request after the geometry gate, even with hindsight, would have trailed the calibrated rule by four. The new experiment asks whether the result holds when the selected controller actually runs. It is separate from the [original four tests](PROTOCOL.md). We specified this document before collecting any iid33 trials.

## Comparison

Use the same eight unfamiliar requests with 32 new iid33 layouts per request. Retain the original training runs and the first eight earlier iid18 RGB policy outcomes per normalized instruction. Do not use any iid27 or iid33 outcome to update the policy probabilities or the model weights. No other calibration budget is tested. Comparing the two rules using labels controls for the cost of obtaining those labels.

* **G** is the original frozen guard, using no calibration records.
* **B** first requires a feasible request, a successful pregrasp plan and 30% valid destination depth to consider planning. Otherwise the policy acts. After this gate, use the policy when the smoothed success frequency from the earlier eight trials exceeds one half. This fixes one choice per request wherever planning remains eligible. The rule was chosen after seeing that one request dominated the gain in paired replay.
* **C** uses the identical gate and earlier trials. Here the policy acts if its smoothed frequency exceeds the learned planner probability for this particular layout. This is the [calibrated rule](CALIBRATION.md). B and C both use (successes + 1) / 10. The planner wins ties.

For unrecognized instructions B and C would use G. Check that all study requests have calibration records. Use harsh depth, unaffected RGB, the existing horizons, 0.75 s planning, the screw precheck, the same step-20,000 VP-VLA model, action stride and detector period 1, and four workers. Commit to one controller before motion. When the RGB policy is chosen, let it start with the full request and no planner handoff. Disable escalation and mid-episode routing. Use one pinned source revision and the historical software profile throughout. Log decisions, controller outcomes, timing and run fingerprints. Never substitute a standalone success label.

Run in three index blocks [0,11), [11,22), [22,32). Rotate arm order G C B, C B G, B G C across blocks to distribute launch order. Keep all terminal failures and resume only missing IDs. Check recorded initial layouts, instructions and the model inputs across arms. If the study cannot be completed, report availability and draw no formal conclusion.

## Analysis

On each of the 256 task and index pairs, compare C with G and C with B. These are the two planned comparisons in this follow-up. Use exact two-sided paired sign flips and Holm at 0.05 for these two tests, requiring a positive observed gap for an improvement. Report unadjusted 95% paired percentile intervals from 10,000 resamples within tasks, seed 0. Give absolute successes, switches, paired rescues and losses, per-request results and the range of differences after omitting any single request. Count outcome disagreements separately for pairs where the controllers made the same and different choices. These last counts describe independently executed runs. Variation can arise from perception, simulator execution or scheduling.

Report mean and median episode wall time per arm. Shared GPU scheduling and four simultaneous workers make these descriptive timing measurements. This study can speak to adapting an existing system to recurring requests. It cannot test a new population of tasks or a physical robot.

## Reproduction

From a clean [pinned worktree](../../docs/yilab.md), set `DATA` to the personal lab data directory and `RUNS_DIR` to a separate study folder below it. Use the original environment. The preparation command verifies the original training data and produces immutable selector and run files. This example lists jobs in their execution order.

```bash
export RUNS_DIR="$DATA/iros27/calibration"
python -m experiments.transfer.online_setup --data "$DATA" --out "$RUNS_DIR" || exit 1
for arm in probe_0_guard probe_0_scene probe_0_request \
           probe_1_scene probe_1_request probe_1_guard \
           probe_2_request probe_2_guard probe_2_scene
do
    scripts/gpu0.sh eval --config "$RUNS_DIR/configs/$arm.json" || exit 1
done
```

The exporter uses the verified transfer export for the original guard, checkpoint fingerprints and earlier RGB probes. It recomputes each routing decision from the corresponding controller log before projecting to the compact results.

```bash
snapshot=$(python scripts/snapshot.py fetch iros27/calibration) || exit 1
python -m experiments.transfer.online_calibration --raw "$snapshot/iros27/calibration"
python -m experiments.transfer.online_calibration --check
```

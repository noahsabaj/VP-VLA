# Is depth missing, or is the remaining depth misleading?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show partial-depth` prints.

On the historical iid18 test, 146 of 384 trials were assigned a complete depth hole over the destination by the simulator. The remaining trials form a mixture of exempt baskets and unassigned episodes. The existing threshold of less than 30% valid depth inside the detected destination identified all 146 assignments, with no false alarms in 238 other trials. A detector that easily sees a complete hole might still miss biased geometry. The original first-frame sensor intervention used the simulated destination actor, even when the planner predicted several moves.

This exploratory protocol was written on December 20, after inspecting iid18 and beginning the iid27 transfer study, before running any partial masks. It leaves the [primary tests](PROTOCOL.md) and their fixed decision rules unchanged. Do not tune on these new outcomes.

## Intervention and controls

Use the same eight tasks, 32 iid27 indices per task, planner, maximum trajectory lengths and camera settings as the transfer study. Compare all four planner conditions on **the same 224 eligible layouts**. The static carrot basket is exempt, providing 32 additional negative controls per run. Keep failures in the denominator. Reuse the original RGB policy outcome on each matching layout only for offline comparisons. No learned model is retrained.

Mask 80% of visible pixels belonging to the simulator's destination actor in every eligible episode. Use the same fraction and rounding in both interventions. Scattered removal uses a seeded permutation. Contiguous removal takes pixels from the left or right edge in image-column order, choosing the side once per episode by a seeded draw. Ties are resolved by row. Update the target silhouette at the current frame and keep the same rule for every view. Use the existing depth stream independently of these draws. The resulting percentages inside the *estimated* destination mask can differ from the intervention fraction. The planner sees the degraded depth. Only the simulation fault injector and the evaluation audit have access to the true mask and location.

Run both patterns with the original localization and with the following correction. On the detected destination with at least five measured points, at least 10% valid depth and at least one missing depth pixel, estimate a horizontal plane at the median height of the measured points in robot coordinates. Intersect the rays of the eroded RGB mask with that plane. Replace the estimated horizontal center with the coordinate medians of the intersections. Preserve the original height, obstacle cloud, source localization and path planner. Leave the original estimate in place when the projection fails. The correction sees neither the fault type nor the assignment. It assumes a roughly horizontal destination.

## Analysis

Compare the following paired differences in task success with task-stratified percentile intervals using 10,000 draws and seed 0.

1. Original scattered minus original contiguous. Does pattern matter with the same amount of depth loss?
2. Corrected contiguous minus original contiguous. Can geometry repair recover lost successes?
3. Corrected scattered minus original scattered. Does the correction hurt the easier case?
4. Difference of the latter two effects on each layout. A positive interaction means more benefit under contiguous removal.

Report controller success rates and rescues and losses, the measured fraction of valid depth inside the detected mask, and first-view horizontal destination errors on trials where both original conditions and both corrections returned a center. Log the error count separately. Estimate errors using the first simulator goal only, which can differ from the language model's intended first move. Compare against the frozen controller choices A, F and G using the original localization with the paired RGB outcomes. A practical question is whether a robot should try to recover its target estimate before delegating a partially observed destination.

Repeat at 50% loss as a secondary check of sensitivity to the fixed 30% validity threshold. Treat the two severities as repeated measurements on the same layouts. Report each separately, including available results if collection is interrupted. The interventions isolate two synthetic spatial patterns. They cannot estimate failure prevalence or hardware safety.

## Reproduction

In a [pinned lab checkout](../../docs/yilab.md), run `python -m experiments.transfer.partial_config --out "$base/partial"` with `base` set to the study directory. Use `scripts/gpu0.sh eval --config` with each of the eight files in the printed order and set `RUNS_DIR="$base/partial"`. After simulation, collect the study outcomes and the independently measured RGB trials.

```bash
snapshot=$(python scripts/snapshot.py fetch iros27/partial iros27/transfer/t5_vla iros27/transfer/models) || exit 1
python -m experiments.transfer.partial --raw "$snapshot/iros27"
python -m experiments.transfer.partial --check
```

The export verifies measured layouts and instructions, matching model files, dose, condition, version and completeness. It also checks each compact replay against the deployed routing implementation. The first-frame localization error uses simulator coordinates only for evaluation. The summary counts how often all four initial masks have exactly the same number of visible and removed actor pixels.

## Results

The [paired trial table](diagnostics/partial/trials.csv) contains 2,048 planner executions across two severities, two patterns and two localization methods. Each condition has 224 eligible trials and 32 exempt controls. The RGB policy outcome is reused at the same task and index. The [summary](diagnostics/partial/summary.json) gives the individual tasks, assignment checks and intervals.

| Fraction removed | Pattern | Median center error, raw / repaired | Solved, raw / repaired | Improved / lost | Solved by G on raw observations |
| --- | --- | ---: | ---: | ---: | ---: |
| 80% | Scattered | 3.88 / 4.16 mm | 173 / 177 | 5 / 1 | 59 |
| 80% | One side | 39.86 / 7.34 mm | 159 / 175 | 20 / 4 | 59 |
| 50% | Scattered | 3.61 / 4.18 mm | 174 / 176 | 3 / 1 | 175 |
| 50% | One side | 25.23 / 4.17 mm | 175 / 177 | 5 / 3 | 176 |

At 80% loss the one-sided correction effect exceeds the scattered effect by 5.36 percentage points [0.89, 9.82]. At 50% it differs by 0.00 points [−3.13, 3.13]. This is a useful instance where a change of 21 mm in median localization error accompanies only two extra successes. The learned task-free selector delegates all 224 trials under either pattern at both severities, solving 59. The guard G changes sharply when measured availability crosses the fixed cutoff. At 50% loss it switches on just two trials per pattern.

An additional check after measurement restricted each severity to the layouts where the actor's visible and removed pixel counts matched across all four runs. Counts could differ by at most three pixels across resets. Among the 182 exact matches at 80% loss, one-sided projection improves successes from 136 to 148. Among 189 at 50% it changes 149 to 150. These checks do not replace the full comparisons.

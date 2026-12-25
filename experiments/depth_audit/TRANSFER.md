# Does the plane repair survive wrong depth returns?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show measured-depth` prints.

This exploratory simulation stress test was specified on December 21 after the ClearGrasp availability audit, the iid27 transfer study, the 80% partial-depth and second-view results. The 50% runs and the separate iid33 execution study are under way. We have inspected the paired recordings for the [camera audit](README.md). We have not yet applied their error patterns in simulation. This study leaves the original tests and the iid33 protocol unchanged.

## Inputs and assignment

Use the 113 real test views in the pinned [ClearGrasp evaluation archive](https://sites.google.com/view/cleargrasp/real-world-dataset). The foreground mask, transparent depth and paired opaque reference use the same channel definitions and strict 0.001 to 2 m validity bounds as in [the camera audit](PROTOCOL.md). A view may contain multiple objects. Each foreground pixel carries one of three states.

* A missing raw return removes the simulated depth.
* A valid raw and valid reference pair supplies its signed axial discrepancy in meters, transparent minus opaque.
* A valid raw return with unavailable reference retains the simulated depth. This is an optimistic imputation of zero discrepancy. Record its frequency separately.

Use all eight unfamiliar requests on fresh iid34 layouts numbered 0 through 15, unchanged RGB, clean simulated depth before the intervention, the same checkpoint and planner settings as the primary transfer study, and a single pinned revision. The fixed basket's 16 episodes are exempt. Pair the other 112 task and index keys in sorted order with the first 112 test frames from a seed-zero NumPy default generator permutation of the sorted camera and frame identifiers, without replacement. Fix this mapping for all arms and all observations in an episode. No template is selected by its success or failure.

## Transferring a pattern

Within each camera's foreground region, preserve vertical rank by the cumulative count of foreground pixels in image rows. For each row in the current simulator destination silhouette, map its midpoint in cumulative area to a reference row. Map each foreground pixel's horizontal rank within that row to the same quantile of reference foreground pixels in left-to-right order. Use integer midpoint ranks, never interpolate across missing returns. Re-evaluate the destination silhouette as the scene changes.

In **gaps** trials apply the mapped missingness alone. In **signed** trials additionally add the mapped discrepancy to the otherwise clean destination depth. If the sum would lie outside the valid depth interval, mark that pixel missing in both conditions so the intervention preserves the same support for an identical input. Never turn an invalid simulated return into a measurement. Do not alter RGB, the source object or the rest of the scene. Only the fault injector has access to the actor mask. The localization code uses the normal detected RGB mask.

These are measurements transplanted onto new objects. The mapping changes metric scale and distorts gaps, particularly for masks containing multiple objects. A large discrepancy can include reference misregistration or a background return. The intervention does not simulate refraction, realistic material-specific visibility or repeatable views of a real transparent goal. It can test sensitivity to measured error patterns. It cannot estimate performance on the real cameras.

## Execution and analysis

Run the unmodified and plane-corrected planner in each condition and a separate RGB policy on each layout. That makes five independent executions per layout, in order gaps raw, signed plane, RGB, signed raw and gaps plane. Keep all failures. Compare the two planner outcomes under each fault and the change in the value of correction across faults. Report paired rescues and losses, counts of attempted repairs, observed depth validity and median first-view horizontal target error on common measurable cases. Give the number measured. Report masked and unresolved counts, the number of first views with identical mask counts across resets and the exempt task results. Group by source camera for descriptive sensitivity only.

Use the matched RGB outcomes to measure the original guard G on the raw planner inputs and an alternative after repair. This alternative selects the plane-enabled planner when the language plan and pregrasp succeed and either the valid-depth fraction reaches 30% or the horizontal projection returns a center. Otherwise it uses the RGB policy. It has no access to camera identity, pattern assignment or true target position. These two comparisons are offline replays, with neither handoff nor refitting. Show both standalone controllers.

Report percentage point differences on all 112 eligible trials, with paired percentile intervals from 10,000 resamples within task and seed zero. Use each matched task and layout once within a contrast. All comparisons are descriptive. The same recordings are used under the two interventions. Neither those contrasts nor the simulator repeats establish independence between the source camera views.

## Reproduction

Prepare one local pattern archive from the [official evaluation tar](README.md#reproduce-the-counts). The extractor checks the source digest and compares each selected foreground to the archived pixel counts. Keep the pattern file outside Git. The public source provides the deterministic pairing and the extractor.

```bash
OPENCV_IO_ENABLE_OPENEXR=1 python -m experiments.depth_audit.patterns \
    --archive output/cleargrasp/evaluation.tar --out output/cleargrasp/patterns.npz
```

Place the resulting file in a private study directory on the lab. Provide the same path to all workers and use the original profile in a [pinned checkout](../../docs/yilab.md).

```bash
export RUNS_DIR="$DATA/iros27/sensor"
export VPVLA_DEPTH_BANK="$RUNS_DIR/patterns.npz"
python -m experiments.depth_audit.patterns --data "$DATA" --out "$RUNS_DIR" || exit 1
for arm in gaps_raw signed_plane rgb signed_raw gaps_plane
do
    scripts/gpu0.sh eval --config "$RUNS_DIR/configs/sensor_$arm.json" || exit 1
done
```

The gap and signed treatments use exactly the same row and column assignments. Unit tests include the identity transform, the effects of invalid references and edge values, and a planner-level check that leaves RGB, non-target depth and the unmodified input frame intact.

After completion, use `python scripts/snapshot.py fetch iros27/sensor` to collect summaries. Run `python -m experiments.depth_audit.transfer --raw "$snapshot/iros27/sensor"` and `python -m experiments.depth_audit.transfer --check`. The compact rows contain episode keys, camera frame identifiers, counts and controller measurements. The pattern archive and images remain separate.

## What happened on the new layouts?

The [compact records](stress/trials.csv) include all 512 planner episodes. Each set of four rows for a task and layout shares the same independent RGB result, giving 128 RGB rollouts and 640 executed episodes in total. We verified identical initial geometry and prompts. The source frames include 90 D415 and 22 D435 masks. The [input records](stress/sources.json) identify the source archive, the transferred patterns, all five runtime manifests and model inputs. Every planner run solved all 16 exempt layouts. The policy solved eight. The comparison below keeps these controls separate.

| Intervention | RGB | Raw plan | Plane plan | Original guard | Guard after repair | Median error, raw / plane |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaps only | 31 | 89 | 91 | 77 | 89 | 12.7 / 5.3 mm |
| Gaps and signed errors | 31 | 86 | 90 | 74 | 88 | 17.6 / 6.7 mm |

Each count is out of 112 matched layouts. Projection ran on 108 trials in each condition. Measured depth availability in the detector masks averaged 40.7% in both. All four arms measured every initial center. The first-frame counts of visible and removed pixels agreed exactly on 91 layouts. The [summary](stress/summary.json) includes the counts of measured and unresolved foreground pixels, camera and task breakdowns, and all interactions.

Projection on the signed condition rescued four failures and lost no successes, a 3.57 percentage point change with paired percentile interval [0.89, 7.14]. With only four discordant pairs the two-sided exact paired probability is 0.125. Bootstrap resampling of the observed pairs cannot generate an unseen reversal, so the positive lower endpoint alone is weak evidence. With gaps alone, four wins and two losses gave a 1.79-point change [−2.68, 6.25]. The difference between these gains is 1.79 points [−2.68, 7.14]. Neither comparison establishes that the correction works better with one fault type.

### Was the center estimate responsible for the full routing gain?

After seeing the results, we separated changes in which controller acts from changes in how it acts. Keep the repaired rule's decisions but substitute the raw planner's measured outcome when planning. The original guard delegates 30 cases in each condition. The repaired rule delegates five. In both conditions this decision change alone adds ten successes. The improved center accounts for a further two with gaps alone or four with signed errors. In the signed condition the intermediate counts are 74, 84 and 88. The always-repaired planner still reaches 90.

For a second descriptive check, apply the original feasibility and pregrasp tests with the 10% minimum already used by projection. This gives identical choices to the repaired rule on these layouts in both conditions. This explains why simply switching less often captures much of the improvement. It does not establish a reliable coverage threshold for hardware. Every measurement here depends on the prescribed transfer of foreground errors and an optimistic imputation when the reference is absent.

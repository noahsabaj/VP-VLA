# Selecting a controller on new layouts

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show transfer` prints.

We specified [four comparisons](../../../experiments/transfer/PROTOCOL.md) after the earlier studies and before collecting iid27. They use the same models and task families with new layouts. Each row of the table below compares controllers on identical starting layouts. The two standard suites share layouts across wordings, and each suite reuses one RGB outcome per layout across depth conditions.

## Successful episodes

| Suite | Depth | Trials | Planner | RGB | A | F | L | G | Either |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | Clean | 128 | 111 | 96 | 112 | 112 | 112 | 112 | 122 |
| Standard | Noisy | 128 | 70 | 96 | 96 | 81 | 96 | 96 | 111 |
| Reworded | Clean | 128 | 108 | 96 | 110 | 110 | 110 | 110 | 121 |
| Reworded | Noisy | 128 | 70 | 96 | 95 | 81 | 81 | 89 | 110 |
| Unfamiliar | Clean | 256 | 206 | 77 | 207 | 207 | 207 | 207 | 208 |
| Unfamiliar | Noisy | 256 | 125 | 77 | 85 | 128 | 128 | 128 | 155 |
| Unfamiliar | Missing | 256 | 105 | 77 | 140 | 140 | 140 | 140 | 141 |

A compares learned estimates without task indicators. F plans when the language plan and pregrasp are feasible and at least 30% of destination depth is valid. L uses A for an exact normalized training request and F otherwise. G also admits a frequent single move with a unique detected object and destination. Either is the union of two measured outcomes and requires hindsight.

## Four planned comparisons

| Contrast | Absolute gain (percentage points) | Paired 95% interval | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| Unfamiliar noisy, G vs A | 16.80 | 10.16 to 23.44 | 0.0000281 |
| Standard noisy, G vs F | 11.72 | 2.34 to 21.88 | 0.0430 |
| Reworded noisy, G vs L | 6.25 | 2.34 to 10.94 | 0.0430 |
| Unfamiliar missing, G vs planner | 13.67 | 10.16 to 17.19 | 0.00000000221 |

All four signs are positive after the planned correction. The bootstrap intervals are unadjusted. We group the four standard tasks by index, yielding 32 units for each standard and reworded comparison. Each unfamiliar task draws its own layouts. The exact sign-flip tests and [full results](summary.json) also report changes against both standalone controllers.

The choice of baseline matters. On noisy unfamiliar requests, G gains 43 over A but only three over always planning. On noisy reworded trials the move test applies to just the 32 eggplant layouts, which supply all eight gains over L. G solves seven fewer episodes than the RGB policy. With missing depth, one simple [availability threshold](../../../experiments/transfer/diagnostics/) reaches 139 of G's 140 successes by count.

## Actual execution and diagnostic controls

On the first 16 unfamiliar layouts per task in harsh noise, all 128 online G choices match paired replay. Only four select the RGB policy. Both solve 66 of 128, with one win and one loss relative to each other. With per-move rerouting and escalation, atomic prompts solve 75 compared with 70 for whole-episode prompts. Ten trials improve and five regress. The 3.91-point gap has a paired interval of −1.56 to 9.38. We verified all 65 atomic and 63 full-instruction activations. The comparison changes language context for the policy and its visual tracker.

The [repeat control](../../../experiments/transfer/REPEAT_WORDS.md) addresses an apparent tie of 96/128 under both standard and reworded RGB requests. Across two passes the outcomes disagree on 13.28% of cross-wording pairs versus 7.42% of same-wording pairs. The difference is 5.86 points [2.34, 9.77]. Differences can arise anywhere in the pipeline.

Using [eight earlier labeled RGB trials per request](../../../experiments/transfer/CALIBRATION.md) raises the noisy unfamiliar result from 128 to 142. Ten net gains come from eggplant on plate. Reallocating the same 65 extra switches uniformly within each request among eligible trials yields 131.18 successes in expectation. The best single choice for each request after forced deferrals, even in hindsight, would solve 138. The gain over that benchmark is four successes. This is adaptation to repeated requests, and this comparison is exploratory.

## Reproduce

Use the repository root and the CPU dependencies in CI.

```bash
python -m experiments.transfer.score paper/data/transfer --check
python -m experiments.transfer.calibration paper/data/transfer --check
python -m experiments.transfer.depth_check --fresh paper/data/transfer
python -m experiments.transfer.repeat_words --check
```

[First looks](first_look.csv), [paired trials](paired.csv), [executed decisions](online.csv), [guard parameters](guarded.json) and [fingerprints](provenance.json) permit scoring without model weights. The [calibration file](calibration.json) includes the earlier binary policy outcomes. To regenerate from an authorized [snapshot](../../../docs/yilab.md), use `python -m experiments.transfer.export "$snapshot/iros27/transfer" --out paper/data/transfer` and `python -m experiments.transfer.calibration paper/data/transfer --paper-runs "$archive/paper_runs"`. Keep the iid27 and historical sources separate.

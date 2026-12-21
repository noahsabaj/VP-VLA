# Is one depth threshold sufficient?

This is an exploratory check motivated by the original missing-depth result. Switch to the RGB policy if the estimated destination has less than 30% valid depth. As in the original feature extractor, a missing measurement is coded as zero. Read no language gate, model score or planner feasibility flag for this decision. The threshold was already used in the depth-completion protocol. We added this comparison after seeing the original results and the first iid27 planner cell. It is outside the four planned tests.

## Historical paired replay

| Suite and condition | Trials | Plan | One threshold | Learned | Different choices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard, clean | 400 | 351 | 351 | 377 | 99 |
| Standard, noisy | 400 | 197 | 198 | 330 | 320 |
| Standard, missing | 400 | 211 | 318 | 343 | 99 |
| Unfamiliar, clean | 384 | 308 | 308 | 311 | 3 |
| Unfamiliar, noisy | 384 | 200 | 200 | 126 | 340 |
| Unfamiliar, missing | 384 | 193 | 233 | 234 | 1 |

Controller columns count successes. The last column compares the threshold and learned choices. The earlier selector uses task intercepts for the standard tasks and omits them for unfamiliar tasks. Both policies and the simulator rollouts are fixed. These comparisons cannot isolate the causal effect of including task features.

In the last row the simulator assigned a hole on 146 trials. The threshold picked all 146 and no others. The planner completed one of those 146. The policy completed 41, all on layouts where planning failed. The learned router switched once more on an intact trial and rescued it. That explains the difference between 40 and 41 net successes. On the other 238 trials planner-only success changed in 16 cases compared with a separately executed clean run. Identical layout indices cannot ensure identical execution.

## Reproduction

Run `python -m experiments.transfer.depth_check` to refit the original predictors, reconstruct the seeded assignments and verify [these counts](depth_historical.json). The paired intervals resample standard layout indices and stratify unfamiliar trials by task. With access to the original raw folders, add `--raw "$SNAPSHOT"` to verify each assignment, observed validity fraction and planner outcome against the trial logs. The historical [training and evaluation rows](../../../paper/data/routing/) carry the same zero coding for missing features.

For the new layouts, add `--fresh paper/data/transfer` and use the matching transfer folder with `--raw` during export. The new learned comparator A uses one task-free model throughout. The [partial-depth protocol](../PARTIAL.md) asks a separate question about the spatial distribution of missing pixels.

## Sensitivity to fault frequency

The mask generator uses probability 0.5 on the seven eligible unfamiliar tasks. The observed draw rate can change between layout sets. We saw a difference after the new missing-depth planner run finished. As a descriptive check, give the assigned and unassigned groups equal weight inside each eligible task and give the eight tasks equal weight. Keep all of the basket task's weight on its unassigned group. This estimates the rate at the intended mixture while conditioning on the sampled groups. It does not remove differences in layouts or execution, and it leaves the planned tests on the original trial counts unchanged. The camera condition applies to the planner only. We reuse the same RGB outcome in all paired comparisons.

## Changes under rewording

The fresh T1 and T2 runs use the same layout indices and different instructions. The exporter checks initial geometry and verifies the exact synonym prompt used on each T2 episode. After seeing identical overall success rates for these two RGB evaluations we added a descriptive comparison of their joint outcomes.

In the transfer summary, `word_pairs` gives the two directions of change, successes shared by both prompts and failures shared by both. Gains and losses use T1 as the reference. Intervals resample the 32 layout indices across the four tasks. These pairs show that the same average can hide different outcomes. Without repeated runs of each prompt on these same layouts we cannot assign all the differences to language.

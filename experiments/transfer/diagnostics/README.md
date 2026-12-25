# Is one depth threshold sufficient?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show depth-threshold` prints.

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

In the transfer summary, `word_pairs` gives the two directions of change, successes shared by both prompts and failures shared by both. Gains and losses use T1 as the reference. Intervals resample the 32 layout indices across the four tasks. These pairs show that the same average can hide different outcomes. The initial pairs alone cannot separate wording from execution variability.

The [repetition study](../REPEAT_WORDS.md) now includes two executions per wording. The repeat rates are 97/128 standard and 94/128 reworded after an initial 96/128 on each. The four cross-wording comparisons average 13.28% disagreement versus 7.42% for same-wording reruns. The paired difference is 5.86 percentage points [2.34, 9.77], conditional on these four tasks and their shared deployment stack. See [all repeat outcomes](rewording/trials.csv).

## Time and observed failure stages

The [execution table](execution/calls.csv) contains all 2,176 executed iid27 episodes. It counts each measured RGB trial once even if the same outcome enters several depth comparisons. The [summary](execution/summary.json) links the diagnostic fields to actual simulator success. Reproduce it with `python -m experiments.transfer.profile --check`. Use `--raw "$snapshot/iros27/transfer"` to regenerate it from the same verified logs as the transfer study.

| Run | Mean episode, s | SAM, s | Language, s | Action model, s |
| --- | ---: | ---: | ---: | ---: |
| Standard RGB | 98.31 | 58.79 | 14.46 | 19.32 |
| Reworded RGB | 99.67 | 57.37 | 17.41 | 19.14 |
| Unfamiliar RGB | 121.69 | 66.71 | 24.41 | 22.96 |
| Standard clean planner | 6.66 | 1.26 | 2.81 | 0 |
| Unfamiliar noisy planner | 8.57 | 1.10 | 3.27 | 0 |
| Unfamiliar missing-depth planner | 7.31 | 1.23 | 3.53 | 0 |
| Unfamiliar noisy guard, first 16 per task | 10.99 | 2.02 | 3.99 | 0.42 |

Service columns show mean total client round-trip time per episode. They include queueing from four concurrent workers, exclude service startup and leave simulation and other controller work outside these columns. On standard RGB runs the 15,360 control steps generated 15,360 segmentation calls, 15,360 action calls and 599 language calls. Average latency was 490, 161 and 3,089 ms per call respectively. Caching a stable mask could save substantial time, but stale masks can change actions. See the [held-out timing study](../../paper/SPEED.md) before changing refresh rates.

Of the 32 failures of the RGB policy on the four standard tasks, 19 involve stacking. The simulator reports a grasp of the correct object at least once in 16 of those 19. These recordings make release, transport and alignment useful places to inspect. They cannot determine the cause of every failed placement.

On the unfamiliar planner, 129 of 151 failures in the missing condition explicitly report a missing destination. With noise, 47 of 131 failures report a missed grasp, 24 report an unsuccessful pregrasp plan and 54 report no controller error. A recorded error is not a task label. There are also 18 successes with a recorded diagnostic across all 13 arms. The simulator goal predicate decides the result in every case.

In the online G check 124 of 128 episodes ran the planner. The choice agreement with replay therefore covers only four actual policy starts. This limits conclusions about the effect of switching.

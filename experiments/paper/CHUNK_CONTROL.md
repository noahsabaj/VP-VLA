# Does the robot stop before a predicted release?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show chunk-control` and `scripts/evidence.py --show chunk-confirmation` print.

This is a diagnostic follow-up to the [fixed timing grid](SPEED.md), designed on December 21 before collecting iid35. On iid16 the original policy solved 54 of 64 trials. With two commands per request and a segmentation refresh period of two policy queries it solved 14, although the simulator logged a grasp on 56. Three and four commands per request each solved 45 with their corresponding refresh settings. Changing stride also disables the default cross-query temporal averaging. The original grid cannot identify which change matters.

## Controls

Use eight new iid35 indices for each of four standard tasks, the frozen step-20,000 policy, four workers, the original language tracker and 120 simulation steps. All seven runs use the same pinned revision. Keep sensor noise off. Refresh the segmentation on every new policy call except in the explicit two-query control. Re-query immediately after a commanded gripper transition as usual. Retain all trials. The order below is fixed.

| Arm | Commands per call | SAM period in calls | Combination of predictions |
| --- | ---: | ---: | --- |
| two_direct | 2 | 1 | Most recent chunk only |
| two_gripper | 2 | 1 | Combine the gripper channel only |
| one_direct | 1 | 1 | Most recent chunk only |
| two_aligned | 2 | 1 | Combine all channels |
| three_direct | 3 | 1 | Most recent chunk only |
| one_aligned | 1 | 1 | Combine all channels, equivalent to the original one-step mode |
| two_refresh2 | 2 | 2 | Most recent chunk only, as in the timing grid |

Each request produces a sequence of predicted commands. For a command executed at control step t, take predictions for that exact step from queries made at steps t-6 through t. Use their original row numbers even when a gripper change discarded part of the previous queue. Keep the existing cosine similarity weights and the usual open threshold. For the gripper-only intervention, leave the latest translation and rotation unchanged. Check step-by-step equivalence to the original single-step ensemble before launch. The default controller and the original iid28 validation procedure are unchanged.

## Measurements

Measure successes, simulator grasp events, episodes with a commanded close followed by a commanded open, and episodes with a grasp but no subsequent commanded open after the first close. The latter check uses command order and an episode-level grasp flag. It does not establish the exact instant of contact. For every query made while commanded closed, record whether all commands in the direct execution window predict closed while a later row among the first seven predicts open. Count such queries, including those whose command is changed by averaging. This describes a possible mechanism, not the reason for every failed placement.

Compare two_gripper and two_aligned with two_direct. Also compare one_direct, three_direct and two_refresh2 with two_direct, and two_aligned with one_aligned. Report successes gained and lost, seconds per episode, call counts and paired percentile intervals over the eight layout indices, keeping all four tasks together (10,000 draws, seed zero). Treat results as exploratory, with no change to the timing winners or default policy. These are simulation checks only.

## Reproduce

From the [published revision](../../docs/yilab.md), set `DATA` to the personal data root and `RUNS_DIR` to a new result folder below it. Use the original software inventory.

```bash
python -m experiments.paper.chunk_control --prepare "$DATA" --out "$RUNS_DIR" || exit 1
for arm in two_direct two_gripper one_direct two_aligned three_direct one_aligned two_refresh2
do
    scripts/gpu0.sh eval --config "$RUNS_DIR/configs/chunk_$arm.json" || exit 1
done
```

Run `python -m experiments.paper.chunk_control --raw "$snapshot/iros27/chunks"` on the matching completed snapshot. Then `python -m experiments.paper.chunk_control --check` reproduces the paired summaries. Each row stores the 1-based steps of changes in the gripper command starting from open. A commanded change does not guarantee the fingers actually opened or closed.

## Separate timing confirmation on iid37

The first 32 iid35 episodes for two_aligned solved 24 against two for two_direct and one for two_gripper. We designed the following check after seeing those counts, before the iid35 one_aligned result or any iid37 run. It cannot replace the original speed grid or its validation. Its question is whether the time-aligned two-step variant is worth using in place of the normal one-step policy.

Use the same evaluation revision 2ea7d05, unchanged checkpoint, standard RGB tasks and segmentation on every query. Compare one_aligned (the numerically verified one-step implementation) with two_aligned on iid37 indices 0 through 15, 64 episodes per arm. Use four workers. Run one then two steps for indices 0–7, then two followed by one for indices 8–15. Keep all four timed blocks even on poor performance.

Report successes, paired gains and losses, mean episode wall seconds, calls per episode and commands to reopen after a close. Give a paired percentile interval for the success gap and ratio of mean episode times (one divided by two), with 10,000 resamples of 16 complete four-task indices, seed zero. Report each block's result to expose order sensitivity. Treat a loss of at most one percentage point and a smaller mean episode time as an engineering screen only. One fewer success among 64 already exceeds that loss. Statistical noninferiority cannot be assumed from passing this screen. No other variant or validation split will be selected from these runs.

Prepare the confirmation with the current analysis code and execute it on the same inference revision as the seven controls. The action and simulator settings stay fixed. Only the layout seed, index block and output name differ.

```bash
export RUNS_DIR="$DATA/iros27/confirm"
python -m experiments.paper.chunk_control --confirmation --prepare "$DATA" --out "$RUNS_DIR" || exit 1
cd "$DATA/vpvla-revisions/2ea7d05e793b00fa7ef1a7f370a541c81f3718e6" || exit 1
for name in confirm_0_one confirm_0_two confirm_1_two confirm_1_one
do
    scripts/gpu0.sh eval --config "$RUNS_DIR/configs/$name.json" || exit 1
done
```

Recover the published inference revision on the Mac with `scripts/yilab.sh pin 2ea7d05` if needed. Use the current analysis code to export with `python -m experiments.paper.chunk_control --confirmation --raw "$snapshot/iros27/confirm"` and reproduce it with `python -m experiments.paper.chunk_control --confirmation --check`.

# Does a paraphrase change which layouts the robot solves?

> The code of this study is not in this checkout. Run the commands on this page at the commits that `scripts/evidence.py --show rewording` prints.

We designed this exploratory follow-up after seeing the original iid27 RGB results. Both instruction sets gave 96 successes in 128 episodes, with 10 gains and 10 losses. Those changes could come from ordinary variation in the rollout pipeline. Re-run the same four tasks, layouts and configurations under the original code revision and checkpoint. Reverse the order of instruction sets for the two additional runs. There is no new tuning, and these repeats do not enter the original transfer comparisons.

For each layout, denote the standard outcomes by A and A′ and the synonym outcomes by B and B′. Count failures and successes as zero and one. Compare the average disagreement over all four cross-wording pairs with the average over the two same-wording pairs. For one layout their difference is

```
[(A−B)² + (A−B′)² + (A′−B)² + (A′−B′)²] / 4
    − [(A−A′)² + (B−B′)²] / 2
  = [(A−B)(A′−B′) + (A−B′)(A′−B)] / 2.
```

Each product on the right counts a repeated difference in the same direction as +1, a reversed difference as −1 and anything else as zero. Average the two possible pairings. The sample contrast can be negative. With independent draws for all four executions and stable per-layout success probabilities, its expectation is the average squared change in success probability. That interpretation is conditional. These simulations reuse model weights, seeds and a shared machine. The observed contrast is descriptive, even when the independence assumption fails.

Report both direction counts in each pass, both marginal success rates, within- and cross-wording disagreement and the difference in percentage points. Give a paired percentile interval for the contrast with 10,000 bootstrap draws of the 32 layout indices and seed zero, keeping all four tasks for an index together. Include per-task counts. The robot's language system also generates visual prompts. A consistent difference would implicate the whole pipeline, without isolating semantic understanding in the action head.

## Algebra correction before the repeat runs

The first written version kept only the first product on the right. We corrected the equality while the repeats were waiting in the GPU queue. The comparison on the left, the runs, the budget and the resampling procedure are unchanged. A unit test checks the identity for all 16 combinations of binary outcomes. Counts of repeated and reversed differences under the original chronological pairing are reported separately.

## Reproduce the control

Use the exact original `t2_vla` and `t1_vla` configurations in that order with a separate `RUNS_DIR` called `repeat_words`. Keep the original runtime revision and the same model files. After both runs, collect the original and repeated logs using `scripts/snapshot.py fetch iros27/transfer/t1_vla iros27/transfer/t2_vla iros27/repeat_words`. Run the exporter with `python -m experiments.transfer.repeat_words --snapshot "$snapshot/iros27"`. The compact score is checked with `python -m experiments.transfer.repeat_words --check`.
